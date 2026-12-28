'use strict';
const {Code}=require('../../turbo/asm.cjs');
const {pack}=require('../../turbo/simd.cjs');
const {tree}=require('../../turbo/model.cjs');
const {seq,embedding}=require('../../fusion/kernel.cjs');
const {asm,roll,work}=require('../../fusion/grid.cjs');
const {bounds,sizes}=require('./infer.js');
const assert=require('node:assert/strict');

// Fixed-size literal instructions give the same cost and continuation
// boundaries for all token choices. The first column includes the base.
function column(xs,add) {
  const a=new Code();
  for(const x of xs) {
    if(add)a.push(xs.length-1);
    a.put([0x82,0xf0,...Buffer.from(x.toString(16).padStart(64,'0'),'hex')]);
    if(add)a.op('add');
  }
  return a.finish();
}
function loader(n,k,defs) {
  const args=seq(k,i=>'v'+i),lines=['CTOS BLESS EXECUTE'];
  for(let i=1;i<k;i++)lines.push(roll(n)+' CTOS BLESS EXECUTE '+n+' PUSHINT '+n+' PUSHINT BLKSWX '+n+' PUSHINT DROPX');
  lines.push(n+' PUSHINT TUPLEVAR');
  const name='bias'+n+'x'+k;
  defs.add('fun '+name+'('+args.map(v=>v+':cell').join(',')+'):array<int> asm('+args.reverse().join(' ')+')\n'+asm(lines));
  return name;
}
// Store the request contribution once. Three full registers fit in
// a 1023-bit cell. Time varies across rounds and is added after reload.
function cacheIO(n) {
  const blocks=seq(Math.ceil(n/3),i=>Math.min(3,n-3*i));
  const put=blocks.slice().reverse().map((k,i)=>
    (k>1?k+' '+Number(i>0)+' REVERSE ':'')+'NEWC '+(i?'STREF ':'')+work(k,'256 STU')+' ENDC');
  const get=blocks.map(k=>work(k,'256 LDU')).join(' PLDREF CTOS ');
  return `
fun saveBias${n}(x:array<int>):cell asm "${n} PUSHINT UNTUPLEVAR ${put.join(' ')}"
fun readBias${n}(x:cell):array<int> asm "CTOS ${get} DROP ${n} PUSHINT TUPLEVAR"
fun addTime${n}(x:array<int>,code:cell):array<int> asm(code x)
    "${n} PUSHINT UNTUPLEVAR ${roll(n)} CTOS BLESS EXECUTE ${n} PUSHINT ${n} PUSHINT BLKSWX ${n} PUSHINT DROPX ${n} PUSHINT TUPLEVAR"`;
}
function biases(l,rows,T,defs,page,cache=false,fold=false) {
  const n=rows.length,stride=l.rows*l.sites;
  // With no words, position + time is known at compile time. Put the
  // time alternatives together under one phase root. The same page
  // and matrix serve every step. Fall back for wider schedules.
  if(fold&&!l.words&&l.time&&T>=2&&T<=4) {
    const b=Uint16Array.from({length:stride*T},(_,i)=>
      32768+l.b[i%stride]+l.timeBias[Math.floor(i/l.sites)]);
    const read=loader(n,1,defs);
    const variants=seq(l.sites/16,p=>{
      const code=tree(seq(T,t=>column(embedding({...l,b},rows,p,t),false)));
      return 'return '+read+'(refAt(pages.mustGet('+page(code)+'),t));';
    });
    defs.add(`
fun bias${l.name}(pages:Pages,attrs:int,t:int,p:int):array<int> {
    ${variants.map((v,i)=>i===variants.length-1?v:'if(p=='+i+'){'+v+'}').join('\n    ')}
}`);
    return;
  }
  const keys=['(((attrs>>6)&3)*4+(attrs>>16))','(((attrs>>3)&7)|((attrs>>12)&8))',
    '(attrs&7)','((attrs>>8)&7)','((attrs>>11)&7)','((attrs>>14)&1)'];
  const groups=l.words?sizes.map((size,i)=>({size,key:keys[i]})):[{size:1,key:'0'}];
  if(l.time)groups.push({size:T,key:'t'});
  const fn=loader(n,groups.length-Number(cache&&l.time),defs);
  let time;
  const variants=seq(l.sites/16,p=>{
    const col=groups.map(({size})=>seq(size,()=>[]));
    for(const j of rows) {
      const vals=seq(16,i=>{
        const site=l.side===4?i:((i>>2)*2+(p>>1))*8+2*(i%4)+p%2;
        const {mins,lo}=bounds(l,j,site,T);
        return {mins,base:lo+32768,at:j*l.sites+site};
      });
      let offset=0;
      for(const [g,xs] of col.entries()) {
        for(const [idx,out] of xs.entries()) {
          out.push(pack(vals.map(({mins,base,at})=>{
            const v=g===0?base:0;
            if(l.words&&g<6)return v+l.word[(offset+idx)*stride+at]-mins[g];
            if(g===0)return v;
            return l.timeBias[idx*l.rows+j]-mins.at(-1);
          })));
        }
        offset+=xs.length;
      }
    }
    const args=col.map((xs,g)=>{
      const key=groups[g].key, programs=xs.map(row=>column(row,g!==0));
      if(xs.length===1)return 'pages.mustGet('+page(programs[0])+')';
      // Split large tables into consecutive or explicitly routed 4-way pages.
      const per=tree(programs.slice(0,16)).toBoc().length<=62000?16:4;
      const ids=seq(Math.ceil(xs.length/per),i=>{
        const nodes=programs.slice(i*per,(i+1)*per);
        while(nodes.length<per)nodes.push(nodes[0]);
        return page(tree(nodes));
      });
      const index='('+key+'>>'+(per===4?2:4)+')';
      const id=ids.length===1?ids[0]:ids.every((v,i)=>v===ids[0]+i)?ids[0]+'+'+index:
        ids.reduceRight((s,v,i)=>s?'('+index+'=='+i+'?'+v+':'+s+')':String(v),'');
      let src='pages.mustGet('+id+')';
      if(per===16)src='refAt('+src+',('+key+'>>2)&3)';
      return 'refAt('+src+','+key+'&3)';
    });
    if(cache&&l.time) {
      const code=args.pop();
      assert(!time||time===code,'time must be independent of spatial phase');
      time=code;
    }
    return 'return '+fn+'('+args.join(',')+');';
  });
  assert(variants.length===4||variants.length===1);
  defs.add(`
fun bias${l.name}(pages:Pages,attrs:int,t:int,p:int):array<int> {
    ${variants.map((v,i)=>i===variants.length-1?v:'if(p=='+i+'){'+v+'}').join('\n    ')}
}`);
  if(cache) {
    defs.add(cacheIO(n));
    const key={L1:20,MID:24,L2:25,L3:29}[l.name];
    defs.add(`
fun cached${l.name}(mutate job:Inference,pages:Pages,t:int,p:int):array<int> {
    var b:array<int>;
    if(t==0) {
        b=bias${l.name}(pages,job.attrs,t,p);
        job.source.set(${key}+p,saveBias${n}(b));
    } else {
        b=readBias${n}(job.source.mustGet(${key}+p));
    }
    return ${time?'addTime'+n+'(b,'+time+')':'b'};
}`);
  }
}
// One literal stream per spatial phase. Group 4 streams into a page
// (up to 254 rows x 4 x 34 bytes + BOC overhead). Only the literals
// vary with spatial phase. Every phase calls the same matrix program.
function positions(l,selected,defs,page) {
  const b=Uint16Array.from(l.b,v=>v+32768);
  const streams=seq(l.sites/16,p=>column(embedding({...l,b},selected,p,0),false));
  const ids=seq(streams.length/4,i=>page(tree(streams.slice(4*i,4*i+4))));
  const id=ids.length===1?ids[0]:ids.every((v,i)=>v===ids[0]+i)?ids[0]+'+(p>>2)':
    ids.reduceRight((s,v,i)=>s?'((p>>2)=='+i+'?'+v+':'+s+')':String(v),'');
  return loader(selected.length,1,defs)+'(refAt(pages.mustGet('+id+'),p&3))';
}
module.exports={biases,positions,column,cacheIO};
