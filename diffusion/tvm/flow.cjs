'use strict';
const assert=require('node:assert/strict');
const {Code}=require('../../turbo/asm.cjs');
const {tree}=require('../../turbo/model.cjs');
const {compile,order,seq,embedding}=require('../../fusion/kernel.cjs');
const {byteGrid,anchorCode}=require('../../fusion/byte-grid.cjs');
const {fitFour,biasLoader,storeBias}=require('../../fusion/grid.cjs');
const {certify,sizes}=require('./infer.js');
const {cacheIO,column}=require('./bias.cjs');
const {dots,finish}=require('./dots.cjs');

const keys=['(((attrs>>6)&3)*4+(attrs>>16))','(((attrs>>3)&7)|((attrs>>12)&8))',
  '(attrs&7)','((attrs>>8)&7)','((attrs>>11)&7)','((attrs>>14)&1)'];
function lookup(cells,key,page) {
  const root=cells.length<=16?tree(cells):null;
  if(cells.length===1)return 'pages.mustGet('+page(root)+')';
  if(cells.length<=4)return 'refAt(pages.mustGet('+page(root)+'),'+key+')';
  if(cells.length<=16&&root.toBoc().length<=62000)
    return 'refAt(refAt(pages.mustGet('+page(root)+'),('+key+')>>2),('+key+')&3)';
  const branches=seq(Math.ceil(cells.length/4),i=>{
    const nodes=cells.slice(i*4,i*4+4);
    while(nodes.length<4)nodes.push(nodes[0]);
    return 'refAt(pages.mustGet('+page(tree(nodes))+'),('+key+')&3)';
  });
  return branches.reduceRight((s,v,i)=>s?'((('+key+')>>2)=='+i+'?'+v+':'+s+')':v,'');
}
function words(l,T,proof,defs,save) {
  const {anchor,units}=l.narrow,n=l.rows,N=n*l.sites,rows=order(l);
  defs.add(cacheIO(n));
  const diff=new Uint16Array(l.word.length);
  let offset=0;
  for(let g=0;g<6;g++) {
    for(let i=0;i<sizes[g]*N;i++)diff[offset*N+i]=l.word[offset*N+i]-proof.minima[g*N+i%N];
    offset+=sizes[g];
  }
  const scales=rows.map(j=>units[j]);
  const cache=T>=3;
  const slot={L1:20,MID:24,L2:25,L3:29}[l.name];
  if(cache)defs.add(cacheIO(n/2));
  const phases=seq(l.sites/16,p=>{
    const page=c=>save(c,p);
    let off=0;
    const groups=sizes.map((size,g)=>{
      const columns=seq(size,i=>embedding({...l,b:diff},rows,p,off+i));
      off+=size;return {columns,key:keys[g]};
    });
    const [full]=groups.splice(anchor,1);
    const packed=byteGrid(groups,n,scales);
    const block=fitFour(packed)?4:3;
    const fn='deltas'+n+'x'+block;
    defs.add(biasLoader(n/2,false,false,5,fn,block));
    const args=packed.map(({columns,key})=>lookup(columns.map(c=>storeBias(c,block)),key,c=>save(c,p,true)));
    const base=lookup(full.columns.map(c=>anchorCode(c,scales)),full.key,page);
    const pos=lookup(seq(T,t=>column(embedding({...l,b:proof.base},rows,p,t),true)),'t',page);
    const read=fn+'('+args.join(',')+')';
    const prepare=cache?`
        var d:array<int>;
        if(t==0) {
            d=${read};
            job.source.set(${slot+p},saveBias${n/2}(d));
        } else {d=readBias${n/2}(job.source.mustGet(${slot+p}));}
        `:'';
    return prepare+'return addTime'+n+'(applyMatrix('+(cache?'d':read)+','+base+'),'+pos+');';
  });
  defs.add(`
fun bias${l.name}(mutate job:Inference,pages:Pages,t:int,p:int):array<int> {
    val attrs=job.attrs;
    ${phases.map((v,i)=>i===phases.length-1?v:'if(p=='+i+'){'+v+'}').join('\n    ')}
}`);
}
// Add s*x to the unsigned bias after all word contributions. -32*s was
// included in the certified base. This path always sees unshifted x,
// even if a future shape shifts channels past the end of h2.
function skipCode(s) {
  const n=s.length,a=new Code();
  a.op('swap').int(n).op('untuple').int(n).put([0x61]).int(n).op('untuple');
  for(const k of s)a.push(n-1).mul(k).push(2*n).op('add');
  a.int(n).op('tuple').keep(2*n);
  return a.finish();
}
function flowLayer(l,T,defs,page,inputs,compact=true,cut=0) {
  const proof=certify(l,T),n=l.rows,d=l.input;
  assert((cut?compact&&cut<=240&&d-cut<=240:d<=240)&&n<=248);
  const common=new Set();
  const fixed=c=>{const id=page(c);common.add(id);return id;};
  const phases=seq(l.sites/16,()=>new Set());
  const initial=seq(l.sites/16,()=>new Set());
  words(l,T,proof,defs,(c,p,delta)=>{const id=page(c);(delta&&T>=3?initial:phases)[p].add(id);return id;});
  const skip=l.s?lookup(seq(T,i=>skipCode(l.s.subarray(i*n,(i+1)*n))),'t',fixed):null;
  const key=l.route===null?'0':keys[l.route];
  const tail=compact?finish(l,proof.ranges):null;
  const tailId=tail?fixed(tail.code):null;
  function program(layer,intervals) {
    let best=compact?dots(layer):compile(layer,{chunk:Math.min(16,n),stackBias:true,intervals});
    if(compact&&n>16) {
      const alt=dots(layer,8);
      if(alt.cells<best.cells)best=alt;
    }
    const id=page(best.code);
    return {id,cells:best.cells,estimate:best.estimate};
  }
  const matrices=proof.ranges.map((intervals,i)=>{
    const w=l.w.subarray(i*n*d,(i+1)*n*d);
    if(!cut)return program({...l,w},intervals);
    const slices=[[0,cut],[cut,d]].map(([from,to])=>{
      const input=to-from,part=new Int8Array(input*n);
      for(let j=0;j<n;j++)part.set(w.subarray(j*d+from,j*d+to),j*input);
      return program({...l,input,w:part},intervals);
    });
    return {slices,estimate:slices[0].estimate+slices[1].estimate};
  });
  function selector(bank,suffix) {
    const ids=bank.map(x=>x.id),first=ids[0];
    const addr='(t*'+l.experts+'+'+key+')';
    const expr=ids.every((v,i)=>v===first+i)?first+'+'+addr:
      cut&&ids.every((v,i)=>v===first+2*i)?first+'+2*'+addr:
      ids.reduceRight((s,v,i)=>s?'('+addr+'=='+i+'?'+v+':'+s+')':String(v),'');
    defs.add(`
fun matrix${l.name}${suffix}(pages:Pages,attrs:int,t:int):cell {
    return pages.mustGet(${expr});
}`);
  }
  inputs[l.name]={common,phases,initial,matrices,route:l.route,experts:l.experts};
  const bias=skip?'applyWords(b,reload'+n+'(job.source.mustGet(p)),'+skip+')':'b';
  if(cut) {
    // The full certificate includes zero as a legal value for each input,
    // so the biased partial sum also fits unsigned 16-bit lanes. Do not
    // normalize until the second column block has been accumulated.
    const halves=['Left','Right'].map((suffix,k)=>{
      selector(matrices.map(m=>m.slices[k]),suffix);
      const x='input'+l.name+suffix+'(job.source'+(l.name==='MID'?'':',p')+')';
      return 'applyMatrix('+x+',matrix'+l.name+suffix+'(pages,job.attrs,t))';
    });
    const pick=i=>i<256?i+' s() PUSH':i+' PUSHINT PICK';
    defs.add(`
fun partial${n}(b:array<int>,dot:array<int>):array<int> asm(dot b)
    "${n} PUSHINT UNTUPLEVAR ${n} PUSHINT ROLLX ${n} PUSHINT UNTUPLEVAR"
    "${seq(n,()=>pick(2*n-1)+' '+pick(n)+' ADD').join(' ')}"
    "${n} PUSHINT TUPLEVAR ${2*n} PUSHINT ROLLREVX ${2*n} PUSHINT DROPX"`);
    return {left:'partial'+n+'('+bias+','+halves[0]+')',
      right:b=>'applyWords('+b+','+halves[1]+',pages.mustGet('+tailId+'))'};
  }
  selector(matrices,'');
  const call='input'+l.name+'(job.source'+(l.name==='MID'?'':',p')+'),matrix'+l.name+'(pages,job.attrs,t)';
  return 'applyWords('+bias+','+(tail?'applyMatrix('+call+'),pages.mustGet('+tailId+')':call)+')';
}
function euler(C) {
  // x, x0, p, q, round, mask. Use two fixed-depth PUSHes per channel.
  // Keep the tuple unpacking in Tolk assembly so no page is needed.
  const body=seq(C,i=>{
    const push=j=>j<16?'s'+j+' PUSH':j<256?j+' s() PUSH':j+' PUSHINT PICK';
    return push(2*C+3)+' '+push(i+4)+' MUL '+push(C+4)+' '+push(i+4)+
      ' MUL ADD '+push(i+2)+' ADD 6 RSHIFT# '+push(i+1)+' AND';
  });
  return `
fun mixPlanes(x:array<int>,y:array<int>,p:int,q:int,r:int,mask:int):array<int>
    asm(p q r mask y x)
    "${C} PUSHINT UNTUPLEVAR ${C} PUSHINT ROLLX ${C} PUSHINT UNTUPLEVAR"
    "4 PUSHINT ${2*C} PUSHINT BLKSWX"
    ${body.map(v=>'"'+v+'"').join('\n    ')}
    "${C} PUSHINT TUPLEVAR ${2*C+4} PUSHINT ROLLREVX ${2*C+4} PUSHINT DROPX"
`;
}
module.exports={flowLayer,euler};
