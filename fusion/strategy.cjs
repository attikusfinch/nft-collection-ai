const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path');
const {beginCell}=require('@ton/core');
const {tree,stats}=require('../turbo/model.cjs');
const {wardrobeGroups,certify,compile:compileMatrix,seq,embedding}=require('./kernel.cjs');
const {grid,packGroup,stitch,biasLoader,storeBias,fitFour}=require('./grid.cjs');
const {raster}=require('./raster.cjs');
const {combine:combineTables}=require('./combine.cjs');
const {byteGrid,unpackGrid,anchorCode,deltaCode,readDeltas}=require('./byte-grid.cjs');
const {wideRaster}=require('./wide-raster.cjs');
const {spectralRaster}=require('./spectral-raster.cjs');
const {highRaster}=require('./high-raster.cjs');
const {scanModes}=require('./scan-writer.cjs');

function noiseSource(model) {
  const cut=model.lut.findIndex(v=>v>=32);
  if(model.viewCodes>1) {
    assert.equal(model.viewCodes,4);
    assert(cut>0&&model.lut.every((v,i)=>(v>=32)===(i>=cut)));
  }
  const half=i=>{
    const b=beginCell();
    for(let j=0;j<128;j++) b.storeUint(model.lut[128*i+j],6);
    return '"'+b.endCell().bits.toString().toLowerCase()+'".hexToSlice()';
  };
  return `
${model.viewCodes===4?`
// Use exactly the signs of the first two quantized noise values. The
// buyer's view and all public token indices retain their original range.
fun viewCode(seed:int):int {
    val x=digest(beginCell().storeUint(seed,64).endCell().beginParse());
    return ((x>>248)>=${cut}?1:0)+(((x>>240)&255)>=${cut}?2:0);
}` : ''}
${model.coatCodes===4?`
// Bytes 2 and 3 choose one of the four cats of the ordered coat.
fun coatCode(seed:int):int {
    val x=digest(beginCell().storeUint(seed,64).endCell().beginParse());
    return (((x>>232)&255)>=${cut}?1:0)+(((x>>224)&255)>=${cut}?2:0);
}
// Bytes 4 and 5 choose one of the four variants of the ordered background.
fun worldCode(seed:int):int {
    val x=digest(beginCell().storeUint(seed,64).endCell().beginParse());
    return (((x>>216)&255)>=${cut}?1:0)+(((x>>208)&255)>=${cut}?2:0);
}` : ''}
fun latent(seed:int):array<int> {
    val low=${half(0)};
    val high=${half(1)};
    val x=digest(beginCell().storeUint(seed,64).endCell().beginParse());
    var a:array<int> = [];
    var bit=248;
    repeat(${model.dim}) {
        val z=(x>>bit)&255;
        var lut=z<128?low:high;
        lut.skipBits((z&127)*6);
        a.push(lut.preloadUint(6));
        bit-=8;
    }
    return a;
}
`;
}
function laneName(l) {
  return l.input+'x'+Math.floor(l.input/l.shift);
}
// Four pixel-shuffle phases are siblings. Both the left/right and up/down
// pairs have a sibling in common with the centre. Resolve a group once
// and take the other two references from it. The flags below still tell
// gather to move lanes and zero-pad edges at the coarse grid boundary.
function adjacent(key,m) {
  assert([2,4,8].includes(m));
  if(m===2)return `
    val root=grid.mustGet(0);
    val x=refAt(root,p^1);
    val y=refAt(root,p^2);
    val xs=gather${key}(x,c==0,x,c==1,y,r==0,y,r==1,refAt(root,p));`;
  const w=m>>1;
  // A two-column ring has exactly one other group. In a four-column
  // ring the inner coordinate picks the left (-1) or right (+1) group.
  const other=(coord,n)=>w===2?'id^'+n:
    coord==='c'?'(r>>1)*4+(((c>>1)+2*(c&1)-1)&3)':
                '((((r>>1)+2*(r&1)-1)&3)*4+(c>>1))';
  return `
    val id=(r>>1)*${w}+(c>>1);
    val slot=2*(r&1)+(c&1);
    val root=grid.mustGet(id);
    val x=refAt(root,slot^1);
    val y=refAt(root,slot^2);
    val xx=refAt(grid.mustGet(${other('c',1)}),slot^1);
    val yy=refAt(grid.mustGet(${other('r',2)}),slot^2);
    val oddX=(c&1)!=0;
    val oddY=(r&1)!=0;
    val xs=gather${key}(oddX?x:xx,c==0,oddX?xx:x,c==${m-1},
        oddY?y:yy,r==0,oddY?yy:y,r==${m-1},refAt(root,slot));`;
}
function plan(model,options={}) {
  options={...model.meta.runtime,...options};
  // Limit reuse to the lifetime of this calibration. The message cuts
  // never affect the bytecode of the individual matrix programs.
  function compile(l,opts) {
    if(!opts.programs)return compileMatrix(l,opts);
    const key=[l.name,opts.first??0,opts.count??l.rows].join('/');
    if(!opts.programs.has(key))opts.programs.set(key,compileMatrix(l,opts));
    return opts.programs.get(key);
  }
  const pages=[],used=new Map(),inputs=[];
  // Track which immutable pages each primitive phase can read. The
  // optional fast calibration probe omits all other payloads from its
  // stack argument, keeping the dictionary topology and every key intact.
  const common=new Set(),privateInputs=[];
  let record=common;
  function remember(id){record.add(id);return id;}
  function page(c) {
    const h=c.hash().toString('hex');
    if (used.has(h)) return remember(used.get(h));
    assert(c.toBoc().length<=62000,'W5 page too large: '+c.toBoc().length);
    used.set(h,pages.length);
    pages.push(c);
    return remember(pages.length-1);
  }
  const defs=new Set([fs.readFileSync(path.join(__dirname,'Runtime.tolk'),'utf8'),noiseSource(model)]);
  const fragment=c=>'pages.mustGet('+page(c)+')';
  const fields=['(job.attrs>>6)&3','(job.attrs>>3)&7','job.attrs&7',
    '(job.attrs>>8)&7','(job.attrs>>11)&3','job.attrs>>13'];
  if(model.wardrobe) {
    fields[1]='(((job.attrs>>3)&7)|((job.attrs>>12)&8))';
    fields[4]='(job.attrs>>11)&7';
    fields[5]='(job.attrs>>14)&1';
  }
  const codes=model.viewCodes??1;
  if(model.coatCodes>1)fields[0]='(((job.attrs>>6)&3)*4+coatCode(job.seed))';
  if(model.worldCodes>1) {
    fields[2]='((job.attrs&7)*4+worldCode(job.seed))';
    fields[5]='(((job.attrs>>14)&1)*5+((job.attrs>>8)&7))';
  }
  if(codes>1)fields[3]='(((job.attrs>>8)&7)*4+viewCode(job.seed))';
  const routed=new Map();
  function program(p) {
    if(p.variants) {
      assert(p.route!==undefined);
      if(routed.has(p.variants))return routed.get(p.variants);
      const key=fields[p.route];
      const list=p.variants.map(v=>v.chunks.map(page));
      const base=list[0][0];
      let select;
      if(list.every((ids,j)=>ids.length===1&&ids[0]===base+j)) {
        // Consecutive pages use a single dynamic dictionary lookup.
        select='pages.mustGet('+base+'+('+key+'))';
      } else {
        const name='filterBank'+routed.size;
        const cases=p.variants.map((v,j)=>'if(i=='+j+'){return '+program(v)+';}').join('\n    ');
        defs.add('fun '+name+'(pages:Pages,i:int):cell {\n    '+cases+'\n    throw 408;\n}');
        select=name+'(pages,'+key+')';
      }
      routed.set(p.variants,select);
      return select;
    }
    const cells=p.chunks.map(fragment);
    assert(cells.length<=4);
    if (cells.length===1) return cells[0];
    return 'beginCell()'+cells.map(c=>'.storeUint(0x8ad8,16).storeRef('+c+')').join('')+'.endCell()';
  }
  function words(l,p,input,attr="job.attrs") {
    // Project the exact token columns needed by this phase. A group
    // with identical columns for every value is a constant: add it to
    // another input once at compile time. The whole sum is a certified
    // unsigned 16-bit value, so this never borrows or carries across sites.
    const n=p.selected.length;
    const layout=l.wardrobe?wardrobeGroups(l).map((g,i)=>[...g,fields[i]]):
      [[0,4,fields[0]],[4,8,fields[1]],[12,8,fields[2]]];
    if(!l.wardrobe&&l.views)layout.push([20,5*codes,fields[3]]);
    if(!l.wardrobe&&l.extra)layout.push([20+5*codes,4,fields[4]],[24+5*codes,3,fields[5]]);
    const active=[],constant=seq(n,()=>0n);
    const narrow=options.packedWords!==false&&l.narrow;
    let full;
    for(const [index,[offset,count,key]] of layout.entries()) {
      const columns=seq(count,j=>embedding(l,p.selected,p.phase,offset+j));
      const fixed=columns.every(col=>col.every((v,j)=>v===columns[0][j]));
      if(narrow&&index===narrow.anchor)full={columns,key};
      else if(!fixed)active.push({columns,key});
      else for(let j=0;j<n;j++)constant[j]+=columns[0][j];
    }
    if(!active.length)active.push({columns:[seq(n,()=>0n)]});
    for(const col of (full??active[0]).columns)for(let j=0;j<n;j++)col[j]+=constant[j];
    const count=options.combine??0;
    const tables=combineTables(active,Array.isArray(count)?(count[Math.log2(l.side/4)]??0):count);
    const units=narrow&&(narrow.units?p.selected.map(j=>narrow.units[j]):narrow.shift);
    const groups=narrow?byteGrid(tables,n,units):tables;
    const executable=!!(narrow&&options.deltaCode);
    const batch=!executable&&options.four!==false&&fitFour(groups)?4:3;
    function lookup({columns,key},encode=values=>storeBias(values,batch)) {
      const group=columns.map(encode);
      if(group.length===1)return fragment(group[0]);
      const root=tree(group);
      if(group.length<=4)return 'refAt('+fragment(root)+','+key+')';
      if(group.length<=16&&root.toBoc().length<=62000)return 'token('+fragment(root)+','+key+')';
      // Pad with references to an existing column to keep the same
      // two-level load on every index, including the final partial page.
      const ids=[];
      const split=per=>seq(Math.ceil(group.length/per),i=>{
        const chunk=group.slice(i*per,i*per+per);
        while(chunk.length<per)chunk.push(chunk[0]);
        return tree(chunk);
      });
      // Wide anchor columns may exceed one W5 message in groups of eight.
      let roots=split(8);
      const wide=roots.some(c=>c.toBoc().length>62000);
      if(wide)roots=split(4);
      for(const c of roots)ids.push(page(c));
      const idx='(('+key+')>>'+(wide?2:3)+')';
      const direct=ids.every((n,i)=>n===ids[0]+i);
      const pageIndex=direct ? ids[0]+'+'+idx : ids.reduceRight((s,id,j)=>
        j===ids.length-1 ? String(id) : '('+idx+'=='+j+'?'+id+':'+s+')','');
      return (wide?'refAt':'token')+'(pages.mustGet('+pageIndex+'),('+key+')&'+(wide?3:7)+')';
    }
    const size=narrow?n/2:n;
    const fn='biases'+size+'x'+groups.length+'x'+batch;
    defs.add(executable?readDeltas(size,groups.length,fn):biasLoader(size,l.views,l.extra,groups.length,fn,batch));
    let biases=fn+'('+groups.map((g,j)=>lookup(g,executable?row=>deltaCode(row,j>0):undefined)).join(',')+')';
    if(narrow) {
      assert(full);
      if(options.anchorCode) {
        biases='applyMatrix('+biases+','+lookup(full,row=>anchorCode(row,units))+')';
      } else {
        const key=narrow.units?'v'+l.name+'r'+p.selected[0]:'s'+narrow.shift;
        const open='unfold'+n+key;
        defs.add(unpackGrid(n,units,open));
        biases=open+'('+biases+','+lookup(full,row=>storeBias(row,3))+')';
      }
    }
    const instruction='applyWords('+biases+','+input+','+program(p)+')';
    return instruction.replaceAll('job.attrs',attr).replaceAll('job.seed',attr==='attrs'?'seed':'job.seed');
  }
  const stages=[];
  const emit=(name,count,body,batch=1)=>{
    assert(count>0);
    const begin=stages.reduce((s,x)=>s+x.count,0);
    assert(record===common);
    for(let j=0;j<count;j++) {
      inputs.push([...common,...privateInputs.slice(j*batch,(j+1)*batch).flatMap(t=>[...t])]);
    }
    common.clear();
    privateInputs.length=0;
    stages.push({name,count,begin,body});
    return begin;
  };
  const layers=model.layers;
  for (const [i,l] of layers.entries()) {
    const proof=certify(l);
    for(const k in proof) assert.equal(proof[k],model.meta.certificate[i][k]);
  }
  const [stem,...tail]=layers;
  const middle=tail[0].shuffle?null:tail.shift();
  const [first,...rest]=tail;
  const inline=options.inlineGrid===true;
  const jpeg=!!model.spectrum, wide=!jpeg&&model.size===128, high=jpeg&&model.size===256;
  const split=high&&options.splitScans?options.scanBatch||8:0;
  const modes=jpeg&&options.scanBounds?scanModes(layers.at(-1)):null;
  assert(stem.side===4 && first.side===4 && first.shuffle && model.size===(high?256:jpeg||wide?128:64));
  assert(rest.length===3 && rest.every((l,i)=>l.shift>0 && (i===0 || ((wide||jpeg)&&i===1) || !l.words) && l.shuffle===(!jpeg||i===0||high&&i===1)));
  assert(first.input===(middle??stem).rows && first.rows===rest[0].input*4);
  defs.add(stitch(stem.rows));
  const main=compile(stem,options);
  emit('stem',1,`
        job.hidden=retain${stem.rows}(${words(stem,main,'latent(job.seed)')});`);
  if(middle) {
    assert(!middle.words&&!middle.shift&&middle.input===stem.rows&&middle.side===4);
    const mix=compile(middle,options);
    defs.add(stitch(middle.rows));
    emit('mix',1,`
        job.hidden=retain${middle.rows}(applyMatrix(reload${stem.rows}(job.hidden!),${program(mix)}));`);
  }
  const slices=options.firstSlices??2;
  assert([1,2,4].includes(slices));
  const per=first.rows/slices;
  defs.add(packGroup(rest[0],4/slices,inline));
  const packName='save'+laneName(rest[0])+'n'+(4/slices);
  for(let j=0;j<slices;j++) {
    const p=compile(first,{...options,first:j*per,count:per});
    const input='reload'+first.input+'(job.hidden!)';
    const value=first.words ? words(first,p,input) : 'applyMatrix('+input+','+program(p)+')';
    const part=k=>k===j?'part':'job.dest.mustGet('+k+')';
    const merge='beginCell()'+seq(4,q=>'.storeRef(refAt('+part(Math.floor(q*slices/4))+','+(q%(4/slices))+'))').join('')+'.endCell()';
    emit('first'+j,1,`
        val part=${packName}(${value});
        ${j+1<slices?'job.dest.set('+j+',part);':`
        job.hidden=null;
        job.source.set(0,${slices===1?'part':merge});
        job.dest=[];`}`);
  }
  for(const [i,l] of rest.entries()) {
    const m=l.side/4, n=m*m;
    const compiled=compile(l,options);
    const mat=program(compiled);
    const args=l.words?'pages:Pages,attrs:int'+(codes>1?',seed:int':''):'mat:cell';
    const invoke=l.words?seq(n,j=>{
      privateInputs[j]=record=new Set();
      const cmd=words(l,{...compiled,phase:j},'xs','attrs');
      record=common;
      return 'if (p=='+j+') {return '+cmd+';}';
    }).join('\n    ')+'\n    throw 408;':'return applyMatrix(xs,mat);';
    defs.add(grid(l,inline));
    const key=laneName(l);
    const source=(r,c)=>jpeg&&!high&&i===2?`grid.mustGet((${r})*4+(${c}))`:`quad(grid,${m},${r},${c})`;
    const gather=options.adjacent&&!(jpeg&&!high&&i===2)?adjacent(key,m):`
    val xs=gather${key}(
        ${source('r','(c-1)&'+(m-1))},c==0,
        ${source('r','(c+1)&'+(m-1))},c==${m-1},
        ${source('(r-1)&'+(m-1),'c')},r==0,
        ${source('(r+1)&'+(m-1),'c')},r==${m-1},
        ${source('r','c')});`;
    defs.add(`
fun sample${i}(grid:Grid,p:int,${args}):array<int> {
    val r=p/${m};
    val c=p&${m-1};${gather}
    ${invoke}
}
`);
    if (i<2) {
      const target=rest[i+1], batch=options.batch?.[i]??[1,3][i];
      if(l.shuffle)defs.add(packGroup(target,4,inline));
      const output=l.shuffle?'save'+laneName(target)+'n4':'phase'+laneName(target);
      emit('grid'+l.side,Math.ceil(n/batch),`
        ${l.words?'':'val mat='+mat+';'}
        var p=local*${batch};
        repeat(min(${batch},${n}-p)) {
            val out=sample${i}(job.source,p,${l.words?'pages,job.attrs'+(codes>1?',job.seed':''):'mat'});
            job.dest.set(p,${output}(out));
            p+=1;
        }
        if(p==${n}){advanceLayer(mutate job);}`,batch);
    } else if(high) {
      const band=options.scanBatch??8;
      const parts=Math.ceil(l.rows/band);
      assert(m===8 && band>=1 && band<=16 && parts>=2);
      emit('coefficients',32,`
        val mat=${mat};
        val p=local*2;
        val x=sample${i}(job.source,p,mat);
        val y=sample${i}(job.source,p+1,mat);
        job.dest.set(local,packPair(x,y));
        if(local==31){advanceLayer(mutate job);}`);
      // Each complete sequence of scans is an independent TEP-64 chunk.
      // The dictionary order is the order of the JPEG byte stream.
      emit('jpeg',parts,`
        val planes=frequencies(job.source,${parts-1}-local);
        var tail=local==0?jpegEnd():beginCell().endCell();
        var j=${l.rows}-local*${band};
        val lo=${split?'max(0,j-'+band+')':'0'};
        repeat(min(j,${band})) {
            j-=1;
            tail=frequencyScan(planes,j-lo,j,tail);
        }
        job.bands.set(${parts-1}-local,j==0?jpegHeader(tail):tail);
        if(j==0){return joinScans(job.bands);}`);
    } else if(jpeg) {
      const group=options.batch?.[2]??3;
      const band=options.scanBatch??24;
      assert(m===4 && l.spectrum && Number.isInteger(group) && group>0 && Number.isInteger(band) && band>0);
      emit('coefficients',Math.ceil(n/group),`
        val mat=${mat};
        var p=local*${group};
        repeat(min(${group},${n}-p)) {
            job.dest.set(p,packBands(sample${i}(job.source,p,mat)));
            p+=1;
        }
        if(p==${n}){advanceLayer(mutate job);job.hidden=jpegEnd();}`);
      emit('jpeg',Math.ceil(l.rows/band),`
        val planes=frequencies(job.source);
        var tail=job.hidden!;
        var j=${l.rows}-local*${band};
        repeat(min(j,${band})) {
            j-=1;
            tail=frequencyScan(planes,j,tail);
        }
        if(j==0){return jpegHeader(tail);}
        job.hidden=tail;`);
    } else if(wide) {
      assert(m===8 && l.rows===48 && l.growth===4);
      // Render in reverse vertical order. Each of the four stripe heads
      // then extends by 4 rows, without a separate image assembly pass.
      emit('wide',8,`
        val mat=${mat};
        val p=(7-local)*8;
        val out=raster(job.hidden,${seq(8,j=>'rowParts(sample'+i+'(job.source,p+'+j+',mat))').join(',\n            ')});
        if(p==0){return finishImage(out);}
        job.hidden=out;`);
    } else {
      assert(m===8 && l.rows===12);
      const b=options.bands??2;
      assert(Number.isInteger(b)&&b>0&&b<=8);
      emit('rgb',Math.ceil(8/b),`
        val mat=${mat};
        var r=local*${b};
        repeat(min(${b},8-r)) {
            val p=r*8;
            val band=raster(${seq(8,j=>'sample'+i+'(job.source,p+'+j+',mat)').join(',\n                ')});
            job.bands.set(r,band);
            r+=1;
        }
        if(r==8){return joinImage(job.bands);}`);
    }
  }
  const parts=stages.at(-1).begin+stages.at(-1).count;
  const cuts=options.cuts||seq(parts,i=>i+1);
  assert(cuts.at(-1)===parts && cuts.every((t,j)=>Number.isInteger(t)&&t>(cuts[j-1]||0)));
  const steps=cuts.length;
  const combine=steps!==parts;
  const mask=cuts.reduce((a,t)=>a|(1n<<BigInt(t)),0n);
  const body=stages.map(({begin,count,body})=>`
    if(step<${begin+count}) {
        ${/\blocal\b/.test(body)?'val local=step-'+begin+';':''}${body}
        return null;
    }`).join('');
  defs.add(`
const PAGE_COUNT=${pages.length}
const STEPS=${steps}
const HAS_VIEW=${model.views}
const HAS_WARDROBE=${!!model.wardrobe}
const HAS_EXTRA=${model.extra}
const FRAME_SIZE=${model.size}
const CHUNKED_IMAGE=${wide||high}
fun ${combine?'segment':'advance'}(mutate job:Inference,pages:Pages):cell? {
    val step=job.step;
    job.step+=1;
    ${body}
    throw 408;
}
${combine?`
fun advance(mutate job:Inference,pages:Pages):cell? {
    do {
        val image=segment(mutate job,pages);
        if (image!=null) {return image;}
    } while (((${mask.toString()}>>job.step)&1)==0);
    return null;
}`:""}`);
  assert.equal(inputs.length,parts);
  return {pages,steps,cuts,parts,inputs,stages:stages.map(({name,count,begin})=>({name,count,begin})),
    files:{'raster.tolk':high?highRaster(model.spectrum,split,modes):jpeg?spectralRaster(model.spectrum,modes):wide?wideRaster(options):raster(),'network.tolk':[...defs].join('\n')}};
}
module.exports={plan};
