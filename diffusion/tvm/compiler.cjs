'use strict';
const fs=require('node:fs'),path=require('node:path');
const assert=require('node:assert/strict');
const {seq}=require('../../fusion/kernel.cjs');
const {select}=require('./kernel.cjs');
const {noiseSource}=require('./noise.cjs');
const {flowLayer,euler}=require('./flow.cjs');
const {stitch}=require('../../fusion/grid.cjs');
const {wideRaster}=require('../../fusion/wide-raster.cjs');
const {certify}=require('./infer.js');
const {biases,positions}=require('./bias.cjs');
const {middle,gather,decoderIO,saveGroup,stripe,indexed}=require('./spatial.cjs');

// Cost proxy for an unpartitioned expert. Each nonzero needs an input
// and each distinct magnitude a scaled subtotal. Leave more headroom
// for large bias tables. This selects a layout, never a gas promise.
function columnCut(l) {
  const {input:d,rows:n,w}=l,half=Math.floor(d/2);
  if(d>240)return half;
  for(let base=0;base<w.length;base+=n*d){
    let terms=0;
    for(let i=base;i<base+n*d;i+=d){
      const groups=new Set();
      for(const x of w.subarray(i,i+d))if(x){terms++;groups.add(Math.abs(x));}
      terms+=groups.size;
    }
    if(terms>(n>192?12000:13300))return half;
  }
  return 0;
}

function plan(model,{baseline=false,tune=!baseline,cache=!baseline,fastNoise=!baseline,
  fuse=!baseline,merge=!baseline,fold=!baseline,compact=true,shareRGB=model.magic!=='SCD1'&&!baseline,
  fineBaseline=false,columnCuts={},carry=!fineBaseline,prune=!fineBaseline,fastUp=!fineBaseline}={}) {
  const {C,H1,H2,V,T,a=model.p,layers}=model;
  const fine=model.magic==='SCD3',flow=model.magic==='SCD2'||fine;
  const transient=fine&&carry;
  if(flow)merge=false; // keep each routed segment on one expert axis
  if(flow)fastNoise=true;
  const routes={};
  const [l1,mid,l2,l3,up1,up2,rgb]=layers;
  // Only recycle x[p] immediately if no OTHER L3 phase can still
  // read it through a shifted channel. Otherwise use the full barrier.
  const recycle=!flow&&fuse&&fastNoise&&T>1&&(!l3.shift||4*Math.floor(l3.input/l3.shift)<=H2);
  const defs=new Set([fs.readFileSync(path.join(__dirname,'Runtime.tolk'),'utf8')]);
  if(fastNoise)defs.add(noiseSource(C));
  if(flow)defs.add(euler(C));
  const cached=l=>cache&&l.words&&T>=3;
  const pages=[],seen=new Map(),inputs={},programs={};
  let active;
  function page(cell) {
    const key=cell.hash().toString('hex');
    if(!seen.has(key)) {
      assert(cell.toBoc().length<=62000,'page too large');
      seen.set(key,pages.length);pages.push(cell);
    }
    const id=seen.get(key);
    active.add(id);
    return id;
  }
  function matrix(l,dynamic,first=0,count=l.rows) {
    active=inputs[l.name]??=new Set();
    assert(l.input<=240&&count<=255,l.name+' exceeds TVM matrix limits');
    const intervals=certify(l,T);
    // Supplying explicit intervals and a chunk bypasses Fusion's SCF
    // table layout. The arithmetic kernel consumes the certified bounds.
    const layer={...l,words:dynamic||l.place,b:dynamic||l.place?null:Uint16Array.from(l.b,v=>v+32768)};
    const p=select(layer,{first,count,intervals,stackBias:true},tune);
    (programs[l.name]??=[]).push({cells:p.cells,bytes:p.bytes,estimate:p.estimate,defs:p.defs,
      terms:p.terms,chunk:p.chunk,layout:p.layout,ratio:p.ratio});
    if(dynamic)biases(l,p.selected,T,defs,page,cached(l),fold);
    const chunks=p.chunks.map(c=>'pages.mustGet('+page(c)+')');
    assert(chunks.length<=4,'split matrix '+l.name);
    const code=chunks.length===1?chunks[0]:'beginCell()'+chunks.map(x=>'.storeUint(0x8ad8,16).storeRef('+x+')').join('')+'.endCell()';
    if(l.place)return 'applyWords('+positions(l,p.selected,defs,page)+',x,'+code+')';
    return code;
  }
  const splitAt={};
  for(const [i,l] of [l1,mid,l2,l3].entries()){
    const sources=[[[0,C]],null,[[4,H1],[8,V]],[[12,H2],[0,C]]][i];
    const original=l.input>224||l.rows*l.input>34000?Math.floor(l.input/2):0;
    const cut=splitAt[l.name]=fine?(columnCuts[l.name]??(fineBaseline?original:columnCut(l))):0;
    for(const [from,to,suffix] of cut?[[0,cut,'Left'],[cut,l.input,'Right']]:[[0,l.input,'']])
      defs.add(i===1?middle(l,from,to,suffix):gather(l,sources,false,from,to,suffix));
  }
  if(!fine)defs.add(gather(up1,[[16,C]]));
  for(const d of [C,H1,H2])defs.add(stitch(d));
  defs.add(saveGroup(V,4));
  const parts=[],blocks=[];
  const emit=(name,n,body,split=false)=>{
    const start=parts.length;
    for(let i=0;i<n;i++)parts.push(split?{name,phase:i>>1,part:i%2}:{name,phase:i});
    blocks.push(`
    if(local<${start+n}) {
        val p=${split?'(local-'+start+')/2':'local-'+start};
        ${body}
        return null;
    }`);
  };
  const alpha=a.reduceRight((s,v,i)=>'(t=='+(i+Number(!recycle))+'?'+v+':'+s+')','0');
  emit('noise',4,flow?`
        if(t==0) {job.source.set(p,retain${C}(sampleNoise(job.seed,0,p,0,[])));}
        else {
            val k=${alpha};
            val x=reload${C}(job.source.mustGet(p));
            val y=reload${C}(job.source.mustGet(16+p));
            job.source.set(p,retain${C}(mixPlanes(x,y,k,64-k,32*REP,63*REP)));
        }`:recycle?`
        job.source.set(p,retain${C}(sampleNoise(job.seed,0,p,0,[])));`:`
        var old:array<int> = [];
        if(t!=0){old=reload${C}(job.source.mustGet(16+p));}
        val out=${fastNoise?'sampleNoise(job.seed,t,p,':'drawPlane(job.seed,t,p,'+C+','}${alpha},old);
        job.source.set(p,retain${C}(out));`);
  for(const [i,l] of layers.slice(0,4).entries()) {
    active=inputs[l.name]??=new Set();
    const code=flow?null:matrix(l,true);
    const bias=cached(l)?'cached'+l.name+'(mutate job,pages,t,p)':'bias'+l.name+'(pages,job.attrs,t,p)';
    const op=flow?flowLayer(l,T,defs,page,routes,compact,splitAt[l.name]):
      'applyWords('+(cached(l)?'b':bias)+',input'+l.name+'(job.source'+(i===1?'':',p')+'),'+code+')';
    const load=flow?'val b=bias'+l.name+'(mutate job,pages,t,p);\n        ':
      cached(l)?'val b='+bias+';\n        ':'';
    if(recycle&&i===3) {
      emit('L3',4,load+`
        val x0=${op};
        if(t==${T-1}) {job.source.set(16+p,retain${C}(x0));}
        else {job.source.set(p,retain${C}(sampleNoise(job.seed,t+1,p,${alpha},x0)));}`);
      continue;
    }
    const output=expr=>i===1?
      'val out=save'+V+'n4('+expr+');\n        '+seq(4,j=>'job.source.set('+(8+j)+',refAt(out,'+j+'));').join('\n        '):
      'job.source.set('+(4*i+4)+'+p,retain'+l.rows+'('+expr+'));';
    if(splitAt[l.name]){
      const read='readBias'+l.rows+'(job.source.mustGet(33))';
      const save='job.source.set(33,saveBias'+l.rows+'(subtotal));';
      emit(l.name,i===1?2:8,`
        if((local&1)==${parts.length%2}) {
            ${load}val subtotal=${op.left};
            ${transient?'if(boundary(job.step)){'+save+'}else{carry=subtotal;}':save}
        }else{
            ${output(op.right(transient?'(carry==null?'+read+':carry!)':read))}
            ${transient?'if(carry==null){job.source.delete(33);}else{carry=null;}':'job.source.delete(33);'}
        }`,true);
    }
    else emit(l.name,i===1?1:4,load+output(op));
  }
  const round=parts.length;
  if(fine){
    // Transpose channels [ch,dy,dx] into four phase-major tuples.
    const save=decoderIO(up1,4,defs);
    const picks=seq(C,i=>{
      const depth=C-1+i-(4*(i%(C/4))+Math.floor(i/(C/4)));
      return depth<256?depth+' s() PUSH':depth+' PUSHINT PICK';
    });
    defs.add(`
fun expandLatent(x:array<int>):array<int> asm
    "${C} PUSHINT UNTUPLEVAR ${picks.join(' ')} ${C} PUSHINT TUPLEVAR ${C} PUSHINT ROLLREVX ${C} PUSHINT DROPX"`);
    emit('unfold',4,`
        job.dest.set(p,${save}(expandLatent(reload${C}(job.source.mustGet(16+p)))));
        if(p==3){job.source=job.dest;job.dest=[];}`);
    // Keep a flat phase dictionary but put the directions on separate
    // chains when each direction occupies a whole number of cells.
    const q=up2.shift?Math.floor(up2.input/up2.shift):0;
    const packed=fastUp&&q%4===0&&indexed(up2.input,q);
    const storeUp=packed?decoderIO(up2,1,defs,true):'retain'+up1.rows;
    if(!packed){
      defs.add(stitch(up1.rows));
      defs.add(gather(up2,[[0,up2.input]],'flat'));
    }
    const up=matrix(up1,false);
    const value=storeUp+'(applyMatrix(x,'+up+'))';
    emit('UP1',16,`
        val x=inputUP1(job.source,p);
        job.dest.set(p,${packed?'refAt('+value+',0)':value});
        if(p==15){job.source=job.dest;job.dest=[];}`);
  }
  for(const [l,next] of (fine?[[up2,rgb]]:[[up1,up2],[up2,rgb]])) {
    const split=l.rows>255?2:1, per=l.rows/split;
    const save=decoderIO(next,4/split,defs);
    const calls=seq(split,i=>{
      const code=matrix(l,false,i*per,per);
      return save+'('+(l.place?code:'applyMatrix(x,'+code+')')+')';
    });
    const out=split===1?calls[0]:'beginCell()'+seq(4,i=>'.storeRef(refAt(y'+(i>>1)+','+(i%2)+'))').join('')+'.endCell()';
    const n=l.side*l.side/16;
    emit(l.name,n,`
        val x=input${l.name}(job.source,p);
        ${split===1?'':calls.map((v,i)=>'val y'+i+'='+v+';').join('\n        ')}
        job.dest.set(p,${out});${fine&&prune?`
        if(p>=8 && p<15){job.source.delete(p-4);}`:''}
        if(p==${n-1}) {job.source=job.dest;job.dest=[];}`);
  }
  const color=matrix(rgb,false);
  // The modulo phase at the opposite edge still supplies the inner
  // lanes after a shift. Only retire interior rows after their last use.
  const dropRows=fine&&prune&&shareRGB&&indexed(rgb.input,rgb.shift?Math.floor(rgb.input/rgb.shift):0);
  emit('RGB+WebP',8,`
        val mat=${color};
        ${stripe(rgb,defs,shareRGB)}${dropRows?`
        if(p==4 || p==6){
            val base=16-2*p;
            ${seq(4,i=>'job.source.delete(base+'+i+');').join('\n            ')}
        }`:''}
        if(p==7){return finishImage(heads);}
        job.tail=heads;`);
  inputs['RGB+WebP']=inputs.RGB;
  assert(pages.length<=1024,'page dictionary');
  const trace=[];
  const prefix=recycle?4:0, period=round-prefix;
  for(let t=0;t<T;t++)for(const p of parts.slice(t?prefix:0,round)) {
    if(recycle&&p.name==='L3'&&t<T-1)
      trace.push({...p,t,name:'L3+re-noise',check:'re-noise'});
    else trace.push({...p,t,name:p.name==='noise'&&t?(flow?'Euler':'re-noise'):p.name});
  }
  inputs['L3+re-noise']=inputs.L3;
  trace.push(...parts.slice(round));
  defs.add(`
const PAGE_COUNT=${pages.length}
fun segment(mutate job:Inference,pages:Pages${transient?',mutate carry:array<int>?':''}):cell? {
    val step=job.step as int;
    job.step+=1;
    val t=${recycle?'max(0,(step-4)/13)':'step/'+round};
    val local=${recycle?'step<4?step:':''}step<${prefix+period*T}?${recycle?'4+(step-4)%13':'step%'+round}:step-${period*(T-1)};
    ${blocks.join('')}
    throw 408;
}`);
  function schedule(cuts=trace.map((_,i)=>i+1)) {
    assert(cuts.at(-1)===trace.length&&cuts.every((v,i)=>Number.isInteger(v)&&v>(cuts[i-1]??0)));
    const masks=[];
    for(const i of cuts) {
      const k=i>>8;
      masks[k]=(masks[k]??0n)|(1n<<BigInt(i%256));
    }
    const stop=Array.from({length:masks.length},(_,i)=>
      'if(step<'+256*(i+1)+'){return (('+String(masks[i]??0n)+'>>(step&255))&1)!=0;}').join('\n    ');
    const runtime=`
const STEPS=${cuts.length}
fun boundary(step:int):bool {
    ${stop}
    throw 408;
}
fun advance(mutate job:Inference,pages:Pages):cell? {
    ${transient?'var carry:array<int>?=null;':''}
    do {
        val image=segment(mutate job,pages${transient?',mutate carry':''});
        if(image!=null){return image;}
    } while(!boundary(job.step));
    return null;
}`;
    return {'network.tolk':[...defs,runtime].join('\n'),'raster.tolk':wideRaster({inPlace:true})};
  }
  return {pages,inputs,trace,schedule,programs,merge,routes,transient};
}
module.exports={plan};
