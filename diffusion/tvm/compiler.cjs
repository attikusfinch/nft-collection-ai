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
const {middle,gather,decoderIO,saveGroup,stripe}=require('./spatial.cjs');

function plan(model,{baseline=false,tune=!baseline,cache=!baseline,fastNoise=!baseline,
  fuse=!baseline,merge=!baseline,fold=!baseline,compact=true,shareRGB=model.magic==='SCD2'&&!baseline}={}) {
  const {C,H1,H2,V,T,a=model.p,layers}=model;
  const flow=model.magic==='SCD2';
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
  defs.add(gather(l1,[[0,C]]));
  defs.add(middle(mid));
  defs.add(gather(l2,[[4,H1],[8,V]]));
  defs.add(gather(l3,[[12,H2],[0,C]]));
  defs.add(gather(up1,[[16,C]]));
  for(const d of [C,H1,H2])defs.add(stitch(d));
  defs.add(saveGroup(V,4));
  const parts=[],blocks=[];
  const emit=(name,n,body)=>{
    const start=parts.length;
    for(let i=0;i<n;i++)parts.push({name,phase:i});
    blocks.push(`
    if(local<${start+n}) {
        val p=local-${start};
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
    const op=flow?flowLayer(l,T,defs,page,routes,compact):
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
    emit(l.name,i===1?1:4,load+(i===1?
      'val out=save'+V+'n4('+op+');\n        '+seq(4,j=>'job.source.set('+(8+j)+',refAt(out,'+j+'));').join('\n        '):
      'job.source.set('+(4*i+4)+'+p,retain'+l.rows+'('+op+'));'));
  }
  const round=parts.length;
  for(const [l,next] of [[up1,up2],[up2,rgb]]) {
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
        job.dest.set(p,${out});
        if(p==${n-1}) {job.source=job.dest;job.dest=[];}`);
  }
  const color=matrix(rgb,false);
  emit('RGB+WebP',8,`
        val mat=${color};
        ${stripe(rgb,defs,shareRGB)}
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
fun segment(mutate job:Inference,pages:Pages):cell? {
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
    do {
        val image=segment(mutate job,pages);
        if(image!=null){return image;}
    } while(!boundary(job.step));
    return null;
}`;
    return {'network.tolk':[...defs,runtime].join('\n'),'raster.tolk':wideRaster({inPlace:true})};
  }
  return {pages,inputs,trace,schedule,programs,merge,routes};
}
module.exports={plan};
