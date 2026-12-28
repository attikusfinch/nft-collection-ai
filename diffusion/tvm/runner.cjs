'use strict';
const assert=require('node:assert/strict');
const {beginCell,Cell,Dictionary}=require('@ton/core');
const {probe,compileTolk}=require('../../turbo/vm.cjs');
const {dictionary,stats,uploadsFor}=require('../../turbo/model.cjs');
const {plane}=require('../../fusion/kernel.cjs');
const {imageData}=require('../../fusion/content.cjs');
const {encode}=require('../../fusion/codec.cjs');
const {margin}=require('../../fusion/schedule.cjs');
const {tags,infer}=require('./infer.js');

const src=`import "network"
get fun simulate(data:cell,state:cell,attrs:int,seed:int):(cell,bool) {
    val pages=createMapFromLowLevelDict<uint10,cell>(data.beginParse().loadDict());
    var job=state.beginParse().isEmpty()?initInference(attrs,seed):Inference.fromCell(state);
    val image=advance(mutate job,pages);
    if(image!=null){return (image,true);}
    return (job.toCell(),false);
}
fun onInternalMessage() {}`;
const payload=pages=>beginCell().storeDict(dictionary(pages)).endCell();
// Count occurrences, including duplicate subtrees. Request-dependent
// equality of two planes must never reduce the budget for the next order.
const treeCells=c=>1+c.refs.reduce((sum,r)=>sum+treeCells(r),0);

async function sizeOf(p,cuts) {
  const {code}=await compileTolk(src,p.schedule(cuts));
  const data=payload(p.pages),state=stats(data,code);
  const bytes=uploadsFor(p.pages).uploads.map(c=>c.toBoc().length);
  return {pages:p.pages.length,bytes:bytes.reduce((a,b)=>a+b),maxBytes:Math.max(...bytes),
    modelCells:stats(data).cells,codeCells:stats(code).cells,fixedCells:state.cells,depth:state.depth};
}
function request(y,seed) {
  const breed=tags(y,seed)[0]%4;
  return 64*y[0]+8*(y[1]&7)+((y[1]&8)<<12)+y[2]+y[3]*256+y[4]*2048+y[5]*16384+breed*65536;
}
function checkPhase(state,part,expected) {
  const {name,phase,t}=part,base={noise:0,Euler:0,'re-noise':0,L1:4,MID:8,L2:12,L3:16}[name];
  if(base===undefined)return;
  const s=state.beginParse();
  s.skip(18+64+16);
  const grid=s.loadDict(Dictionary.Keys.Uint(8),Dictionary.Values.Cell());
  const x=expected.get(name+t),d=x.length/64;
  for(const p of name==='MID'?[0,1,2,3]:[phase]) {
    let c=grid.get(base+p),i=0;
    const values=plane(x,8,d,p);
    while(c) {
      const row=c.beginParse();
      while(row.remainingBits) {
        assert.equal(row.loadUintBig(246),values[i],name+' t='+t+' phase='+p+' channel='+i);
        i++;
      }
      c=c.refs[0];
    }
    assert.equal(i,d);
  }
}
async function runner(model,p,cuts,{full=false,verbose=false}={}) {
  const {run}=await probe(src,p.schedule(cuts));
  const markers=p.pages.map((_,i)=>beginCell().storeUint(i,10).endCell());
  const cache=new Map();
  const inputs=(y,seed)=>cuts.map((end,j)=>{
    const parts=p.trace.slice(cuts[j-1]??0,end);
    const ids=new Set();
    for(const part of parts) {
      const bank=p.routes[part.name];
      if(bank) {
        const k=bank.route===null?0:bank.route===0?tags(y,seed)[0]:y[bank.route];
        const matrix=bank.matrices[part.t*bank.experts+k];
        ids.add((matrix.slices?.[part.part]??matrix).id);
        for(const v of bank.common)ids.add(v);
        for(const v of bank.phases[part.phase])ids.add(v);
        if(part.t===0)for(const v of bank.initial[part.phase])ids.add(v);
      } else for(const v of p.inputs[part.name]??[])ids.add(v);
    }
    const key=full?'full':[...ids].join('/');
    if(!cache.has(key))cache.set(key,payload(full?p.pages:p.pages.map((c,id)=>ids.has(id)?c:markers[id])));
    return cache.get(key);
  });
  return async(y,seed)=>{
    if(Object.keys(p.routes).length)cache.clear();
    const attrs=request(y,seed),expected=new Map();
    const data=inputs(y,seed);
    const rgb=await infer(model,y,seed,(name,x,t)=>expected.set(name+t,x));
    let state=Cell.EMPTY,peakCells=0;
    const gas=[],parts={},memory={};
    for(const [j,end] of cuts.entries()) {
      const part=p.trace[end-1];
      const result=await run('simulate',[data[j],state,attrs,seed],1000000);
      state=result.reader.readCell();
      const done=result.reader.readBoolean();
      assert.equal(done,j===cuts.length-1);
      gas.push(result.gas);
      const batch=p.trace.slice(cuts[j-1]??0,end);
      const label=[...new Set(batch.map(v=>v.name))].join('/');
      parts[label]=(parts[label]??0)+result.gas;
      if(verbose)console.log(j,part.name,part.phase,result.gas,stats(state).cells);
      if(!done) {
        const cells=treeCells(state);
        peakCells=Math.max(peakCells,cells);
        memory[label]=Math.max(memory[label]??0,cells);
        // A small model can span multiple rounds in one segment. Each
        // slot holds only its last write. Calibration also checks every
        // individual phase before any later round can reuse that slot.
        const writes=new Map();
        for(const v of batch) {
          if(v.part===0)continue; // a column subtotal, not a layer output
          const x=v.check?{...v,t:v.t+1,name:v.check}:v;
          writes.set((x.name==='re-noise'||x.name==='Euler'?'noise':x.name)+x.phase,x);
        }
        for(const x of writes.values())checkPhase(state,x,expected);
      }
    }
    const actual=imageData(state,true),want=encode(rgb);
    if(!actual.equals(want)) {
      const at=want.findIndex((v,i)=>actual[i]!==v);
      throw Error('WebP mismatch byte '+at+' got '+actual[at]+' expected '+want[at]);
    }
    return {parts,total:gas.reduce((a,b)=>a+b),peak:Math.max(...gas),padded:Math.max(...margin(gas)),
      peakCells,gas,hash:state.hash().toString('hex'),...(model.magic==='SCD3'?{memory}:{})};
  };
}
module.exports={runner,sizeOf};
