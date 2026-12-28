'use strict';
const {shapes}=require('../tvm/test-fine.cjs');
const {generate}=require('../tvm/flow-random.cjs');
const {runner}=require('../tvm/runner.cjs');
const {profile,load}=require('./calibrate.cjs');
const {build,fail,dump}=require('./sandbox.cjs');

async function dense(){
  const density={L1:.25,MID:.27,L2:.25,L3:.27};
  const bytes=generate({...shapes.h192d20,C:128,A:96,B:48,T:4,fine:2,
    decoderDensity:{UP1:.40,UP2:.38,RGB:.50},density});
  const snap=process.argv.includes('--cached')?
    {...load(bytes),cal:require('./dense.json')}:await profile(bytes,'dense.json');
  const {model,spec,cal}=snap;
  const r=await (await runner(model,spec,cal.cuts))([3,11,7,4,7,1],(1n<<64n)-1n);
  let capacity,accepted=true;
  try{capacity=(await build(undefined,undefined,snap)).capacity;}
  catch(e){if(!e.capacity)throw e;capacity=e.capacity;accepted=false;}
  const result={sha256:cal.sha256,density,segments:cal.cuts.length,firstGas:r.total,parts:r.parts,
    maxGas:Math.max(...cal.gas),sumMax:cal.gas.reduce((a,b)=>a+b),job:cal.job,...capacity,accepted};
  console.log(result);
  dump('dense-cost',result);
}
dense().catch(fail);
