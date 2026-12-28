'use strict';
// A code change changes the address and therefore the random draw.
// Subtract the matching same-seed getter for each mint before comparing
// dispatch, checkpoint accounting and message overhead.
const assert=require('node:assert/strict');
const {load,signature}=require('./calibrate.cjs');
const {runner}=require('../tvm/runner.cjs');
const {dump,fail}=require('./sandbox.cjs');
const cal=require('./calibration.json');
const before=require('./lean-before.json'),after=require('./mint.json');
const baseline='1ec50872f2d097dd523ec0751a4c31beb24f17e32b3a547168321742f0d58a78';
const sum=a=>a.reduce((x,y)=>x+y,0);
async function main(src){
  const {model,spec,sha256}=load(src);
  assert(sha256===baseline&&after.sha256===baseline,'This comparison is specific to the lean release candidate');
  assert.equal(signature(spec,cal.cuts),cal.signature);
  const run=await runner(model,spec,cal.cuts);
  async function measure(mint){
    const ref=await run(mint.nft.labels,BigInt(mint.nft.traits.Seed));
    const segments=mint.gas.slice(1,-2);
    assert.equal(segments.length,ref.gas.length);
    const overhead=segments.map((g,i)=>g-ref.gas[i]);
    return {price:mint.price,gas:sum(mint.gas),getter:ref.total,extra:sum(overhead),overhead};
  }
  const a=await measure(before),b=await measure(after);
  const saved=a.overhead.map((v,i)=>v-b.overhead[i]);
  dump('overhead',{sha256,before:a,after:b,saved});
  console.log('segment overhead',a.extra,b.extra,'saved',sum(saved),'range',Math.min(...saved),Math.max(...saved));
}
main(process.argv[2]).catch(fail);
