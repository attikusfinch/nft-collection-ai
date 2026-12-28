'use strict';
const fs=require('node:fs'),path=require('node:path');
const assert=require('node:assert/strict');
const {generate}=require('./flow-random.cjs');
const {readModel}=require('./infer.js');
const {plan}=require('./compiler.cjs');
const {runner}=require('./runner.cjs');
const {measure}=require('./test-flow.cjs');

async function compare(opts,quick) {
  const model=readModel(generate({...opts,place:['UP1'],edge:'repeat'}));
  assert.deepEqual(model.layers.slice(4).map(l=>l.sites),[64,1,1]);
  const result=await measure(model,{quick});
  const first=result.profiles[0];
  async function control(m,shareRGB) {
    const run=await runner(m,plan(m,{shareRGB}),result.cuts);
    const {parts,total,peak,padded,hash}=await run(first.y,BigInt(first.seed));
    assert(padded<=930000);
    return {parts,total,peak,padded,hash};
  }
  // The only change for this control is the padding flag. Keep the same
  // matrices, biases, job, RGB implementation and transaction boundaries.
  const zero=await control({...model,layers:model.layers.map(l=>({...l,edge:undefined}))},true);
  assert.notEqual(zero.hash,first.hash);
  const old=await control(model,false);
  assert.equal(old.hash,first.hash);
  return {...result,zero,unshared:old,edgeCost:result.total-zero.total,saved:old.total-result.total};
}
async function main(args) {
  const quick=args.includes('--quick'),report={};
  for(const A of [64,96])for(const decoderDensity of [.35,.50]) {
    const name='a'+A+'d'+Math.round(100*decoderDensity);
    if(args.some(s=>!s.startsWith('--'))&&!args.includes(name))continue;
    const r=report[name]=await compare({A,B:A/2,density:.30,decoderDensity},quick);
    console.log(name,r.profiles.length,'matched',r.total,r.peak,r.padded,r.cells8,r.edgeCost,r.saved);
    if(!quick) {
      const file=path.join(__dirname,'decoder-report.json');
      const prev=fs.existsSync(file)?JSON.parse(fs.readFileSync(file,'utf8')):{};
      fs.writeFileSync(file,JSON.stringify({...prev,...report},null,2)+'\n');
    }
  }
}
main(process.argv.slice(2)).catch(e=>{console.error(e.stack.slice(0,1500));process.exitCode=1;});
