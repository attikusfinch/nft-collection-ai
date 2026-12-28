'use strict';
const assert=require('node:assert/strict');
const {generate}=require('./random.cjs');
const {readModel}=require('./infer.js');
const {test}=require('./test.cjs');

async function main() {
  const cases=[
    // The last group of shifted L3 inputs reaches x. Old x phases must
    // survive until the full L3 is done. Also exercise untimed caching.
    {C:9,H1:19,H2:22,U:4,V:7,A:11,B:10,shift:4,T:3,place:['UP1'],words:['MID'],time:[]},
    {C:16,H1:36,H2:36,U:10,V:8,A:16,B:12,shift:0,T:1,words:['L2','L3'],place:['UP2']},
    {C:16,H1:32,H2:32,U:8,V:8,A:16,B:12,shift:8,T:5,words:['L1','L2','MID','L3'],place:true}
  ];
  for(const opts of cases) {
    const result=await test(readModel(generate(opts)),{quick:true});
    assert.equal('L3+re-noise' in result.unmerged,opts.T===5);
    assert.equal('re-noise' in result.unmerged,opts.T===3);
    console.log('matched T='+opts.T,'shift='+opts.shift,result.total);
  }
}
main().catch(e=>{console.error(e.stack.slice(0,1200));process.exitCode=1;});
