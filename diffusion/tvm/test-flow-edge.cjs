'use strict';
const assert=require('node:assert/strict');
const {generate}=require('./flow-random.cjs');
const {readModel}=require('./infer.js');
const {measure}=require('./test-flow.cjs');

async function main() {
  const shape={C:8,H1:24,H2:24,U:4,V:4,A:12,B:8};
  const cases=[
    // The skip uses local x even when the last input group is shifted.
    {T:3,p:[63,1],shift:4,routes:[null,3,null,2],anchor:3,unit:3},
    {T:1,shift:0,routes:[null,null,null,null],place:false},
    {T:2,shift:8,routes:[0,1,2,5],anchor:0},
    // No local group, odd channel counts, and independently selected
    // edge modes exercise both chain and indexed readers.
    {T:1,shift:4,place:['UP1'],edge:'repeat'},
    {T:1,shift:8,A:15,B:9,place:['UP1'],edge:['UP2','RGB']},
    {T:1,shift:8,place:['UP1'],edge:['UP1','RGB']},
    {T:1,shift:0,place:['UP1'],edge:'repeat'}
  ];
  for(const opts of cases) {
    const m=readModel(generate({...shape,...opts}));
    const result=await measure(m,{quick:true});
    assert.equal('Euler' in result.parts,opts.T!==1);
    console.log('matched',opts.T,opts.routes,result.total);
  }
}
main().catch(e=>{console.error(e.stack.slice(0,1200));process.exitCode=1;});
