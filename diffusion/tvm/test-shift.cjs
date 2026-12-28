'use strict';
// Isolate L2 gather including the grid dictionary, without the dot product.
const assert=require('node:assert/strict');
const {beginCell,Dictionary}=require('@ton/core');
const {probe}=require('../../turbo/vm.cjs');
const {plane}=require('../../fusion/kernel.cjs');
const {gather:expected}=require('../../fusion/test-kernel.cjs');
const {gather}=require('./spatial.cjs');
const {small,large}=require('./random.cjs');

async function measure({H1,V}) {
  const d=H1+V, shifts=[0,16,8,4];
  const x=Uint8Array.from({length:64*d},(_,i)=>(i*31+Math.floor(i/17)+Math.floor(i/367))%64);
  const grid=Dictionary.empty(Dictionary.Keys.Uint(8),Dictionary.Values.Cell());
  for(let i=4;i<12;i++){
    const xs=plane(x,8,d,i%4,i<8?0:H1,i<8?H1:V);
    let tail;
    for(let j=xs.length-4;j>=0;j-=4) {
      const b=beginCell();
      for(const v of xs.slice(j,j+4))b.storeUint(v,246);
      if(tail)b.storeRef(tail);
      tail=b.endCell();
    }
    grid.set(i,tail);
  }
  const data=beginCell().storeDict(grid).endCell();
  const layer=shift=>({name:'Test'+shift,input:d,side:8,shift});
  const methods=shifts.map(k=>gather(layer(k),[[4,H1],[8,V]])+`
get fun measure${k}(data:cell,p:int):array<int> {
    return inputTest${k}(createMapFromLowLevelDict<uint8,cell>(data.beginParse().loadDict()),p);
}`);
  const {run}=await probe('type Grid=map<uint8,cell>\n'+methods.join('\n')+'\nfun onInternalMessage(){}');
  for(const k of shifts) {
    let total=0;
    for(let i=0;i<4;i++) {
      const {reader,gas}=await run('measure'+k,[data,i]);
      const tuple=reader.readTuple();
      for(const value of expected(layer(k),x,i))assert.equal(tuple.readBigNumber(),value);
      total+=gas;
    }
    console.log('L2 inputs',d,'divisor',k,'4 phases',total);
  }
}
measure(small).then(()=>measure(large)).catch(e=>{console.error(e.stack.slice(0,1200));process.exitCode=1;});
