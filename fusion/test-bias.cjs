// Check full-width and four-register pages with 1..6 active factors.
// Synthetic carry cases include a top lane close to the maximum 65535.
const assert=require('node:assert/strict');
const {fitFour,biasLoader,storeBias}=require('./grid.cjs');
const {probe}=require('../turbo/vm.cjs');
const {seq}=require('./kernel.cjs');
const {pack,unpack}=require('../turbo/simd.cjs');

async function runTests() {
  const tests=[];
  for(let width=1;width<=6;width++)for(const size of [13,24,96,125]) {
    const names=seq(width,i=>'x'+i);
    const prefix='t'+width+'x'+size;
    const defs=[];
    for(const group of [3,4]) {
      const name=prefix+'g'+group;
      const loader='load'+name;
      defs.push(biasLoader(size,true,true,width,loader,group)+
        'get fun '+name+'('+names.map(k=>k+':cell').join(',')+'):array<int>{return '+loader+'('+names.join(',')+');}');
    }
    tests.push({prefix,width,size,code:defs.join('\n')});
  }
  const {run}=await probe(tests.map(t=>t.code).join('\n')+'\nfun onInternalMessage(){}');
  let count=0,old=0,compact=0;
  for(const {prefix,width,size} of tests) {
    const groups=seq(width,i=>({columns:seq(3,t=>seq(size,j=>pack(seq(16,k=>
      (i===0?(width===1?20000:43500):0)+(t*1517+i*531+j*739+k*27)%3200))))}));
    const original=structuredClone(groups);
    assert(fitFour(groups));
    for(let k=0;k<4;k++) {
      const column=(i)=>(i*k+k)%3;
      const expected=seq(size,j=>original.reduce((s,g,i)=>s+g.columns[column(i)][j],0n));
      for(const group of [3,4]) {
        const rows=group===4?groups:original;
        const args=rows.map(({columns},i)=>storeBias(columns[column(i)],group));
        const result=await run(prefix+'g'+group,args);
        const actual=result.reader.readTuple();
        for(const x of expected)assert.deepEqual(unpack(actual.readBigNumber()),unpack(x));
        assert.equal(actual.remaining,0);
        if(group===3)old+=result.gas;else compact+=result.gas;
        count++;
      }
    }
  }
  const row=x=>[0n,0n,0n,BigInt(x)<<240n];
  for(const groups of [
    [{columns:[row(65535)]}],
    [{columns:[row(32768)]},{columns:[row(32767)]}],
    [{columns:[row(100),row(50000)]},{columns:[row(1)]}],
  ]) {
    const before=structuredClone(groups);
    assert.equal(fitFour(groups),false);
    assert.deepEqual(groups,before);
  }
  assert(compact<old);
  console.log(count,'TVM bias loads match, three/four-register gas',old,compact);
}
if(require.main===module)runTests().catch(e=>{console.error(e.stack.slice(0,1800));process.exitCode=1;});
module.exports={runTests};
