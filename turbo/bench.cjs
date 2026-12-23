const {select,dense,repeat}=require('./weights.cjs');
const {compile,pack,unpack}=require('./simd.cjs');
const {probe}=require('./vm.cjs');
const assert=require('node:assert/strict');
const source=`
fun executeLayer(xs:array<int>,code:cell):array<int> asm "CTOS" "BLESS" "EXECUTE"
get fun compute(xs:array<int>,program:cell):array<int> {
    return executeLayer(xs,program);
}
fun onInternalMessage() {}
`;
async function main() {
  const {run}=await probe(source);
  const m=select(20,5490);
  for(const name of ['pixel','face','detail','up8']) {
    const layer=m[name], skip=name==='detail';
    const prog=compile(layer,{certified:true});
    let state=123;
    const rand=mask=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return state>>>24&mask;};
    for(let test=0;test<3;test++){
      const lanes=repeat(16,p=>Uint8Array.from(repeat(layer.d+(skip?64:0),i=>{
        const max=i>=layer.d?255:63;
        return test===2?(p%2?0:max):rand(max);
      })));
      const xs=repeat(lanes[0].length,i=>pack(lanes.map(x=>x[i])));
      const ex=lanes.map(x=>dense(layer,x,undefined,skip?x.subarray(layer.d):null));
      const {gas,reader}=await run('compute',[xs,prog.code]);
      const t=reader.readTuple();
      assert.equal(t.remaining,layer.n);
      for(let i=0;i<layer.n;i++){
        const got=unpack(t.readBigNumber());
        assert.deepEqual(got,ex.map(x=>x[i]),name+' '+test+' '+i+' '+got+' vs '+ex.map(x=>x[i]));
      }
      if(!test)console.log({name,bytes:prog.bytes,cells:prog.cells,gas,estimate:prog.estimate,
        perMAC:(gas/layer.n/layer.d/16).toFixed(3)});
    }
  }
}
if(require.main===module)main().catch(e=>{console.error(e.message);process.exitCode=1});
module.exports={source};
