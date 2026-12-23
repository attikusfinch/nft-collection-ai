const assert=require('node:assert/strict');
const {randomBytes}=require('node:crypto');
const {beginCell,Dictionary}=require('@ton/core');
const {raster}=require('./raster.cjs');
const {plane,seq}=require('./kernel.cjs');
const {probe}=require('../turbo/vm.cjs');
const {encode}=require('./codec.cjs');
const {snake}=require('./content.cjs');
async function main() {
  const {run}=await probe(raster()+`
get fun rows(a:array<int>,b:array<int>,c:array<int>,d:array<int>,e:array<int>,f:array<int>,g:array<int>,h:array<int>):cell {
    return raster(a,b,c,d,e,f,g,h);
}
get fun join(root:cell):cell {
    return joinImage(createMapFromLowLevelDict<uint4,cell>(root.beginParse().loadDict()));
}
fun onInternalMessage() {}
`);
  const rgb=randomBytes(3*64*64);
  const ref=encode(rgb);
  const bands=Dictionary.empty(Dictionary.Keys.Uint(4),Dictionary.Values.Cell());
  let total=0;
  for(let i=0;i<8;i++) {
    const args=seq(8,j=>seq(4,q=>plane(rgb,64,3,(2*i+(q>>1))*16+2*j+(q&1))).flat());
    const res=await run('rows',args);
    if(!i) console.log('one band',res.gas);
    const block=res.reader.readCell();
    total+=res.gas;
    for (let r=0;r<4;r++) {
      const actual=Buffer.concat(block.refs[r].refs.map(snake));
      const at=48+(r*8+i)*384;
      assert.deepEqual(actual,ref.subarray(at,at+384),'row group '+r);
    }
    bands.set(i,block);
  }
  const result=await run('join',[beginCell().storeDict(bands).endCell()]);
  console.log('join',result.gas,'total',total+result.gas);
  assert.deepEqual(snake(result.reader.readCell()),ref);
}
if (require.main===module) main().catch(e=>{console.error(e.stack.slice(0,1350));process.exitCode=1;});
module.exports={snake};
