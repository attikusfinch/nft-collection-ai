const assert=require('node:assert/strict');
const {randomBytes}=require('node:crypto');
const {Cell}=require('@ton/core');
const {wideRaster}=require('./wide-raster.cjs');
const {seq,plane}=require('./kernel.cjs');
const {probe}=require('../turbo/vm.cjs');
const {encode}=require('./codec.cjs');
const {snake,imageData}=require('./content.cjs');
async function test(){
  const vars=seq(8,j=>'v'+j);
  const src=wideRaster({inPlace:!process.argv.includes('--baseline')})+`
get fun rows(tail:cell,${vars.map(x=>x+':array<int>').join(',')}):cell {
  return raster(tail.beginParse().isEmpty()?null:tail,${vars.map(x=>'rowParts('+x+')').join(',')});
}
get fun join(t:cell):cell {return finishImage(t);}
fun onInternalMessage() {}
`;
  const {run}=await probe(src);
  for(const rgb of [randomBytes(3*128*128),Buffer.alloc(3*128*128,255),Buffer.alloc(3*128*128)]) {
    const ref=encode(rgb);
    let cost=0,block=Cell.EMPTY;
    for(let i=7;i>=0;i--) {
      const args=seq(8,j=>seq(16,q=>plane(rgb,128,3,(4*i+(q>>2))*32+4*j+(q&3))).flat());
      const res=await run('rows',[block,...args]);
      if(!i)console.log('four scanlines × four stripes',res.gas);
      cost+=res.gas;
      block=res.reader.readCell();
      for(let r=0;r<4;r++) {
        const at=48+(r*8+i)*1536;
        const row=snake(block.refs[r]);
        assert.deepEqual(row,ref.subarray(at,48+(r+1)*12288),'stripe '+r+' phase '+i);
      }
    }
    const result=await run('join',[block]);
    const value=result.reader.readCell();
    assert.deepEqual(imageData(value,true),ref);
    console.log('header and index',result.gas,'total',cost+result.gas,'bytes',ref.length,'depth',value.depth());
  }
}
test().catch(e=>{console.error(e.stack.slice(0,1100));process.exitCode=1;});
