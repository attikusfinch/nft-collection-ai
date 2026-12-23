// Exercise every signed DC difference in every byte position, including
// adjacent opposite extrema. Decode the Huffman bits independently of the
// scalar and TVM encoders. 0xff would require byte stuffing in a JPEG scan.
const assert=require('node:assert/strict');
const {probe,LOCAL_ADMIN}=require('../vm.cjs');
const {options}=require('../options.cjs');
const {build}=require('../model.cjs');
const {encode}=require('./infer.cjs');

function difference(byte){
  assert.notEqual(byte,255);
  const count=31-Math.clz32(255-byte);
  const amplitude=byte&((1<<count)-1);
  return count===0||amplitude>=(1<<(count-1))?amplitude:amplitude+1-(1<<count);
}

async function test(mode='--jpeg'){
  const {files}=await build(LOCAL_ADMIN,{...options([mode]),subset:[]});
  const {run}=await probe(`import "render"
    fun onInternalMessage(_in:InMessage){}
    get fun codes(x:int):int {return encodeDC(x);}`,files);
  let worst=0;
  for(let i=0;i<255;i++){
    const src=Array.from({length:32},(_,lane)=>((i+lane*127)%255)-127);
    const packed=src.reduce((n,v)=>n*256n+BigInt(v+128),0n);
    const {gas,reader}=await run('codes',[packed]);
    worst=Math.max(worst,gas);
    const bytes=Buffer.from(reader.readBigNumber().toString(16).padStart(64,'0'),'hex');
    assert.equal(bytes.length,32);
    for(let k=0;k<32;k++){
      assert.equal(difference(bytes[k]),src[k]);
      assert.equal(bytes[k],encode(src[k]));
    }
  }
  console.log(mode,'verified 255 signed values in all 32 TVM lanes, peak gas',worst);
}
if(require.main===module)test(process.argv.includes('--jpeg32')?'--jpeg32':'--jpeg').catch(e=>{console.error(e.stack?.slice(0,1200));process.exitCode=1;});
module.exports={test,difference};
