const assert=require('node:assert/strict');
const {createHash}=require('node:crypto');
const {beginCell,Dictionary,Cell}=require('@ton/core');
const {probe}=require('../turbo/vm.cjs');
const {jpeg,jpegLayout}=require('./spectral.cjs');
const {spectralRaster}=require('./spectral-raster.cjs');
const {seq,plane}=require('./kernel.cjs');
const {snake}=require('./test-raster.cjs');
async function test(spec=[28,10]) {
  const {K,header}=jpegLayout(spec);
  const code=spectralRaster(spec)+`
get fun pack(input:array<int>):cell {return packBands(input);}
get fun sample(root:cell,idx:int):(${seq(8,()=>'int').join(',')}) {
  val grid=createMapFromLowLevelDict<uint8,cell>(root.beginParse().loadDict());
  return ordered(frequencies(grid),idx);
}
get fun group(root:cell,hi:int,lo:int,end:cell):cell {
  val grid=createMapFromLowLevelDict<uint8,cell>(root.beginParse().loadDict());
  val words=frequencies(grid);
  var tail=hi==${K}?jpegEnd():end;
  var j=hi;
  repeat(hi-lo) {
      j-=1;
      tail=frequencyScan(words,j,tail);
  }
  return lo==0?jpegHeader(tail):tail;
}
fun onInternalMessage() {}
`;
  const {run}=await probe(code);
  for(const mode of ['ramp','edges','scrambled']) {
    const v=Uint8Array.from({length:K*256},(_,i)=>{
      const lane=Math.floor(i/K);
      return mode==='ramp'?(lane+i%K)&127:mode==='edges'?((lane+i%K)&1?127:0):((i*149)^(lane*73)^(i>>7))&127;
    });
    const ref=Buffer.from(jpeg(v,spec));
    const grid=Dictionary.empty(Dictionary.Keys.Uint(8),Dictionary.Values.Cell());
    for(let p=0;p<16;p++)grid.set(p,(await run('pack',[plane(v,16,K,p,0,K,'paired')])).reader.readCell());
    const root=beginCell().storeDict(grid).endCell();
    for(let j of [0,1,K-1]) {
      const r=await run('sample',[root,j]);
      const bytes=seq(8,()=>r.reader.readBigNumber().toString(16).padStart(64,'0'));
      assert.deepEqual(Buffer.from(bytes.join(''),'hex'),Buffer.from(seq(256,i=>v[i*K+j])));
    }
    let tail=Cell.EMPTY,total=0,peak=0;
    for(let hi=K;hi>0;hi-=20) {
      const r=await run('group',[root,hi,Math.max(hi-20,0),tail],1500000);
      tail=r.reader.readCell();
      total+=r.gas;peak=Math.max(peak,r.gas);
    }
    const got=snake(tail);
    const error=got.findIndex((v,i)=>v!==ref[i]);
    assert(got.equals(ref),'JPEG byte '+error+', '+got[error]+' vs '+ref[error]+' (header '+header.length+')');
    console.log(mode,got.length,'bytes exact. Gas',total,'peak',peak,'depth',tail.depth());
  }
}
if(require.main===module)test(process.argv[2]?JSON.parse(process.argv[2]):undefined).catch(e=>{console.error(e.stack.slice(0,1800));process.exitCode=1;});
module.exports={test};
