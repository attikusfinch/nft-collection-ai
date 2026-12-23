// Cross-check all generated JPEG bytes and thus the packing, row
// permutation, prediction, signed codewords and scan ordering in TVM.
const assert=require('node:assert/strict');
const {beginCell,Dictionary,Cell}=require('@ton/core');
const {probe}=require('../turbo/vm.cjs');
const {jpeg,jpegLayout}=require('./spectral.cjs');
const {highRaster}=require('./high-raster.cjs');
const {plane}=require('./kernel.cjs');
const {imageData}=require('./content.cjs');

async function test(spec=[28,6,256],group=8,split=false) {
  const {K}=jpegLayout(spec);
  const code=highRaster(spec,split?group:0)+`
get fun pair(a:array<int>,b:array<int>):cell{return packPair(a,b);}
get fun group(root:cell,hi:int,lo:int):cell {
  val grid=createMapFromLowLevelDict<uint8,cell>(root.beginParse().loadDict());
  val words=frequencies(grid,(hi-1)/${group});
  var tail=hi==${K}?jpegEnd():beginCell().endCell();
  var j=hi;
  repeat(hi-lo) {
      j-=1;
      tail=frequencyScan(words,${split?'j-lo':'j'},j,tail);
  }
  return lo==0?jpegHeader(tail):tail;
}
get fun join(root:cell):cell {
  return joinScans(createMapFromLowLevelDict<uint32,cell>(root.beginParse().loadDict()));
}
fun onInternalMessage() {}
`;
  const {run}=await probe(code);
  for(const mode of ['scrambled','ramp','edges']) {
    const v=Uint8Array.from({length:K*1024},(_,i)=>{
      const lane=Math.floor(i/K);
      return mode==='ramp'?(lane+i%K)&127:mode==='edges'?((lane+i%K)&1?127:0):
        ((i*149)^(lane*73)^(i>>7)^(i>>4)^(lane>>3))&127;
    });
    const ref=Buffer.from(jpeg(v,spec));
    const grid=Dictionary.empty(Dictionary.Keys.Uint(8),Dictionary.Values.Cell());
    let pack=0;
    const args=p=>plane(v,32,K,p,0,K,'columns');
    for(let p=0;p<32;p++){
      const result=await run('pair',[args(2*p),args(2*p+1)]);
      grid.set(p,result.reader.readCell());
      pack+=result.gas;
    }
    const root=beginCell().storeDict(grid).endCell();
    const chunks=Dictionary.empty(Dictionary.Keys.Uint(32),Dictionary.Values.Cell());
    let total=0,peak=0;
    for(let hi=K;hi>0;hi-=group) {
      const r=await run('group',[root,hi,Math.max(hi-group,0)],2000000);
      chunks.set(Math.ceil(hi/group)-1,r.reader.readCell());
      total+=r.gas;peak=Math.max(peak,r.gas);
    }
    const joined=await run('join',[beginCell().storeDict(chunks).endCell()]);
    const tail=joined.reader.readCell();
    const got=imageData(tail,spec);
    const i=got.findIndex((x,j)=>x!==ref[j]);
    assert(got.equals(ref),'first different JPEG byte '+i+' got '+got[i]+' expected '+ref[i]);
    console.log(mode,got.length,'bytes exact. Gas',total,'pack',pack,'peak',peak,'depth',tail.depth());
    assert(tail.depth()<180);
  }
}
if(require.main===module)test(process.argv[2]?JSON.parse(process.argv[2]):undefined,Number(process.argv[3]||8),process.argv.includes('--split'))
  .catch(e=>{console.error(e.stack.slice(0,1500));process.exitCode=1;});
module.exports={test};
