const {probe}=require('../vm.cjs');
const {beginCell,Cell}=require('@ton/core');
const {oracle,checksum,iend}=require('../edition.cjs');
const assert=require('node:assert/strict');
const src=`import "checksum"
get fun compute(head:cell,count:int):cell{
    val (_,crc,a,b)=digest(head,count,CRC_START,1,0);
    return endChunk(crc,a,b);
}
fun onInternalMessage() {}
`;
function lines(raw) {
  let tail=Cell.EMPTY;
  for(let i=raw.length/129-1;i>=0;i--){
    tail=beginCell().storeBuffer(raw.subarray(i*129+65,i*129+129)).storeRef(tail).endCell();
    tail=beginCell().storeBuffer(raw.subarray(i*129,i*129+65)).storeRef(tail).endCell();
  }
  return tail;
}
async function main(){
  const {run}=await probe(src,{'checksum.tolk':require('./checksum.cjs')});
  for(const k of [1,32,128]){
    const bytes=oracle(20,5490).subarray(-16532,-20).subarray(0,k*129);
    for(const raw of [bytes,Buffer.alloc(k*129),Buffer.alloc(k*129,255)]){
      for(let i=0;i<k;i++)raw[i*129]=0;
      const r=await run('compute',[lines(raw),k],6000000);
      const got=r.reader.readCell().beginParse().loadBuffer(20);
      console.log(k,r.gas,got.toString('hex'));
      assert.deepEqual(got,Buffer.concat([checksum(raw),iend]));
    }
  }
}
if(require.main===module)main().catch(e=>{console.error(e.stack.slice(0,1200));process.exitCode=1});
