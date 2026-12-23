// Exercise the exact TVM opcodes used for positive, bounded and general
// clamps. Always include threshold neighbors. --full walks every signed
// 16-bit value for representative hidden, RGB and JPEG scales.
const assert = require('node:assert/strict');
const {Code}=require('../turbo/asm.cjs');
const {probe}=require('../turbo/vm.cjs');
const {pack,unpack}=require('../turbo/simd.cjs');
const {constants,normalize,clampFlags,seq}=require('./kernel.cjs');
const batch=120;
function program(level,k,mode) {
  const a=new Code(),cs=constants(level,[k],[mode]);
  cs.delete('R');
  const ix=[...cs.keys()].reverse();
  a.int(batch).op('untuple');
  for(const v of cs.values())a.int(v);
  for(let j=0;j<batch;j++) {
    a.push(batch+cs.size-1);
    const pos=(key,n)=>{
      assert(cs.has(key),key);
      return j+ix.indexOf(key)+n;
    };
    normalize(a,level,k,pos,mode);
  }
  a.int(batch).op('tuple').keep(batch+cs.size);
  return a.finish();
}
async function test(full=false) {
  const {run}=await probe(`
fun executeClamp(xs:array<int>,code:cell):array<int> asm "CTOS" "BLESS" "EXECUTE"
get fun through(xs:array<int>,code:cell):array<int>{return executeClamp(xs,code);}
fun onInternalMessage() {}
`);
  const cases=new Set();
  let total=0,peak=0;
  for(const level of [63,127,255])for(let k=0;k+Math.log2(level+1)<=15;k++) {
    const T=(level+1)<<k;
    const ranges=[[-32768,32767],[-32768,T-1],[0,T-1]];
    if(T<32768)ranges.push([T-32768,32767],[-32768,2*T-1]);
    for (const [lo,hi] of ranges) {
      const mode=clampFlags(level,k,lo,hi);
      const code=program(level,k,mode);
      cases.add(mode);
      const values=[lo,hi,lo+1,hi-1,-1,0,1,T-1,T,T+1,2*T-1,2*T,1<<k,(1<<k)-1]
        .filter(v=>v>=lo && v<=hi);
      if(full && k===(level===255?5:6))for(let v=lo;v<=hi;v++)values.push(v);
      const size=Math.ceil(values.length/(16*batch))*16*batch;
      while(values.length<size)values.push(lo+(values.length*17239+27241)%(hi-lo+1));
      for(let i=0;i<size;i+=16*batch) {
        const xs=seq(batch,j=>pack(seq(16,q=>values[i+16*j+q]+32768)));
        const {reader,gas}=await run('through',[xs,code]);
        const result=reader.readTuple();
        peak=Math.max(peak,gas);
        for(let j=0;j<batch;j++) {
          const word=unpack(result.readBigNumber());
          for(let q=0;q<16;q++) {
            const value=values[i+16*j+q];
            assert.equal(word[q],Math.min(level,Math.max(0,value>>k)),'mode '+mode+' level '+level+' k '+k+' x '+value);
          }
        }
        assert.equal(result.remaining,0);
        total+=batch*16;
      }
    }
  }
  assert.deepEqual([...cases].sort(),[0,2,3,4,8]);
  console.log('Verified',total,'TVM lanes in',cases.size,'clamp paths, peak batch',peak);
}
if(require.main===module)test(process.argv.includes('--full')).catch(e=>{console.error(e.stack.slice(0,1200));process.exitCode=1;});
module.exports={test};
