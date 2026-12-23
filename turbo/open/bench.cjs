const {probe}=require('../vm.cjs');
const {page,prior,noiseTable,verifyDomain}=require('./dense.cjs');
const {forward,select,repeat}=require('../weights.cjs');
const {pack}=require('../simd.cjs');
const {compile}=require('../simd.cjs');
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const source=`import "lanes"
import "layers"
get fun first(cls:cell,normal:cell,seed:int,pose:cell):(array<int>,cell) {
 var s=cls.beginParse();
 val v=context(mutate s,normal,seed,pose);
 return (v,beginCell().storeSlice(s).endCell());
}
get fun proj(xs:array<int>,p:cell,blocks:int,cls:cell):(array<int>,cell){
 var s=cls.beginParse();
 val v=mat10(xs,p,blocks,mutate s);
 return (v,beginCell().storeSlice(s).endCell());
}
get fun expand(xs:array<int>,code:cell):array<int>{
 return wide(xs,code);
}
fun onInternalMessage() {}
`;
function values(reader) {const t=reader.readTuple();return repeat(t.remaining,()=>t.readBigNumber());}
async function main() {
  verifyDomain();
  const {run,fift}=await probe(source,{'lanes.tolk':require('../lanes.cjs'),'layers.tolk':require('./layers.cjs')});
  fs.mkdirSync(path.join(__dirname,'../tmp'),{recursive:true});
  fs.writeFileSync(path.join(__dirname,'../tmp/dense.fif'),fift);
  const m=select(20,5490),{g4,g8}=forward(m);
  const r=await run('first',[prior(m.o,m.seed>>>15),noiseTable(),m.seed,page(m.pose,0,128)]);
  const xs=values(r.reader);
  let cls=r.reader.readCell();
  console.log('seed+pose',r.gas,xs.length);
  let g=[];
  for(let i=7;i>=0;i--){
    const t=await run('proj',[xs,page(m.project,128*i,128),8,cls],2000000);
    console.log('projection',i,t.gas);
    g.unshift(...values(t.reader));
    cls=t.reader.readCell();
  }
  for(let i=0;i<64;i++){
    const v=pack(repeat(16,j=>g4[64*(4*(j%4)+(j>>2))+i]).reverse());
    assert.equal(g[i],v,'project '+i+' '+g[i]+' vs '+v);
  }
  for(let first=0;first<128;first+=64){
    const prog=compile(m.up4,{certified:true,first,count:64});
    const t=await run('expand',[g,prog.code],2000000);
    console.log('wide',first,t.gas,'core',prog.estimate);
    const out=values(t.reader);
    for(let i=0;i<64;i++){
      const s=(first+i)>>5;
      const v=pack(repeat(16,j=>g8[((2*(j%4)+(s>>1))*8+2*(j>>2)+(s&1))*32+i%32]).reverse());
      assert.equal(out[i],v,'wide '+i+' '+out[i]+' vs '+v);
    }
  }
}
if(require.main===module)main().catch(e=>{console.error(e.stack.slice(0,1400));process.exitCode=1});
