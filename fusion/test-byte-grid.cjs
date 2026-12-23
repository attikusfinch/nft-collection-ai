const assert=require('node:assert/strict');
const {probe}=require('../turbo/vm.cjs');
const {pack}=require('../turbo/simd.cjs');
const {seq}=require('./kernel.cjs');
const {storeBias,biasLoader,fitFour}=require('./grid.cjs');
const {unpackGrid,byteGrid,anchorCode,deltaCode,readDeltas}=require('./byte-grid.cjs');

async function test() {
  for(const [n,g,shift,width] of [[8,2,[1,2,3,63,127,128,200,256],4],[96,3,seq(96,i=>i+3),4],[8,1,5,3],[8,1,6,4],[8,2,1,4],[96,3,6,4],[112,5,5,4],[176,4,6,3],[224,3,8,4]]) {
    const keys=seq(g,i=>'p'+i);
    const inputs=keys.map(k=>k+':cell').join(',');
    const code=biasLoader(n/2,true,true,g,'readSmall',width)+unpackGrid(n,shift,'unfold')+
      readDeltas(n/2,g,'readCode')+
      'fun runBase(x:array<int>,code:cell):array<int> asm "CTOS" "BLESS" "EXECUTE"\n'+
      'get fun direct(base:cell,'+inputs+'):array<int>{return runBase(readSmall('+keys.join(',')+'),base);}\n'+
      'get fun program(base:cell,'+inputs+'):array<int>{return runBase(readCode('+keys.join(',')+'),base);}\n'+
      'get fun tryAll(base:cell,'+inputs+'):array<int>{return unfold(readSmall('+keys.join(',')+'),base);}\nfun onInternalMessage(){}';
    const {run}=await probe(code);
    for(let r=0;r<3;r++){
      const max=g===1&&width===4?127:Math.floor(255/g);
      const rows=keys.map((key,k)=>({key,columns:[seq(n,j=>
        pack(seq(16,i=>r===0?0:r===1?max:((i+j*7+k*17)%max)))*BigInt(Array.isArray(shift)?shift[j]:1<<shift))]}));
      const full=seq(n,j=>pack(seq(16,i=>r===0?65535:(i*7+j*11)&255)));
      const compressed=byteGrid(rows,n,shift);
      if(width===4)assert(fitFour(compressed));
      const cells=compressed.map(x=>storeBias(x.columns[0],width));
      const {reader,gas}=await run('tryAll',[storeBias(full,3),...cells]);
      const result=reader.readTuple();
      for(let j=0;j<n;j++)assert.equal(result.readBigNumber(),rows.reduce((a,b)=>a+b.columns[0][j],full[j]));
      assert.equal(result.remaining,0);
      const fast=await run('direct',[anchorCode(full,shift),...cells]);
      const predicted=fast.reader.readTuple();
      for(let j=0;j<n;j++)assert.equal(predicted.readBigNumber(),rows.reduce((a,b)=>a+b.columns[0][j],full[j]));
      assert.equal(predicted.remaining,0);
      const delta=compressed.map((c,i)=>deltaCode(c.columns[0],i>0));
      const program=await run('program',[anchorCode(full,shift),...delta]);
      const packed=program.reader.readTuple();
      for(let j=0;j<n;j++)assert.equal(packed.readBigNumber(),rows.reduce((a,b)=>a+b.columns[0][j],full[j]));
      assert.equal(packed.remaining,0);
      if(r===2)console.log(n,'rows',g,'byte columns, gas',gas,'direct',fast.gas,'with deltas',program.gas);
    }
  }
  const row=v=>({key:'x',columns:[[v,v]]});
  assert(!fitFour([{columns:[[0n,0n,0n,1n<<255n]]}]));
  assert.throws(()=>byteGrid([row(3n)],2,[1,2]),/non-byte/);
  assert.throws(()=>byteGrid([row(1n)],2,2),/non-byte/);
  assert.throws(()=>byteGrid([row(256n),row(256n)],2,1),/carry/);
}
if(require.main===module)test().catch(e=>{console.error(e.stack.slice(0,1200));process.exitCode=1;});
module.exports={test};
