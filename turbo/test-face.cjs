// Exercise all 11 horizontal placements, both banks, mixed and extreme
// independent inputs, and compare both corrected halves to scalar Prism.
const assert=require('node:assert/strict');
const {probe}=require('./vm.cjs');
const {Cell,beginCell}=require('@ton/core');
const {select,forward,repeat,banks,queue,themeId}=require('./weights.cjs');
const {pack:pack16,unpack:un16}=require('./simd.cjs');
const {compileFace,storeFace}=require('./face.cjs');
const {source}=require('./bench.cjs');
const {dense}=require('./weights.cjs');
const pack=a=>a.reduceRight((v,w)=>v<<14n|BigInt(w),0n);
const unpack=x=>repeat(18,i=>Number(x>>BigInt(14*i)&16383n));
const src=`import "lanes"
get fun codeTest(head:cell,next:cell):array<int>{
    return face18(next.beginParse(),head.beginParse());
}
get fun inTest(a:array<int>,b:array<int>,c:array<int>,shift:int,p:array<int>):(array<int>,array<int>){
    return patch18(p,shift,c,b,a);
}
get fun outTest(a:array<int>,b:array<int>,c:array<int>,x:array<int>,shift:int):(array<int>,array<int>,array<int>){
    return result18(~(((1<<96)-1)<<shift),shift,x,c,b,a);
}
get fun finalTest(a:array<int>,b:array<int>,c:array<int>,pose:cell,col:int,part:int,first:cell,last:cell):(array<int>,array<int>,array<int>){
    return enhance18(a,b,c,col,pose,part,first,last);
}
fun onInternalMessage() {}`;
function codes(m){
 let next;
 for(let p=3;p>=0;p--){
  const b=beginCell().storeUint(0,27);
  storeFace(b,m.codes,p);
  b.storeRef(Cell.EMPTY);
  if(next)b.storeRef(next);
  next=b.endCell();
 }
 return next;
}
function read(t){const q=t.readTuple(),a=[];while(q.remaining)a.push(q.readBigNumber());return a;}
async function main(){
 const {run}=await probe(src,{'lanes.tolk':require('./lanes.cjs')});
 let state=556;
 const rand=k=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return state>>>24&k};
 const random=(n,k)=>repeat(n,()=>rand(k));
 const expected=repeat(16,()=>random(18,63));
 const cells=repeat(2,i=>{
  const b=beginCell();
  for(const row of expected.slice(8*i,8*i+8))for(const v of row)b.storeUint(v,6);
  return b.endCell();
 });
 const ct=await run('codeTest',cells);
 assert.deepEqual(read(ct.reader).map(unpack),expected.map(a=>a.slice().reverse()));
 console.log('codes',ct.gas);
 for(let c=0;c<=10;c++){
  const bands=repeat(3,()=>repeat(64,()=>random(16,255)));
  const xs=bands.map(a=>a.map(pack16)),shift=16*c;
  const correct=repeat(64,i=>bands.map(a=>a[i].slice(c,c+6)).reverse().flat());
  const test=await run('inTest',[...xs,shift,repeat(16,()=>0n)]);
  const h=read(test.reader),orig=read(test.reader);
  assert.deepEqual(orig.map(unpack),correct);
  assert.deepEqual(h.slice(0,64).map(unpack),correct.map(a=>a.map(x=>x>>2)));
  const pred=repeat(64,()=>random(18,255));
  const y=await run('outTest',[...xs,pred.map(pack),shift]);
  const actual=repeat(3,()=>read(y.reader).map(v=>un16(v)));
  for(let j=0;j<3;j++)for(let i=0;i<64;i++)bands[j][i].splice(c,6,...pred[i].slice(12-6*j,18-6*j));
  for(let j=0;j<3;j++)for(let i=0;i<64;i++)assert.deepEqual(actual[j][i],bands[j][i],'incorrect band '+j+' '+i+' shift '+c+' got '+actual[j][i]+' expected '+bands[j][i]);
  if(!c)console.log('in',test.gas,'out',y.gas);
 }
 const vm=await probe(source);
 for(let k=0;k<2;k++){
  const first=compileFace(banks[k].face).code,last=compileFace(banks[k].detail).code;
  for(const [layer,code] of [[banks[k].face,first],[banks[k].detail,last]]){
   const skip=layer.name==='detail';
   for(let test=0;test<10;test++){
    const lanes=repeat(18,p=>Uint8Array.from(repeat(layer.d+(skip?64:0),i=>{
     const max=i>=layer.d?255:63;
     if(test<2)return (p+test)&1?0:max;
     return rand(max);
    })));
    const xs=repeat(lanes[0].length,i=>pack(lanes.map(x=>x[i])));
    const ex=lanes.map(x=>dense(layer,x,undefined,skip?x.subarray(layer.d):null));
    const {gas,reader}=await vm.run('compute',[xs,code]);
    const t=reader.readTuple();
    assert.equal(t.remaining,layer.n);
    for(let i=0;i<layer.n;i++)assert.deepEqual(unpack(t.readBigNumber()),ex.map(x=>x[i]));
    if(!test)console.log(k,layer.name,gas);
   }
  }
  for(let o=0;o<60;o+=5){
   const seed=queue[o].find(s=>(s>>>15&1)===k);
   const m=select(themeId(o),seed),{raw,pixels}=forward(m);
   const pose=codes(m);
   for(let part=0;part<2;part++){
    const bands=z=>repeat(3,i=>repeat(64,q=>pack16(repeat(16,l=>z[1024*((m.origin>>4)+3*part+i)+128*(q>>3)+8*(15-l)+(q&7)]))));
    const test=await run('finalTest',[...bands(raw),pose,m.origin&15,part,first,last]);
    const got=repeat(3,()=>read(test.reader));
    assert.deepEqual(got,bands(pixels));
    if(!o)console.log(k,part,'patch18',test.gas);
   }
  }
 }
}
if(require.main===module)main().catch(e=>{console.error(e.stack.slice(0,1200));process.exitCode=1});
module.exports={main};
