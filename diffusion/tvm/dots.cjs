'use strict';
// A bank shares k and the clamp. Only compute signed dot products
// here. Each temporary combines disjoint inputs with equal absolute
// weight, so its extrema are bounded by the certified row sums.
const {Code}=require('../../turbo/asm.cjs');
const {dot,termsFor}=require('../../turbo/simd.cjs');
const {factor}=require('../../turbo/factor.cjs');
const {compile,order}=require('../../fusion/kernel.cjs');
function dots(l,chunk=16) {
  const d=l.input,n=l.rows,extra=Math.ceil(n/chunk)-1;
  const rows=order(l).map(j=>({w:l.w.subarray(j*d,j*d+d)}));
  const f=factor({d,rows},{maxPairs:Math.max(0,254-d-chunk-extra),threshold:2});
  const a=new Code();
  a.int(d).op('untuple');
  for(const [i,v] of f.defs.entries()) {
    const j=d+i-1;
    a.push2(j-v.a,j-v.b).op(v.sign>0?'add':'sub');
  }
  const base=d+f.defs.length;
  for(let i=0;i<n;i++) {
    dot(a,termsFor(f.rows[i]),base-1+Math.floor(i/chunk)+i%chunk);
    if(extra&&(i%chunk===chunk-1||i===n-1))a.int(i%chunk+1).op('tuple');
  }
  if(extra)for(let i=0;i<=extra;i++) {
    a.int(extra-i+chunk*i).put([0x61]);
    a.int(Math.min(n-chunk*i,chunk)).op('untuple');
  }
  a.int(n).op('tuple').keep(base);
  return {code:a.finish(),estimate:a.gas+d+n+(extra?3*n:0),cells:a.parts.length};
}
// The signed dot tuple is already in pixel-shuffle order. Compile a
// single identity plus bias and clamp over the union of expert ranges.
function finish(l,ranges) {
  const n=l.rows,ix=order(l),w=new Int8Array(n*n);
  for(let j=0;j<n;j++)w[j*n+j]=1;
  const intervals=ix.map(j=>[Math.min(...ranges.map(row=>row[j][0])),Math.max(...ranges.map(row=>row[j][1]))]);
  const layer={...l,input:n,w,k:Uint8Array.from(ix,j=>l.k[j]),shuffle:false};
  return compile(layer,{chunk:16,stackBias:true,pairs:0,intervals});
}
module.exports={dots,finish};
