// Exact 48x48 residual head. Two groups of 18 tiles cover all 36 positions.
// Keep six-bit activations in 14-bit lanes. A whole dot can be too large,
// so the compiler proves a range for each partial and merges in 28 bits.
const assert=require('node:assert/strict');
const {Code}=require('./asm.cjs');
const {factor}=require('./factor.cjs');
const {termsFor,dot}=require('./simd.cjs');
const {repeat}=require('./weights.cjs');
const R14=(1n<<252n)/16383n, R28=(1n<<252n)/268435455n;

// Encode eight channels per cell. Two consecutive cells contain the 16
// coefficients of the same 3x6 block. The total bit count stays at 4x864.
function storeFace(b,codes,page){
  assert(codes.length===576&&page>=0&&page<4);
  const start=8*(page&1);
  for(let c=start;c<start+8;c++)for(let j=0;j<18;j++)
    b.storeUint(codes[16*(18*(page>>1)+j)+c],6);
}
function constants(bits){
  return {
    rep:126n*R14,half:R28*16383n,every:R28,odd:(1023n*R28)<<14n,even:1023n*R28,
    positive:512n*R14,limit:BigInt(512-(1<<bits))*R14,overflow:1024n*R14,
    max:BigInt((1<<bits)-1)
  };
}
function normalizer(bits,skip){
  const a=new Code(),keys=Object.keys(constants(bits));
  const base=2+Number(skip);
  const pos=(key,temps)=>keys.length-1-keys.indexOf(key)+base+temps;
  const load=(key,temps)=>a.push(pos(key,temps));
  // ... constants norm out [residual] even odd scale bias
  // Each intermediate is unsigned and below 2^28. Quantize at 18 bits,
  // moving the odd outputs left by 14 in the same MULADDRSHIFT#MOD.
  load('every',4).op('mul','rot').push2(2,1).put([0xa9,0xb0,3]).op('drop');
  load('odd',4).op('and').put([3]).op('rotRev').put([0xa9,0xb0,17]).op('drop');
  load('even',2).op('and','or');
  if(skip)a.op('add');
  // Offset 512. Bit 9 admits the non-negative range below saturation.
  // A value above it always sets the second mask and yields MAX.
  const height=2-Number(skip);
  const flags=n=>load('max',height).put([0xa9,0xb4,n-1]);
  a.push2(0,pos('positive',height-1)).op('and');
  flags(9).op('over','and');
  a.xcpu(1,pos('limit',height)).op('add');
  load('overflow',height).op('and');
  flags(10).op('or');
  return a;
}

// Factorization never cancels a term. The lower and upper endpoint sums
// must reproduce the original row bounds for arbitrary six-bit inputs.
function partition(groups,ranges){
  const bins=[];
  const values=[...groups].map(([k,terms])=>{
    let lo=0,hi=0;
    for(const [i,sign] of terms){
      const [u,v]=ranges[i];
      lo+=sign>0?k*u:-k*v;
      hi+=sign>0?k*v:-k*u;
    }
    return {k,terms,lo,hi,cost:hi-lo};
  }).sort((a,b)=>b.cost-a.cost);
  for(const t of values){
    assert(t.cost<=16383);
    let bin=bins.find(p=>p.cost+t.cost<=16383);
    if(!bin){bin={terms:[],cost:0,lo:0,hi:0};bins.push(bin);}
    bin.cost+=t.cost;
    bin.terms.push([t.k,t.terms]);
    bin.lo+=t.lo;
    bin.hi+=t.hi;
  }
  assert(bins.length>0);
  return bins;
}

function compileFace(layer){
  const skip=layer.name==='detail',bits=skip?8:6;
  assert(layer.n===64&&(skip?layer.d===64:layer.name==='face'&&layer.d===80));
  const n=layer.d+(skip?64:0);
  const steps=factor(layer,{history:0,maxPairs:238-n,threshold:3});
  const a=new Code(),norm=normalizer(bits,skip);
  const cs=Object.values(constants(bits));
  a.int(n).op('untuple');
  const index=(id,k)=>n+k-1-(id>=layer.d?id+n-layer.d:id);
  const ranges=repeat(layer.d,()=>[0,63]);
  for(const [k,{a:i,b:j,sign}] of steps.defs.entries()){
    a.push2(index(i,k),index(j,k)).op(sign>0?'add':'sub');
    const [l,h]=ranges[i],[u,v]=ranges[j];
    ranges.push(sign===1?[l+u,h+v]:[l-v,h-u]);
  }
  for(const x of cs)a.int(x);
  a.put([0x8a],norm.finish()).op('empty');
  const depth=n+steps.defs.length+cs.length+1;
  for(let j=0;j<64;j++){
    const {min,max,s,b}=layer.rows[j],q=Number(skip);
    const bins=partition(termsFor(steps.rows[j]),ranges);
    assert.equal(min,bins.reduce((v,p)=>v+p.lo,0));
    assert.equal(max,bins.reduce((v,p)=>v+p.hi,0));
    // Round the offset to 2*63 whenever possible. The quotient then fits
    // in MULCONST. An exact 63 multiple handles tightly packed bins.
    let shift=0;
    for(const v of bins){
      v.base=126*Math.ceil(-v.lo/126);
      if(v.base>127*126||v.hi+v.base>16383)v.base=-v.lo;
      assert(v.base%63===0&&v.lo+v.base>=0&&v.hi+v.base<16384);
      shift+=v.base;
    }
    const bias=b+(512-q*128)*262144-shift*s;
    const high=bias+(max+shift)*s;
    assert(s>=0&&bias>=0&&high<2**28);
    assert((high>>>18)+255*q+512-(1<<bits)<2048);
    assert(max+shift<65536); // 4 bits above the 18 packed lanes
    if(skip)a.push(depth-(layer.d+j));
    for(const [i,{base,terms}] of bins.entries()){
      if(skip)for(const [,xs] of terms)for(const pair of xs)if(pair[0]>=layer.d)pair[0]+=64;
      const offset=q+(i?2:0);
      dot(a,terms,depth+offset);
      if(base){
        if(base%126===0)a.push(cs.length+2+offset).mul(base/126).op('add');
        else a.push(cs.length+2+offset).mul(base/63).shr(1).op('add');
      }
      // Sum every word and separately sum its even fields. Subtracting
      // the latter recovers the odd fields, including cross-lane carries.
      a.push2(0,cs.length+1+offset).op('and');
      if(i)a.op('rot','add','rotRev','add','swap');
    }
    a.op('tuck','sub').shr(14);
    a.int(s).int(bias).push(5+q).op('execute','append');
  }
  a.keep(depth);
  return {code:a.finish(),bytes:a.bytes+norm.bytes,estimate:a.gas+64*norm.gas+2080+n};
}
module.exports={compileFace,storeFace};
