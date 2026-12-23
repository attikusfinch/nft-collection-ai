// Compile one convolution into straight-line TVM integer operations. An
// input is one channel at 16 spatial sites. No image is embedded in the code.
const assert=require('node:assert/strict');
const {Code}=require('./asm.cjs');
const {factor}=require('./factor.cjs');
const {repeat}=require('./weights.cjs');
const R16=(1n<<256n)/65535n, R32=(1n<<256n)/4294967295n;
function pack(xs) {let x=0n;for(let i=xs.length-1;i>=0;i--) x=x<<16n|BigInt(xs[i]);return x;}
function unpack(x,n=16) {return repeat(n,i=>Number(x>>BigInt(16*i)&65535n));}

// Every affine result stays within (-2^31,2^31). With a positive bias of
// 2^31 the right shift is exact even for negative pre-activations. Expand
// even and odd sites into two sets of 32-bit lanes before scaling.
function constants(bits) {
  return {
    sign:32768n*R16, every:R32, half:65535n*R32, even:16383n*R32, odd:16383n*R32<<16n,
    positive:8192n*R16, overflow:16384n*R16, limit:BigInt(8192-(1<<bits))*R16, max:BigInt((1<<bits)-1)
  };
}
function normalizer(bits,skip) {
  const a=new Code(), c=Object.keys(constants(bits));
  // ... constants norm out [original] dot scale bias. 'base' is the number
  // of live values above the constants, including norm and out.
  const base=2+Number(skip);
  const pos=(key,temps)=>c.length-1-c.indexOf(key)+base+temps;
  const load=(key,temps)=>a.push(pos(key,temps));
  load('every',3).op('mul');                          // dot scale B
  a.xc2pu(2,1,pos('sign',3)).op('add','dup').shr(16); // scale B z zHi
  // Compute (lane*scale+bias)>>n in one TVM instruction and discard
  // its remainder. Scale and bias are still needed for the even lanes.
  load('half',4).op('and').push2(3,2).put([0xa9,0xb0,1]).op('drop');
  load('odd',4).op('and');
  a.xcpu(1,pos('half',4)).op('and','swap2').put([0xa9,0xb0,17]).op('drop');
  load('even',2).op('and','or');                     // v (16 lanes)
  if(skip)a.op('add');                              // + unmodified pixel
  // Non-negative test uses bit 13. The overflow test detects >= 2^bits
  // by adding 8192-2^bits and examining bit 14. No cross-lane carries.
  const height=2-Number(skip);
  const flags=n=>load('max',height).put([0xa9,0xb4,n-1]);
  a.push2(0,pos('positive',height-1)).op('and');
  flags(13).op('over','and');
  a.xcpu(1,pos('limit',height)).op('add');
  load('overflow',height).op('and');
  flags(14).op('or');
  return a;
}
function termsFor(row) {
  const groups=new Map();
  for(const [i,w] of row.w.entries()) {
    if(!w)continue;
    const k=Math.abs(w);
    if(!groups.has(k))groups.set(k,[]);
    groups.get(k).push([i,Math.sign(w)]);
  }
  return groups;
}
function dot(a,groups,depth) {
  let have=0;
  for(const [k,terms] of groups) {
    // Compute a sum of inputs sharing the same absolute coefficient.
    const sign=terms[0][1];
    const offset=depth+have;
    const index=i=>offset-terms[i][0];
    if(terms.length===1)a.push(index(0));
    else {
      a.push2(index(0),index(1)).op(terms[1][1]===sign?'add':'sub');
      for(let j=2;j<terms.length;j++)a.push(index(j)+1).op(terms[j][1]===sign?'add':'sub');
    }
    a.mul(have ? k : sign*k);
    if(have)a.op(sign>0?'add':'sub');
    have=1;
  }
  if(!have)a.int(0);
}
// Partition whole coefficient classes, keeping the positive and negative
// extrema of *each* subtotal inside TVM's 257-bit signed integer. Only
// the final addition relies on the certified range of the training weights.
function partitions(groups) {
  const bins=[[],[]],cost=[[0,0],[0,0]];
  const terms=[...groups].sort(([x,a],[y,b])=>y*b.length-x*a.length);
  for(const term of terms){
    const [w,xs]=term;
    let pos=0,neg=0;
    for(const [,sign] of xs)if(sign>0)pos+=w*63;else neg+=w*63;
    const score=([p,n])=>Math.max(p+pos,n+neg);
    const i=Number(score(cost[1])<score(cost[0]));
    bins[i].push(term);
    cost[i][0]+=pos;cost[i][1]+=neg;
  }
  assert(Math.max(...cost.flat())<=65535);
  return bins;
}
function compile(layer,{first=0,count=layer.n,certified=false,history=layer.name==='pixel'?9:0,maxPairs=200,threshold=3}={}) {
  const bits=['pixel','detail'].includes(layer.name)?8:6;
  const skip=layer.name==='detail',n=layer.d+(skip?64:0);
  const split=layer.name==='up4';
  assert((n<=225||split&&n===256) && count>0 && first+count<=layer.n);
  const a=new Code(), norm=normalizer(bits,skip);
  const cs=Object.values(constants(bits));
  if(split){
    // Two arrays of 128 channels avoid the 255-element tuple limit.
    a.int(128).op('untuple').int(128).put([0x61]).int(128).op('untuple');
  } else a.int(n).op('untuple');
  const steps=split?{defs:[], rows:layer.rows}:factor(layer,{history,maxPairs:Math.min(241-n-history,maxPairs),threshold});
  assert(history===0 || (first===0 && count===layer.n));
  const index=(id,k)=>n+k-1-(id>=layer.d?id+n-layer.d:id);
  for(const [k,{a:i,b:j,sign}] of steps.defs.entries()){
    a.push2(index(i,k),index(j,k)).op(sign>0?'add':'sub');
  }
  for(let i=0;i<history;i++)a.int(0);
  for(const x of cs)a.int(x);
  a.put([0x8a],norm.finish()).op('empty');
  const depth=n+steps.defs.length+history+cs.length+1;
  for(let j=first;j<first+count;j++){
    const {min,max,s,b}=layer.rows[j];
    const bias=b-(skip?128*262144:0);
    // The triangle inequality also bounds every intermediate signed sum.
    if(!split)assert(min>=-65535 && max<=65535, 'partial sum exceeds TVM integer');
    if(min< -32768 || max>=32768)assert(certified && (layer.name==='up8'||split),'needs range certificate');
    assert(Math.abs(32768*s)+Math.abs(bias)<2**31);
    if(skip)a.push(depth-(layer.d+j));
    let parts=termsFor(steps.rows[j]);
    if(skip) for(const xs of parts.values())for(const term of xs)if(term[0]>=layer.d)term[0]+=64;
    // Untupling the upper argument first puts channels 128..255 below
    // channels 0..127 in the live stack.
    if(split)for(const xs of parts.values())for(const term of xs)term[0]^=128;
    if(split&&(min< -65535||max>65535)){
      const [lo,hi]=partitions(parts);
      dot(a,lo,depth);
      dot(a,hi,depth+1);
      a.op('add');
    } else dot(a,parts,depth+Number(skip));
    const {base,save}=steps.rows[j];
    const prev=id=>cs.length+2+Number(skip)+id%history;
    if(!split && base.length===1)a.push(prev(base[0][0])+1).op('add');
    if(!split && base.length===3){
      a.push2(prev(base[0][0])+1,prev(base[1][0])+1).op('sub','add');
      a.push(prev(base[2][0])+1).op('add');
    }
    if(save){
      const dest=prev(j)+2;
      a.op('dup').put(dest<16?[0x30+dest]:[0x57,dest]);
    }
    a.int(s).int(bias+2**31-32768*s).push(4+Number(skip)).op('execute','append');
  }
  a.keep(depth);
  const code=a.finish();
  return {code, temporaries:steps.defs.length, bytes:a.bytes+norm.bytes, cells:a.parts.length+norm.parts.length,
    estimate:a.gas+count*norm.gas+count*(count+1)/2+n};
}
module.exports={compile,pack,unpack,constants,termsFor,dot,normalizer,R16,R32};
