// Constant fold the orthogonal class encoder and the 32 always-32 features.
// The other 30 channels remain functions of the full seed, evaluated by TVM.
const assert=require('node:assert/strict');
const {beginCell,Cell}=require('@ton/core');
const {banks,dense,select,repeat,themeId}=require('../weights.cjs');
const hash=b=>require('node:crypto').createHash('sha256').update(b).digest('hex');
function verifyDomain(){
  const domain=require('../domain.json');
  assert.equal(hash(JSON.stringify(domain)),require('../fixtures.json').domain,'Check the arithmetic domain again');
  const {sha256,bounds}=domain;
  for(const [k,b] of banks.entries()){
    assert.equal(hash(b.bytes.subarray(0,2781408)),sha256[k?'b':'a']);
    assert(b.bytes.subarray(0,2272).equals(banks[0].bytes.subarray(0,2272)));
    for(const [i,{noise,mapping}] of b.modes.entries()){
      // The deterministic block cannot depend on noise[2..31]. Verify the
      // two consecutive identity paths over every possible integer value.
      const variable=noise.rows.map(r=>r.w.subarray(2,32).some(Boolean));
      for(const [j,r] of mapping.rows.entries()){
        if(j<64)assert(!r.w.some((v,p)=>v&&variable[p]));
        if(j>=94)assert(r.w.every(x=>!x)&&r.b>>18===32);
        if(j>=64&&j<94){
          const p=r.w.findIndex(Boolean);
          assert(p>=0&&r.w.filter(Boolean).length===1);
          const a=noise.rows[p];
          assert(a.w[j-62]&&a.w.filter(Boolean).length===1);
          const run=(x,w,r)=>Math.min(63,Math.max(0,Math.floor((x*w*r.s+r.b)/262144)));
          for(let x=0;x<=63;x++)assert.equal(run(run(x,a.w[j-62],a),r.w[p],r),x);
        }
      }
      for(let g=0;g<4;g++){
        const e=bounds[8*k+4*i+g];
        assert(e.bank===(k?'b':'a')&&e.mode===i&&e.group===g&&e.seeds===15*4*32768&&e.checked===240);
        for(const n of ['pose','project','up4','up8'])
          assert(e[n][0]>=-32768&&e[n][1]<32768);
      }
    }
  }
}
function condition(theme,seed) {
  const m=select(theme,seed),x=new Uint8Array(64);
  x[0]=(seed>>>16&1)*63;
  x[1]=(seed>>>17&1)*63;
  x.set(m.bytes.subarray(256+32*theme,288+32*theme),32);
  return dense(m.mapping,dense(m.noise,x)).slice(0,64);
}
function packed6(b,values){for(const v of values)b.storeUint(v,6); return b;}
// The class encoder produces a binary Hadamard pattern (0 or 63). Pull
// the factor 63 outside the precomputed part of each scalar product.
// Twelve consecutive cells cover 128 pose and 1024 projection outputs.
function prior(o,slot) {
  const m=select(themeId(o),slot<<15);
  const x=condition(m.theme,m.seed);
  assert(x.every(v=>v===0||v===63));
  const sum=(layer,i)=>{
    const {w}=layer.rows[order(layer,i)];
    let v=0;
    for(let j=0;j<64;j++)if(x[j])v+=w[j];
    assert(v>=-512&&v<512);
    return v;
  };
  const vs=repeat(128,j=>sum(m.pose,j));
  for(let k=7;k>=0;k--)for(let i=0;i<128;i++)vs.push(sum(m.project,k*128+i));
  let next=Cell.EMPTY;
  for(let pos=vs.length-96;pos>=0;pos-=96){
    const b=beginCell();
    for(let i=0;i<96;i++)b.storeInt(vs[pos+i],10);
    next=b.storeRef(next).endCell();
  }
  return next;
}
function noiseTable(){
  const b=beginCell();
  for(let i=0;i<2;i++)b.storeRef(packed6(beginCell(),banks[0].bytes.subarray(i*128,i*128+128)).endCell());
  return b.endCell();
}
function order(layer,j) {
  // Features arrive in column-major order, 16 spatial positions per channel.
  if(layer.name==='pose')return j;
  return ((j&3)*4+((j>>2)&3))*64+(j>>4);
}
function fold(r){
  const w=new Int8Array(r.w.length-96);
  w.set(r.w.subarray(64,96));
  w.set(r.w.subarray(128),32);
  const bias=r.b+(32*r.w.slice(96,128).reduce((a,b)=>a+b,0)-32768)*r.s;
  assert(r.s>=0&&r.s<4096&&Math.abs(bias)<1<<27);
  return {w,s:r.s,b:bias};
}
function page(layer,start,count) {
  assert(count%16===0&&start+count<=layer.n);
  let head=Cell.EMPTY;
  for(let i=start+count-16;i>=start;i-=16){
    const rows=repeat(16,j=>fold(layer.rows[order(layer,i+j)]));
    const coeff=beginCell();
    let weights=Cell.EMPTY;
    for(const row of rows)coeff.storeUint(row.s,12).storeInt(row.b,28);
    const words=[];
    for(let j=0;j<16;j+=2){
      const a=rows[j].w,b=rows[j+1].w;
      for(let k=0;k<a.length;k+=16){
        let v=0n;
        for(let z=k+15;z>=k;z--)v=v<<16n|BigInt(a[z]+32+64*(b[z]+32));
        words.push(v);
      }
    }
    for(let k=words.length-4;k>=0;k-=4){
      const p=beginCell();
      for(let j=k;j<k+4;j++)p.storeUint(words[j],252);
      weights=p.storeRef(weights).endCell();
    }
    head=coeff.storeRef(weights).storeRef(head).endCell();
  }
  return head;
}
module.exports={verifyDomain,order,fold,page,condition,prior,noiseTable};
