// Certify the quantized decoder over every 19-bit seed. This is a range
// proof for the stored model, not a claim to have minted 31 million tokens.
const assert=require('node:assert/strict');
const {decode}=require('./infer.cjs');
const {table,model}=require('./model.cjs');
const {themeId}=require('../weights.cjs');
const {save,options}=require('../options.cjs');

function bounds(){
  const lo=Math.min(...table)-32,hi=Math.max(...table)-32;
  assert(lo>=-32&&hi<=31);
  // Before the final projection is assembled, each of the seven terms
  // uses either its actual weight or minus the offset used to store it.
  // Even with mixed signs the whole register fits the TVM signed range.
  const partial=7*128*Math.max(-lo,hi);
  assert(18440+partial<65535);
  const weights=new Int8Array(model.buffer,model.byteOffset,114688);
  let worst=0,lower=Infinity,upper=-Infinity;
  for(let b=0;b<16;b++)for(let i=0;i<1024;i++){
    let sum=0,min=18440,max=18440;
    for(let j=0;j<7;j++){
      const w=weights[7168*b+1024*j+i];
      assert(j===6?w>=-8&&w<8:w>=-64&&w<64);
      min+=Math.min(lo*w,hi*w);
      max+=Math.max(lo*w,hi*w);
      sum+=Math.abs(w);
    }
    worst=Math.max(worst,sum);
    lower=Math.min(lower,min);
    upper=Math.max(upper,max);
  }
  assert(worst<=380&&lower>=0&&upper<32768);
  // Test the two mask identities on all possible scalar operands.
  for(let v=0;v<32768;v++){
    const pos=(v&16384)?255:0,overflow=((v+12288)&32768)?255:0;
    assert.equal(((v>>4)&pos)|overflow,Math.max(0,Math.min(255,(v-16384)>>4)));
  }
  for(let v=0;v<256;v++){
    const a=v>>1&64,b=v&64,h=a*127>>6;
    assert.equal(h^((v^h)&((a^b)*63>>6)),Math.max(0,Math.min(127,v-64)));
  }
  // At each site every one of the 16 output intensities is a monotone
  // function of a single saturated scalar in [0,255] with nonnegative
  // gain. The endpoints therefore cover all actual and unseen seeds.
  let minimum=255,maximum=0,checked=0;
  for(let i=0;i<960;i++){
    const theme=themeId(i>>4),seed=(i&15)<<15;
    const a=decode(model,table,theme,seed,0),b=decode(model,table,theme,seed,255);
    for(let j=0;j<a.length;j++){
      if(a[j]>b[j])throw Error('non-monotone gain');
      if(a[j]<minimum)minimum=a[j];
      if(b[j]>maximum)maximum=b[j];
      checked++;
    }
  }
  assert.equal(checked,960*128*128);
  const result={seeds:60*524288,sites:960*1024,pixels:checked,noise:[lo,hi],
    maxWeightL1:worst,preactivation:[lower,upper],palette:[minimum,maximum]};
  save(options([]),'bounds',result);
  return result;
}
if(require.main===module)console.log(bounds());
module.exports={bounds};
