// Pure integer reference for both Node and the offline comparison page.
// The latent is projected onto 16x16 sites. A site controls an 8x8 tile.
// In the VP8L predictor domain this becomes a single nonzero coefficient
// per tile, even though it can change all 64 displayed pixels.
function parse(raw){
  if(raw.length!==16003337||String.fromCharCode(...raw.subarray(0,4))!=='SCD1')
    throw Error('Invalid Delta model');
  const scale=raw[4],bias=raw[5],lengths=raw.subarray(6,265);
  const weights=new Int8Array(raw.buffer,raw.byteOffset+265,28672);
  const gains=raw.subarray(28937,274697);
  const residuals=raw.subarray(274697);
  return {scale,bias,lengths,weights,gains,residuals};
}
const display=(scale,x)=>Math.max(0,Math.min(255,128+(((x-128)*scale+2)>>2)));
function decode(input,table,theme,seed){
  if(!Number.isInteger(seed)||seed<0||seed>=524288||!Number.isInteger(theme)||
    theme<0||theme>=63||theme>=15&&theme<=17)throw Error('Invalid input');
  const o=theme<15?theme:theme-3;
  const pos=o*16+(seed>>>15);
  const bank=8*(pos&1)+4*(seed>>>18)+Math.floor(o/15);
  const z=new Int32Array(7);
  let n=seed&65535;
  for(let i=0;i<9;i++){
    n=(Math.imul(n,1664525)+1013904223)>>>0;
    if(i>=2)z[i-2]=table[n>>>24]-32;
  }
  const k=new Int16Array(256);
  for(let t=0;t<256;t++){
    let dot=0;
    for(let j=0;j<7;j++)dot+=z[j]*input.weights[(7*bank+j)*256+t];
    const h=Math.max(-128,Math.min(127,(dot+8)>>4));
    k[t]=(h*input.gains[pos*256+t]+32)>>6;
  }
  const out=new Uint8Array(16384);
  const column=new Uint8Array(128);
  let offset=16384*pos;
  for(let y=0;y<128;y++){
    let row=0;
    for(let x=0;x<128;x++){
      row+=input.residuals[offset++];
      column[x]+=row;
      const pixel=column[x]+k[(y>>>3)*16+(x>>>3)];
      if(pixel<0||pixel>255)throw Error('Delta palette overflow');
      out[y*128+x]=pixel;
    }
  }
  return out;
}
module.exports={parse,display,decode};
