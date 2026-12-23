// Scalar integer implementation. Each seed drives a learned spatial field.
// A signed separable 4x4 transform maps its conditioned features to pixels.
function decode(model,table,theme,seed,forced){
  if(!Number.isInteger(seed)||seed<0||seed>=524288||!Number.isInteger(theme)||
      theme<0||theme>=63||theme>=15&&theme<=17)throw Error('Invalid input');
  const o=theme>=18?theme-3:theme;
  const pose=16*o+(seed>>>15);
  const bank=8*(seed>>>15&1)+4*(seed>>>18)+Math.floor(o/15);
  const noise=new Int32Array(7);
  let r=seed&65535;
  for(let i=0;i<9;i++){
    r=(Math.imul(r,1664525)+1013904223)>>>0;
    if(i>=2)noise[i-2]=table[r>>>24]-32;
  }
  const weights=new Int8Array(model.buffer,model.byteOffset+bank*7168,7168);
  const planes=new DataView(model.buffer,model.byteOffset+114688+pose*6144,6144);
  const out=new Uint8Array(16384);
  const q=[1,-1,-1,1],l=[2,1,-1,-2];
  for(let i=0;i<1024;i++){
    let dot=0;
    for(let j=0;j<7;j++)dot+=noise[j]*weights[1024*j+i];
    const dcWord=planes.getUint16(6*i,true);
    const gain=(dcWord>>>9)&15;
    const activated=forced??Math.min(255,Math.max(0,128+((dot+8)>>4)));
    const dc=(((dcWord&511)<<4)+activated*gain)>>5;
    if(dc>255)throw Error('DC overflow');
    const a=planes.getUint8(6*i+2),b=planes.getUint8(6*i+3);
    const c=planes.getUint8(6*i+4),d=planes.getUint8(6*i+5);
    const x=(a&31)-16,y=(b&31)-16;
    const px=2*x+(x>>1)+(a>>5)-4,py=2*y+(y>>1)+(b>>5)-4;
    const xx=(c&15)-8,yy=(c>>4)-8;
    const e=(d&31)-16,u=(d>>5)-4,v=(dcWord>>13)-2;
    const pos=(i>>>5)*512+(i&31)*4;
    for(let t=0;t<4;t++)for(let j=0;j<4;j++){
      const diagonal=(j===0||j===3)?((t===0||t===3)?2*e:e):((t===0||t===3)?e:(e>>1));
      const pixel=dc+(j===0?px:j===1?x:j===2?-x:-px)+(t===0?py:t===1?y:t===2?-y:-py)
        +xx*q[j]+yy*q[t]+u*l[t]*q[j]+v*q[t]*l[j]+((j<2)===(t<2)?diagonal:-diagonal);
      if(pixel<0||pixel>255)throw Error('Palette index overflow');
      out[pos+t*128+j]=pixel;
    }
  }
  return out;
}
function infer(model,table,theme,seed){return decode(model,table,theme,seed);}
module.exports=Object.assign(infer,{decode});
