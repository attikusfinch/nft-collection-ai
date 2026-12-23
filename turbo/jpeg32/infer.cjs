// Scalar reference decoder, shared by Node and the standalone demo.
// SC32 is little endian. Read the 16-bit arrays with DataView so callers
// may pass an unaligned subarray, in particular an inflated browser asset.
const {encode}=require('../jpeg/infer.cjs');

function parse(raw){
  if(String.fromCharCode(...raw.subarray(0,4))!=='SC32')throw Error('Invalid JPEG32 data');
  const r=new DataView(raw.buffer,raw.byteOffset,raw.length);
  let pos=4;
  const i16=n=>Int16Array.from({length:n},()=>{pos+=2;return r.getInt16(pos-2,true);});
  const take=n=>{pos+=n;return raw.subarray(pos-n,pos);};
  const basis=i16(16*5*32*7);
  const masks=take(960*3*384);
  const base=i16(960*384);
  const adjust=new Int8Array(raw.buffer,raw.byteOffset+pos,960*12);
  pos+=adjust.length;
  const width=r.getUint16(pos,true);pos+=2;
  if(width<=254||width>381)throw Error('Invalid header width');
  const headers=take(240*width);
  const lengths=i16(960);
  const ends=Array.from(lengths,n=>{
    if(n<=0||width+404+n>8200)throw Error('Invalid scan length');
    return take(n);
  });
  if(pos!==raw.length)throw Error('Unexpected JPEG32 data length');
  return {basis,masks,base,adjust,width,headers,ends};
}
function bank(pos){
  return 4*Math.floor(pos/240)+2*((pos>>3)&1)+(pos&1);
}
function scan(model,table,theme,seed){
  if(!Number.isInteger(theme)||theme<0||theme>62||theme>=15&&theme<=17||
    !Number.isInteger(seed)||seed<0||seed>524287)throw Error('Bad JPEG32 input');
  const o=theme>=18?theme-3:theme,pos=16*o+(seed>>>15);
  const light=(seed^(seed>>>7)^(seed>>>14))&3;
  const {basis,masks,base,adjust}=model;
  let n=seed&65535;
  const z=new Int32Array(7);
  for(let k=0;k<9;k++){
    n=(Math.imul(1664525,n)+1013904223)>>>0;
    if(k>=2)z[k-2]=table[n>>>24]-32;
  }
  const b=bank(pos)*5*32*7;
  const data=new Uint8Array(404);
  let j=0;
  for(let c=0;c<3;c++){
    if(c!==0){data.set([255,218,0,8,1,c+1,0,0,0,0],j);j+=10;}
    const start=c===0?0:c===1?256:320;
    let previous=-adjust[(4*pos+light)*3+c];
    for(let i=start;i<start+(c===0?256:64);i++){
      const h=i>>5;
      const at=b+(c===0?i%32:96+i-start)*7;
      let dot=32896;
      for(let k=0;k<7;k++){
        let w=basis[at+k];
        if(c===0)w+=h*basis[at+224+k]+h*(h-1)/2*basis[at+448+k];
        dot+=z[k]*w;
      }
      if(dot<0||dot>=65536)throw Error('Lane overflow');
      const a=dot>>8;
      const q=pos*1152+i;
      const v=base[384*pos+i]+(c===0?
        a-((a>>1)&masks[q])-((a>>2)&masks[q+384])+((a>>3)&masks[q+768]):
        -(a&masks[q])+((a>>1)&masks[q+384])+((a>>2)&masks[q+768]));
      if(v< -128||v>127)throw Error('Byte overflow');
      data[j++]=encode(v-previous);
      previous=v;
    }
  }
  return {o,pos,light,data};
}
function decode(model,table,theme,seed){
  const {o,pos,light,data}=scan(model,table,theme,seed);
  const {width,headers,ends}=model,off=width*(4*o+light);
  const bytes=new Uint8Array(width+404+ends[pos].length);
  bytes.set(headers.subarray(off,off+width));
  bytes.set(data,width);
  bytes.set(ends[pos],width+404);
  return bytes;
}
module.exports={parse,scan,decode,bank};
