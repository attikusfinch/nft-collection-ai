// Progressive JPEG for generated frequency planes. The only fixed bytes are
// syntax and quantization tables. Every nonzero image coefficient is computed
// from the prompt and latent. No per-portrait headers, scans or image data.
'use strict';
const lumaQ=[16,12,12,8,8,8,6,7,7,6,5,6,6,5,5,4,4,4,5,4,4,3,3,4,4,3,3,3,3,2,3,3,3,3,2,2];
const colorQ=[16,8,8,4,4,4,3,3,3,3,2,3,3,3,2,2,2,2,2,2,2];
const zig=[];
for(let k=0;k<15;k++)for(let p=0;p<8;p++) {
  const r=k%2?p:7-p,c=k-r;
  if(c>=0 && c<8)zig.push(8*r+c);
}
const qt=(a,n)=>Array.from({length:64},(_,i)=>i<n?(a[i]||2):1);
const segment=(type,v)=>[255,type,(v.length+2)>>8,(v.length+2)&255,...v];
const scan=(id,k,last=k)=>segment(218,[1,id,0,k,last,0]);
function jpegLayout(spectrum) {
  const [y,c,side=128]=spectrum,K=y+2*c;
  if(![128,256].includes(side))throw Error("JPEG side");
  const blocks=(side/8)**2;
  if(![y,c].every(n=>Number.isInteger(n)&&n>=1&&n<=64))throw Error('DCT dimensions');
  const qY=qt(lumaQ,y),qC=qt(colorQ,c);
  const book=[1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,7,6,5,4,3,2,1,0];
  // A length-nine AC code encodes an EOB run covering the entire plane.
  const ac=book.slice();
  ac[8]=1;ac.push(Math.log2(blocks)<<4);
  const header=[255,216,...segment(224,[74,70,73,70,0,1,1,0,0,1,0,1,0,0]),
    ...segment(219,[0,...qY,1,...qC]),
    ...segment(194,[8,side>>8,side&255,side>>8,side&255,3,1,17,0,2,17,1,3,17,1]),
    ...segment(196,[0,...book,16,...ac])];
  const planes=[[1,0],[2,0],[3,0]];
  const end=[];
  for(let id=1;id<=3;id++) {
    const n=id===1?y:c;
    for(let k=1;k<n;k++)planes.push([id,k]);
    // The unused high bands use one EOB run per component. They are
    // zero for ALL inputs, just like truncating a frequency transform.
    if(n<64)end.push(...scan(id,n,63),255,0,0,side===128?127:31);
  }
  end.push(255,217);
  return {K,blocks,header,planes,q:planes.map(([i,k])=>(i===1?qY:qC)[k]),end};
}
function magnitudeByte(x) {
  const k=32-Math.clz32(Math.abs(x));
  if(k>7)throw Error('coefficient overflow');
  return 256-(2<<k)+(x<0?(1<<k)-1+x:x);
}
function jpeg(values,spectrum) {
  const {K,blocks,header,planes,end}=jpegLayout(spectrum);
  if(values.length!==K*blocks)throw Error('coefficient count');
  const out=new Uint8Array(header.length+K*(blocks+10)+end.length);
  out.set(header);
  let pos=header.length;
  for(let j=0;j<K;j++) {
    const [id,f]=planes[j];
    out.set(scan(id,f),pos);pos+=10;
    let prev=0;
    for(let i=0;i<blocks;i++) {
      const u=values[i*K+j];
      if(u>127)throw Error('coefficient domain');
      const v=u-64;
      out[pos++]=magnitudeByte(v-prev);
      if(f===0)prev=v;
    }
  }
  out.set(end,pos);
  return out;
}
if(typeof module!=='undefined')module.exports={jpeg,scan,jpegLayout,zig,magnitudeByte};
