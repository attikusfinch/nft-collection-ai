// Single-frame GIF87a. An LZW code is exactly one byte after a clear with
// a 7-bit palette. Clear every 64 literals, well before code 256 is needed.
// No dictionary search, checksum, off-chain image or URL is involved.
const {beginCell,Cell}=require('@ton/core');
const {tree}=require('../model.cjs');
const {repeat,themeId}=require('../weights.cjs');
const {light}=require('../edition.cjs');
const start=Buffer.from('47494638376180008000f60000','hex');
const image=Buffer.from('2c00000000800080000007','hex');
const end=Buffer.of(1,129,0,59);
function header(palettes,theme,variant){
  const lut=palettes[theme];
  const raw=Buffer.from(lut.slice(768*variant,768*variant+768));
  // Preserve black and white. Only the last two brightness levels (254 and
  // 255) share a palette entry. All other levels map to the exact PNG RGB.
  const p=raw.subarray(64*3,192*3);
  raw.copy(p,127*3,192*3,193*3);
  return Buffer.concat([start,p,image]);
}
function headerPage(palettes,variant){
  return tree(repeat(60,o=>{
    const bytes=header(palettes,themeId(o),variant);
    let tail=Cell.EMPTY;
    for(let i=0;i<bytes.length;i+=120)
      tail=beginCell().storeBuffer(bytes.subarray(i,i+120)).storeRef(tail).endCell();
    return tail;
  }));
}
function literalRows(pixels){
  const rows=Buffer.alloc(131*128);
  for(let y=0;y<128;y++){
    const at=y*131;
    rows[at]=130;
    for(let block=0;block<2;block++){
      rows[at+1+65*block]=128;
      for(let x=0;x<64;x++)
        rows[at+2+65*block+x]=Math.max(0,Math.min(127,pixels[y*128+block*64+x]-64));
    }
  }
  return rows;
}
function oracle(theme,seed) {
  const {palettes,render}=require('./model.cjs');
  return Buffer.concat([header(palettes,theme,light(seed)),literalRows(render(theme,seed)),end]);
}
module.exports={oracle,header,headerPage,literalRows};
