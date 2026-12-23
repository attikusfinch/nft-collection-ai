// RFC 9649, lossless indexed WebP. The VP8L reader consumes bits LSB-first
// but canonical literal codes MSB-first. Reverse the order of the colour
// table once at build time so that the decoder emits raw indices as bytes.
const assert=require('node:assert/strict');
function reverse8(v){
  v=(v&85)<<1|v>>1&85;
  v=(v&51)<<2|v>>2&51;
  return ((v&15)<<4)|(v>>4);
}
function header(lut,adaptive=null,pixels=16384){
  assert.equal(lut.length,768);
  let bytes=[],pos=0;
  const put=(x,n=1)=>{
    assert(Number.isInteger(x)&&x>=0&&x<2**n);
    for(let i=0;i<n;i++,pos++)bytes[pos>>3]=(bytes[pos>>3]||0)|((x>>i&1)<<(pos&7));
  };
  // A degenerate meta-code whose only symbol is 8. The first 256
  // literals therefore form a complete fixed-width code. Leave all
  // green-channel length symbols unused and limit the symbol count.
  function literals(limit,extra=0){
    put(0);
    put(8+extra,4);
    for(let i=0;i<12+extra;i++)put(i===11?1:0,3);
    put(limit?1:0);
    if(limit){put(3,3);put(254,8);}
  }
  function constant(value=0){
    put(1);put(0);put(value?1:0);put(value,value?8:1);
  }
  put(0x2f,8);put(127,14);put(127,14);put(0,4);
  put(1);put(3,2);put(255,8);
  put(0);
  // RGB deltas use full 8-bit codes. The only alpha deltas are 255 and 0.
  // Three extra unused lengths in the first tree and an explicit
  // count for red align the start of the raw image on a 16-bit boundary.
  // No inter-row bits, end tag, RIFF padding or checksum is needed.
  literals(true,3);literals(true);literals(false);
  put(1);put(1);put(0);put(0);put(255,8);constant();
  for(let i=0;i<256;i++){
    const now=3*(adaptive?i:reverse8(i)),prev=3*(adaptive?(i-1):reverse8(i-1&255));
    for(const j of [1,0,2])put(reverse8((lut[now+j]-(i?lut[prev+j]:0))&255),8);
    put(+(i===0));
  }
  if(adaptive){
    // One predictor block, mode 12. Its 1x1 subimage has a single literal.
    put(1);put(0,2);put(7,3);put(0);
    constant(12);constant();constant();constant();constant();
    put(0);put(0);put(0);
    // Literal length codes 0..15 all have length four. No run-length
    // codes in these two small tables, which are shared by every palette.
    const tree=lengths=>{
      put(0);put(15,4);
      for(const v of [17,18,0,1,2,3,4,5,16,6,7,8,9,10,11,12,13,14,15])put(v<16?4:0,3);
      put(0);
      for(const width of lengths)put(reverse8(width)>>>4,4);
    };
    assert.equal(adaptive.green.length,280);
    assert.equal(adaptive.distance.length,40);
    tree(adaptive.green);
    constant();constant();constant();
    tree(adaptive.distance);
  }else{
    put(0);put(0);put(0); // no further transforms, colour cache or meta image
    literals(true);constant();constant();constant(255);constant();
  }
  assert.equal(pos%16,0);
  assert(Number.isInteger(pixels)&&pixels>=0&&pixels%2===0);
  const size=bytes.length+pixels;
  const riff=Buffer.from('RIFF....WEBPVP8L....');
  riff.writeUInt32LE(12+size,4);riff.writeUInt32LE(size,16);
  const buf=Buffer.concat([riff,Buffer.from(bytes)]);
  assert.equal(buf.length,adaptive?1030:858);
  return buf;
}
function palette(palettes,theme,variant){
  return header(palettes[theme].slice(768*variant,768*(variant+1)));
}
function headerPage(variant,palettes=require('../prism/palettes.json')){
  const {beginCell,Cell}=require('@ton/core');
  const {tree}=require('./model.cjs');
  const {themeId,repeat}=require('./weights.cjs');
  return tree(repeat(60,o=>{
    const bytes=palette(palettes,themeId(o),variant);
    let tail=Cell.EMPTY;
    for(let i=0;i<bytes.length;i+=126)
      tail=beginCell().storeBuffer(bytes.subarray(i,i+126)).storeRef(tail).endCell();
    return tail;
  }));
}
function oracle(theme,seed,student=false){
  const {light}=require('./edition.cjs');
  let colors,pixels;
  if(student){
    const s=require('./student/model.cjs');
    colors=s.palettes;
    pixels=s.render(theme,seed);
  }else{
    const {select,reference}=require('./weights.cjs');
    colors=require('../prism/palettes.json');
    pixels=reference(select(theme,seed).bytes,theme,seed);
  }
  return Buffer.concat([palette(colors,theme,light(seed)),pixels]);
}
// Both row packers build a byte-aligned snake in raster order. VP8L
// needs the four 32-byte words without a filter byte for each row.
// This affects only the static row writers, never the neural decoder.
function rawRows(source,marker){
  const at=source.indexOf(marker);
  assert(at>=0);
  const writer=source.slice(at),filter='x{00} STSLICECONST ';
  assert.equal(writer.split(filter).length-1,4);
  return source.slice(0,at)+writer.replaceAll(filter,'');
}
module.exports={reverse8,header,headerPage,oracle,rawRows};
