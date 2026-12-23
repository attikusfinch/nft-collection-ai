// Compile 24 cells of conditional RGB projections per pose. JPEG scan
// bodies use ordinary forward snakes. Their cells can be referenced as-is.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {createHash}=require('node:crypto'),{inflateSync}=require('node:zlib');
const {beginCell,Cell}=require('@ton/core');
const {tree}=require('../model.cjs');
const {repeat,banks}=require('../weights.cjs');
const {parse,decode}=require('./infer.cjs');
const raw=inflateSync(fs.readFileSync(path.join(__dirname,'jpeg.bin')),{maxOutputLength:8400000});
assert.equal(createHash('sha256').update(raw).digest('hex'),require('../fixtures.json').jpegModel);
const model=parse(raw),table=banks[0].bytes.subarray(0,256);
const oracle=(theme,seed)=>Buffer.from(decode(model,table,theme,seed));
const page=(o,seed)=>2*((o+37*((seed>>>15)&7))%60)+(seed>>>18);

function pose(pos){
  const {weights,dc,adjust,ends}=model;
  const offset=384*pos;
  const field=7*offset;
  let n=Cell.EMPTY;
  for(let row=23;row>=0;row--){
    const b=beginCell();
    // Interleave the even and odd positions of each 32-coefficient word.
    function lanes(fn){
      let v=0n;
      for(let x=0;x<16;x++){
        const i=32*(row>>1)+2*x+(row&1);
        v=(v<<16n)|BigInt(fn(i));
      }
      return v;
    }
    for(let j=0;j<6;j+=2){
      const p=field+384*j;
      b.storeUint(lanes(i=>128+weights[p+i]+256*(128+weights[p+384+i])),256);
    }
    b.storeUint(lanes(i=>{
      const prev=i===0||i===256||i===320?0:dc[offset+i-1];
      const diff=128+dc[offset+i]-prev;
      const last=32+weights[field+6*384+i];
      assert(diff>0&&diff<256&&last>=0&&last<64);
      return diff+(last<<8);
    }),254);
    assert.equal(b.bits,1022);
    n=b.storeRef(n).endCell();
  }
  let suffix;
  const ac=ends[pos];
  assert(ac[0]===255&&ac[1]===218&&ac.at(-1)===217);
  for(let j=ac.length;j>0;j-=127){
    const b=beginCell().storeBuffer(ac.subarray(Math.max(0,j-127),j));
    if(suffix)b.storeRef(suffix);
    suffix=b.endCell();
  }
  const b=beginCell();
  for(const v of adjust.subarray(12*pos,12*pos+12))b.storeInt(v,8);
  return b.storeRef(n).storeRef(suffix).endCell();
}
function header(o,light){
  const off=456*(4*o+light);
  const data=Buffer.from(model.headers.subarray(off,off+456));
  assert.equal(data.readUInt16BE(0),0xffd8);
  let tail=Cell.EMPTY;
  for(let i=0;i<456;i+=114)
    tail=beginCell().storeBuffer(data.subarray(i,i+114)).storeRef(tail).endCell();
  return tail;
}
function buildPages({subset}={}){
  const pages=new Array(125);
  const groups=repeat(120,()=>Array(8).fill(Cell.EMPTY));
  for(let o=0;o<60;o++){
    if(subset&&!subset.includes(o))continue;
    for(let s=0;s<16;s++)groups[page(o,s<<15)][s&7]=pose(o*16+s);
  }
  groups.forEach((xs,i)=>{if(xs.some(c=>c!==Cell.EMPTY))pages[i]=tree(xs);});
  const b=beginCell();
  for(let i=0;i<2;i++){
    const s=beginCell();
    for(const x of table.subarray(128*i,128*i+128))s.storeUint(x,6);
    b.storeRef(s);
  }
  pages[120]=b.endCell();
  for(let l=0;l<4;l++)pages[121+l]=tree(repeat(60,o=>header(o,l)));
  return pages;
}
module.exports={buildPages,model,raw,table,oracle,page,pose};
