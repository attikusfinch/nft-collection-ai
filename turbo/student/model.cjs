const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {beginCell,Cell}=require('@ton/core');
const {queue,banks,themeId,repeat}=require('../weights.cjs');
const {png,checksum,scanlines}=require('../edition.cjs');
const {tree,palettePage}=require('../model.cjs');
const infer=require('./infer.cjs');
const model=fs.readFileSync(path.join(__dirname,'student.bin'));
assert.equal(model.length,114688+960*6144);
assert.equal(require('node:crypto').createHash('sha256').update(model).digest('hex'),
  require('../fixtures.json').studentModel,'Unexpected student weights');
const table=banks[0].bytes.subarray(0,256);
const render=(theme,seed)=>infer(model,table,theme,seed);
// The outer 64 entries on either side absorb under/overflow. This moves
// 16,384 saturations out of the TVM inner loop. The gradient has 129 levels.
const display=index=>Math.max(0,Math.min(255,2*index-128));
const palettes=require('../../prism/palettes.json').map(row=>row&&row.map((_,i)=>
  row[768*Math.floor(i/768)+3*display(Math.floor(i/3)%256)+i%3]));
const oracle=(theme,seed)=>png(theme,seed,render(theme,seed),palettes);
// 120 pages of eight conditional embeddings, four shared network pages,
// the quantile table and four palette pages.
const PAGES=129;

// Interleave tile columns 0, 8, 16 and 24. The noise projection and DC
// modulation operate on alternate columns. The inverse transform uses bytes.
function pack16(values,i){
  let word=0n;
  for(let j=0;j<8;j++){
    const v=values[i+j], w=values[i+j+16];
    word=(word<<32n)|BigInt(v*65536+w);
  }
  return word;
}
function pack32(values,i) {
  let word=0n;
  for(let j=0;j<8;j++)for(let k=0;k<32;k+=8)
    word=(word<<8n)|BigInt(values[i+j+k]);
  return word;
}
// The getter variants trade a few more masks for a smaller transferable
// network. Six signed 7-bit weights plus one signed 4-bit weight per site.
function packedNetwork(weights) {
  const planes=Array.from({length:3},()=>new Uint16Array(1024));
  for(let p=0;p<1024;p++){
    const hi=weights[6144+p]+8;
    assert(hi>=0&&hi<16);
    for(let i=0;i<3;i++){
      const a=weights[i*2048+p]+64,b=weights[i*2048+1024+p]+64;
      assert(a>=0&&b>=0&&a<128&&b<128);
      planes[i][p]=a|(b<<7)|((hi>>2*i&3)<<14);
    }
  }
  return tree(repeat(16,k=>{
    const words=[];
    for(let t=3;t>=0;t--){
      const offset=k*64+(t>>>1)*32+(t&1?0:8);
      for(const plane of planes)words.push(pack16(plane,offset));
    }
    let tail=Cell.EMPTY;
    for(let j=8;j>=0;j-=4){
      const b=beginCell();
      for(let i=j;i<j+4;i++)b.storeUint(words[i],i%3===2?254:256);
      tail=b.storeRef(tail).endCell();
    }
    return tail;
  }));
}
function network(bank,packed=false){
  const weights=new Int8Array(model.buffer,model.byteOffset+bank*7168,7168);
  const unsigned=Uint8Array.from(weights,x=>x+128);
  for(let i=0;i<1024;i++){
    let sum=0;
    for(let j=0;j<7;j++)sum+=Math.abs(weights[1024*j+i]);
    assert(sum<=380);
  }
  if(packed)return packedNetwork(weights);
  return tree(repeat(16,k=>{
    // Six projections in a chain and the seventh in a shared side cell.
    const words=[],last=beginCell();
    for(let t=3;t>=0;t--){
      const offset=k*64+(t>>>1)*32+(t&1?0:8);
      for(let j=0;j<6;j++)words.push(pack16(unsigned,j*1024+offset));
      last.storeUint(pack16(unsigned,6*1024+offset),248);
    }
    let next=Cell.EMPTY;
    for(let p=20;p>=0;p-=4){
      const b=beginCell();
      for(const word of words.slice(p,p+4))b.storeUint(word,248);
      if(p===0)b.storeRef(last);
      next=b.storeRef(next).endCell();
    }
    return next;
  }));
}
function embedding(o,slot,checksums){
  const index=o*16+slot;
  const tile=model.subarray(114688+index*6144,114688+(index+1)*6144);
  const dc=Uint16Array.from(repeat(1024,i=>tile.readUInt16LE(i*6)));
  const [x,y,xx,xy]=repeat(4,k=>Uint8Array.from(repeat(1024,i=>tile[6*i+2+k])));
  const root=beginCell().storeBit(checksums);
  if(checksums)for(const s of queue[o].filter(s=>s>>>15===slot)){
    root.storeUint(s,19).storeBuffer(checksum(scanlines(render(themeId(o),s))));
  }
  // Eight PNG rows in three cells of 1023, 1023 and 1022 bits.
  for(let k=0;k<4;k++){
    let head=Cell.EMPTY;
    for(let j=0;j<4;j++){
      const start=256*k+64*j;
      const rest=beginCell();
      const rows=[start+32,start].map(offset=>{
        rest.storeUint(pack16(dc,offset+8),255).storeUint(pack32(xy,offset),256);
        return beginCell().storeUint(pack16(dc,offset),255)
          .storeUint(pack32(x,offset),256).storeUint(pack32(y,offset),256)
          .storeUint(pack32(xx,offset),256);
      });
      head=rows[0].storeRef(rows[1]).storeRef(rest).storeRef(head).endCell();
    }
    root.storeRef(head);
  }
  return root.endCell();
}
function buildPages({subset,checksums=false,portable=false,onRead=false,gif=false,webp=false}={}){
  const pages=new Array(PAGES);
  for(let o=0;o<60;o++){
    if(subset&&!subset.includes(o))continue;
    for(let k=0;k<2;k++)
      pages[2*o+k]=tree(repeat(8,i=>embedding(o,8*k+i,checksums)));
  }
  for(let j=0;j<4;j++)pages[120+j]=tree(repeat(4,i=>network(j*4+i,portable||onRead)));
  const b=beginCell();
  for(let i=0;i<2;i++){
    const s=beginCell();
    for(const x of table.subarray(i*128,i*128+128))s.storeUint(x,6);
    b.storeRef(s);
  }
  pages[124]=b.endCell();
  for(let i=0;i<4;i++)pages[125+i]=webp?require('../webp.cjs').headerPage(i,palettes):gif?require('./gif.cjs').headerPage(palettes,i):palettePage(i,palettes);
  return pages;
}
module.exports={buildPages,render,oracle,network,embedding,PAGES,model,table,palettes,display};
