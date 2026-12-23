// Compile an 8x8-tile model into the same 129-page routing tree as the
// original student. No edition checksum table or ready-made images.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {createHash}=require('node:crypto'),{inflateSync}=require('node:zlib');
const {Cell,beginCell}=require('@ton/core');
const {tree}=require('../model.cjs');
const {repeat,themeId,banks}=require('../weights.cjs');
const {light}=require('../edition.cjs');
const {parse,decode,display}=require('./infer.cjs');
const {bytes,codec}=require('./codec.cjs');
const raw=inflateSync(fs.readFileSync(path.join(__dirname,'delta.bin')),{maxOutputLength:16003337});
assert.equal(createHash('sha256').update(raw).digest('hex'),require('../fixtures.json').deltaModel);
const model=parse(raw);
const {gains,weights,residuals,bias,scale}=model;
const {align,code,text,prefix,image}=codec(model.lengths);
const table=banks[0].bytes.subarray(0,256);
const palettes=require('../../prism/palettes.json').map(row=>row&&row.map((_,i)=>
  row[768*Math.floor(i/768)+3*display(scale,Math.floor(i/3)%256)+i%3]));
const palette=(theme,l)=>palettes[theme].slice(l*768,l*768+768);
const render=(theme,seed)=>decode(model,table,theme,seed);
const oracle=(theme,seed)=>image(render(theme,seed),palette(theme,light(seed)));

// No runtime dictionary walks in the bitstream writer. The shift is
// certified over all seeds and every branch in bounds.cpp.
function codeTables(){
  const tuple=words=>words.map(w=>'b{'+w+'} PUSHSLICE').join(' ')+' '+words.length+' PUSHINT TUPLEVAR';
  const literals=repeat(255,i=>code[(i-bias)&255]);
  return 'fun codeTables():(array<slice>,array<slice>) asm\n    "'+tuple(literals)+'"\n    "'+tuple(align)+'"\n';
}
const lanes=fn=>repeat(16,fn).reduceRight((a,x)=>(a<<16n)|BigInt(x),0n);
function network(bank){
  let tail=Cell.EMPTY;
  for(let y=0;y<16;y++){
    for(let part=1;part>=0;part--){
      const b=beginCell();
      for(let j=part*4;j<Math.min(7,4*part+4);j++)
        b.storeUint(lanes(x=>128+weights[1792*bank+256*j+16*y+x]),248);
      tail=b.storeRef(tail).endCell();
    }
  }
  return tail;
}
function storeBits(b,s){if(s.length)b.storeUint(BigInt('0b'+s),s.length);}
function pose(pos,stats){
  const gain=gains.subarray(pos*256,pos*256+256);
  let tail=Cell.EMPTY,stored=0,bound=1030,cellCount=10;
  for(let y=0;y<16;y++){
    const start=pos*16384+y*1024;
    const z=residuals.subarray(start,start+1024);
    assert.equal(z.readUInt32LE(128),0);
    const field=lanes(x=>{
      const i=16*y+x,g=gain[i];
      // h=clamp(round(dot/16),-128,127). The unsigned TVM projection
      // uses h+128, so compensate 2*g in the static mixed difference.
      const offset=g-(x?gain[i-1]:0)-(y?gain[i-16]:0)+(x&&y?gain[i-17]:0);
      return (g<<9)|256|((z[8*x]+bias-2*offset)&255);
    });
    const ac=repeat(16,x=>text(z.subarray(8*x+1,8*x+8)));
    const bottom=text(z.subarray(132));
    const prefixBits=bottom.length&7;
    const acSize=ac.reduce((sum,v)=>sum+v.length,0);
    const remaining=1023-253-112-7-acSize-prefixBits;
    assert(remaining>=0,'Delta row cannot fit into a cell');
    // Upper bound across all possible latent values, not a seed sample.
    const maxLine=16*14+acSize+27+prefixBits;
    assert(maxLine+remaining<=1023&&maxLine<=1023);
    bound+=Math.ceil((16*14+acSize+27+bottom.length)/16)*2;
    const body=bytes(bottom.slice(prefixBits));
    const keep=Math.min(remaining>>>3,body.length);
    let extra=Cell.EMPTY,count=0;
    for(let i=keep;i<body.length;i+=127){
      extra=beginCell().storeBuffer(body.subarray(i,i+127)).storeRef(extra).endCell();
      count++;
    }
    const b=beginCell().storeUint(field,253).storeUint(count,3).storeUint(bottom.length&15,4);
    for(const part of ac){
      b.storeUint(part.length,7);
      storeBits(b,part);
    }
    storeBits(b,bottom.slice(0,prefixBits));
    b.storeBuffer(body.subarray(0,keep));
    stored+=body.length;
    tail=b.storeRef(tail).storeRef(extra).endCell();
    cellCount+=count+1;
  }
  assert(bound<=9000&&cellCount<=100);
  if(stats)stats.push({pos,bound,cellCount});
  return beginCell().storeUint(stored,16).storeRef(tail).endCell();
}
function headerPage(l){
  // Code lengths and predictor settings are shared across all palettes.
  // Start the shared suffix one bit before the end of the colour table:
  // its last alpha delta is always zero.
  const meta=prefix(palette(0,l)).subarray(848);
  let book=Cell.EMPTY;
  for(let i=0;i<meta.length;i+=91)
    book=beginCell().storeBuffer(meta.subarray(i,i+91)).storeRef(book).endCell();
  return tree(repeat(60,o=>{
    const data=prefix(palette(themeId(o),l));
    assert(data.subarray(848).equals(meta));
    let tail=beginCell().storeBuffer(data.subarray(20,116)).endCell();
    for(let i=116;i<848;i+=122){
      const b=beginCell().storeBuffer(data.subarray(i,i+122));
      if(i+122===848)b.storeRef(book);
      tail=b.storeRef(tail).endCell();
    }
    return tail;
  }));
}
// A page of eight consecutive poses could exceed the 63 kB wallet
// threshold. Stripe the slots over different themes, preserving the slot
// index and the mode bit. The heaviest pages then have comparable sizes.
function page(o,seed){
  return 2*((o+37*((seed>>>15)&7))%60)+(seed>>>18);
}
function buildPages({subset,stats}={}){
  const pages=new Array(129);
  const groups=repeat(120,()=>Array(8).fill(Cell.EMPTY));
  for(let o=0;o<60;o++){
    if(subset&&!subset.includes(o))continue;
    for(let s=0;s<16;s++)groups[page(o,s<<15)][s&7]=pose(16*o+s,stats);
  }
  groups.forEach((xs,i)=>{if(xs.some(c=>c!==Cell.EMPTY))pages[i]=tree(xs);});
  for(let j=0;j<4;j++)pages[120+j]=tree(repeat(4,i=>network(j*4+i)));
  const b=beginCell();
  for(let i=0;i<2;i++){
    const s=beginCell();
    for(const x of table.subarray(i*128,i*128+128))s.storeUint(x,6);
    b.storeRef(s);
  }
  pages[124]=b.endCell();
  for(let i=0;i<4;i++)pages[125+i]=headerPage(i);
  return pages;
}
module.exports={buildPages,page,render,oracle,raw,model,table,codeTables,palettes,pose,network};
