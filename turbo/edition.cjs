// Offline compilation of the finite Prism edition. No final image bytes are
// included in the model. Keep the independent oracle separate from the IR.
const assert = require('node:assert/strict');
const fs = require('node:fs'), path = require('node:path');
const {crc32} = require('node:zlib');
const {select,queue,themeId,forward,reference,repeat,banks} = require('./weights.cjs');
const {createHash}=require('node:crypto');
const fixtures=require('./fixtures.json');
const palettes = require('../prism/palettes.json');
const light = seed => (seed^(seed>>>7)^(seed>>>14))&3;
const u32 = v => {const b=Buffer.alloc(4);b.writeUInt32BE(v);return b;};
const stream = Buffer.from('4944415478010180407fbf','hex');
const iend = Buffer.from('0000000049454e44ae426082','hex');
function prefix(theme,l,table=palettes) {
  const chunk=(name,data)=>{
    const b=Buffer.concat([Buffer.from(name),data]);
    return Buffer.concat([u32(data.length),b,u32(crc32(b))]);
  };
  return Buffer.concat([Buffer.from('89504e470d0a1a0a','hex'),
    chunk('IHDR',Buffer.concat([u32(128),u32(128),Buffer.of(8,3,0,0,0)])),
    chunk('PLTE',Buffer.from(table[theme].slice(768*l,768*l+768))),u32(16512+11),stream]);
}
function scanlines(pixels) {
  const raw=Buffer.alloc(16512);
  for(let r=0;r<128;r++)raw.set(pixels.subarray(128*r,128*r+128),129*r+1);
  return raw;
}
function checksum(raw) {
  let a=1,b=0;
  for(const v of raw){a+=v; b+=a;}
  const adler=u32(b%65521*65536+a%65521);
  return Buffer.concat([adler,u32(crc32(adler,crc32(raw,crc32(stream))))]);
}
function png(theme,seed,pixels,table) {
  const raw=scanlines(pixels);
  return Buffer.concat([prefix(theme,light(seed),table),raw,checksum(raw),iend]);
}
function oracle(theme,seed) {
  return png(theme,seed,reference(select(theme,seed).bytes,theme,seed));
}

// Cache reuse is tied to both the teacher and the offline compiler output.
function verifyInputs(){
  const h=createHash('sha256').update(JSON.stringify(queue)).update(JSON.stringify(palettes));
  for(const b of banks)h.update(b.bytes);
  assert.equal(h.digest('hex'),fixtures.inputs,'Prism weights, palette or edition queue changed');
}
function grids(cache) {
  verifyInputs();
  const dir=path.join(__dirname,'tmp');
  const read=()=>{
    const {mins,maxs,result}=JSON.parse(fs.readFileSync(path.join(dir,'ranges.json'),'utf8'));
    assert.equal(result.tested,3840);
    assert.equal(result.sha256,fixtures.originalPng);
    assert.equal(createHash('sha256').update(JSON.stringify([mins,maxs])).digest('hex'),fixtures.bounds);
    assert(Math.min(...mins)>=-32768&&Math.max(...maxs)<=32767);
    const h=createHash('sha256');
    const files=repeat(60,o=>{
      const data=fs.readFileSync(path.join(dir,'grid-'+o+'.bin'));
      assert.equal(data.length,64*7176);
      h.update(data);
      return data;
    });
    assert.equal(h.digest('hex'),fixtures.grids);
    return files;
  };
  if(cache){
    try{return read();}catch(e){
      if(e.code!=='ENOENT'&&e.code!=='ERR_ASSERTION'&&!(e instanceof SyntaxError))throw e;
      console.warn('Missing or stale projection cache. Recomputing all 3,840 inputs.');
    }
  }
  census({save:true});
  return read();
}
function census(options={}) {
  const {save=false}=options;
  const hist=repeat(3,()=>new Float64Array(64));
  const dir=path.join(__dirname,'tmp');
  if(save) fs.mkdirSync(dir,{recursive:true});
  let tested=0;
  const mins=new Int32Array(16*64), maxs=new Int32Array(16*64);
  const hasher = createHash('sha256');
  for(const [o,seeds] of queue.entries()) {
    assert.equal(seeds.length,64);
    assert.equal(new Set(seeds).size,64);
    const all=[];
    for (const seed of seeds) {
      const theme=themeId(o), m=select(theme,seed);
      const {g4,g8,g16,pixels}=forward(m);
      const target=reference(m.bytes,theme,seed);
      assert.deepEqual(pixels,target);
      const raw=scanlines(pixels);
      const sum=checksum(raw);
      const image=png(theme,seed,pixels);
      hasher.update(image);
      if(save)all.push(g4,g8,g16,sum);
      let i=0;
      for(const g of [g4,g8,g16]){
        const h=hist[i++];
        for(const x of g)h[x]++;
      }
      // Certify the complete preactivation range of up8, before saturation.
      const a=64*(8*m.k+4*m.mode+m.g);
      const x=new Uint8Array(128);
      for(let p=0;p<64;p++) {
        const left=p-(p%8!==0), above=p-(p>=8?8:0);
        let id=0;
        for(const pos of [p,left,above,left+above-p]){
          x.set(g8.subarray(32*pos,32*pos+32),id);
          id+=32;
        }
        for(let j=0;j<64;j++) {
          let dot=0;
          const w=m.up8.rows[j].w;
          for(let k=0;k<128;k++)dot+=x[k]*w[k];
          mins[a+j]=Math.min(mins[a+j],dot);
          maxs[a+j]=Math.max(maxs[a+j],dot);
        }
      }
      tested++;
    }
    if(save)fs.writeFileSync(path.join(dir,'grid-'+o+'.bin'),Buffer.concat(all));
  }
  const result={tested,sha256:hasher.digest('hex'),
    up8:{min:Math.min(...mins),max:Math.max(...maxs),maxSpan:Math.max(...maxs.map((x,i)=>x-mins[i]))},
    stages:hist.map((h,i)=>{
      const n=h.reduce((a,b)=>a+b);
      return {size:4<<i,zero:h[0]/n,sat:h[63]/n,entropy:h.reduce((a,b)=>b?a-b/n*Math.log2(b/n):a,0)};
    })};
  if(save)fs.writeFileSync(path.join(dir,'ranges.json'),JSON.stringify({mins:[...mins],maxs:[...maxs],result}));
  return result;
}
module.exports={grids,verifyInputs,light,prefix,scanlines,checksum,png,oracle,stream,iend,census};
if(require.main===module)console.log(census({save:true}));
