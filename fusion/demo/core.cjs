// Portable, exactly the model and byte encoder verified at export.
// All calls are local. The sandbox receipt is only a reproducibility check.
const {readModel, infer, quantiles} = require('../infer.cjs');
const {jpeg} = require('../spectral.cjs');
const {catalog} = require('../words.cjs');
const {unpack} = require('./pack.cjs');
const hash = async bytes => new Uint8Array(await crypto.subtle.digest('SHA-256',bytes));
const hex = a => Array.from(a,x=>x.toString(16).padStart(2,'0')).join('');
function b64(s) {
  if(Uint8Array.fromBase64)return Uint8Array.fromBase64(s);
  const raw=atob(s),result=new Uint8Array(raw.length);
  for(let i=0;i<raw.length;i++)result[i]=raw.charCodeAt(i);
  return result;
}
const rev = Uint8Array.from({length:256},(_,b)=>{
  let v=0;
  for(let i=0;i<8;i++)v=v*2+((b>>i)&1);
  return v;
});
const MAX=(1n<<64n)-1n;
function webp(rgb,header) {
  const out=new Uint8Array(header.length+rgb.length);
  out.set(header);
  for(let i=0;i<rgb.length;i+=3){
    out[i+header.length]=rev[rgb[i+1]];
    out[i+header.length+1]=rev[rgb[i]];
    out[i+header.length+2]=rev[rgb[i+2]];
  }
  return out;
}
function seedNumber(s) {
  if (!/^(0|[1-9][0-9]{0,19})$/.test(s) || BigInt(s)>MAX) throw Error('seed');
  return BigInt(s);
}
const held = y => y[2] === (3*y[1]+2)%8;
// Independent draws, including the optional "none" entries. Reject an
// incomplete final bucket so even 5 and 12 choices are equiprobable.
function draw(factors,selected,random=crypto) {
  if(selected.length!==factors.length)throw Error('selection');
  const y=selected.map((v,i)=>{
    const n=factors[i].length;
    if(!Number.isInteger(v)||v < -1||v>=n)throw Error('selection');
    if(v!==-1)return v;
    let x;
    do{x=random.getRandomValues(new Uint32Array(1))[0];}
    while(x>=Math.floor(2**32/n)*n);
    return x%n;
  });
  const [hi,lo]=random.getRandomValues(new Uint32Array(2));
  return {y,seed:(BigInt(hi)<<32n)|BigInt(lo)};
}
async function open(payload,{verify=true}={}) {
  const stream=new Blob([b64(payload.weights)]).stream().pipeThrough(new DecompressionStream('deflate'));
  let bytes=new Uint8Array(await new Response(stream).arrayBuffer());
  if(payload.packed)bytes=unpack(bytes);
  if(hex(await hash(bytes))!==payload.sha256)throw Error('model checksum');
  const m=readModel(bytes);
  if(!m.views)throw Error('Expected a model with selectable views');
  const header=b64(payload.header);
  const mime=m.spectrum?'image/jpeg':'image/webp';
  const suffix=m.spectrum?'jpg':'webp';
  async function run(y,seed) {
    const n=seedNumber(String(seed));
    const input=new Uint8Array(8);
    new DataView(input.buffer).setBigUint64(0,n,false);
    const raw=infer(m,y,quantiles(m,await hash(input)));
    const file=m.spectrum?jpeg(raw,m.spectrum):webp(raw,header);
    return {file,sha256:hex(await hash(file)),y,seed:n};
  }
  if(verify&&payload.receipt){
    const r=payload.receipt;
    const sample=await run(r.labels,r.seed);
    if(sample.sha256!==r.sha256)throw Error('W5 receipt mismatch');
  }
  const vocab=catalog(m.wardrobe);
  return {run,mime,suffix,size:m.size,extra:m.extra,n:m.extra?6:4,wardrobe:m.wardrobe,
    ...vocab,options:(axis,base,count)=>options(vocab.factors,axis,base,count)};
}
function options(factors,axis,base,count=6) {
  const i=Number(axis);
  const choices=i<0?count:factors[i].length;
  return Array.from({length:choices},(_,k)=>{
    const y=base.y.slice();
    let seed=base.seed;
    if(i<0) seed=(seed+BigInt(k))&MAX;
    else y[i]=k;
    return {y,seed};
  });
}
module.exports={open,draw,held,seedNumber,MAX};
