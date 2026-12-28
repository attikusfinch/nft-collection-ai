'use strict';
const assert=require('node:assert/strict');
const {shapes,readModel}=require('./infer.js');
const small={C:32,H1:96,H2:96,U:24,V:24,A:44,B:24};
const large={C:48,H1:128,H2:128,U:32,V:32,A:64,B:32};
const names=['L1','MID','L2','L3','UP1','UP2','RGB'];
function generate(options={}) {
  const {T=4,shift=8,density=.35,words=['L1','MID'],time=names.slice(0,4),place=false,
    a=Array.from({length:T-1},(_,i)=>Math.min(63,Math.max(1,Math.round((i+1)*64/T))))}=options;
  const header={...small,T,a,layers:names.map(name=>({name,shift:shift[name]??shift,
    words:words.includes(name),time:time.includes(name)}))};
  for(const key of Object.keys(small))header[key]=options[key]??small[key];
  for(const l of header.layers)if(l.name==='UP1'||l.name==='UP2') {
    if(place===true||Array.isArray(place)&&place.includes(l.name))l.place=true;
  }
  const json=Buffer.from(JSON.stringify(header)),prefix=Buffer.from('SCD1....');
  prefix.writeUInt32LE(json.length,4);
  const chunks=[prefix,json];
  for(const [index,l] of (options.decoderLayers??shapes(header)).entries()) {
    if(options.decoderLayers&&index<4)continue;
    // Independent streams per layer so adding token columns leaves W unchanged.
    let state=((options.seed??12345)+index*7919)>>>0;
    const random=()=>((state=(Math.imul(state,1664525)+1013904223)>>>0)/4294967296);
    const jitter=r=>Math.floor(random()*(2*r+1))-r;
    const {input:d,rows:n,sites:s}=l,rgb=l.name==='RGB';
    const rate=density[l.name]??density;
    assert(rate>=0&&rate<=1);
    const radius=Math.min(12,Math.max(2,Math.floor(340/Math.max(1,d*rate))));
    const filters=Int8Array.from({length:(rgb?28:n)*d},()=>random()<rate?
      (random()<.5?-1:1)*(1+Math.floor(random()*radius)):0);
    const w=rgb?Int8Array.from({length:n*d},(_,i)=>{
      const j=Math.floor(i/d),p=j%16,group=2*(p>>3)+((p&3)>>1);
      return filters[p*d+i%d]+filters[(16+4*Math.floor(j/16)+group)*d+i%d];
    }):filters;
    const k=Buffer.alloc(n);
    const signed=(n,fn)=>{
      const b=Buffer.alloc(n*2);
      for(let i=0;i<n;i++)b.writeInt16LE(fn(i),2*i);
      return b;
    };
    const bias=[];
    for(let j=0;j<n;j++) {
      const row=w.subarray(j*d,j*d+d);
      while(row.reduce((s,v)=>s+Math.abs(v),0)>840)
        for(let i=0;i<d;i++)row[i]=Math.trunc(row[i]/2);
      const scale=Math.hypot(...row)*.8;
      k[j]=Math.max(0,Math.round(Math.log2(Math.max(1,scale)))-(rgb?2:0));
      bias.push((rgb?128:30)*(1<<k[j])-32*row.reduce((a,b)=>a+b,0));
    }
    chunks.push(k,Buffer.from(w.buffer),signed(n*s,i=>bias[Math.floor(i/s)]+jitter(90)));
    if(l.time)state^=0x9e3779b9;
    const times=l.time?signed(n*T,()=>jitter(120)):null;
    if(l.words)chunks.push(signed(51*n*s,()=>jitter(80)));
    if(times)chunks.push(times);
  }
  if(options.decoderLayers)return chunks.slice(2);
  const bytes=Buffer.concat(chunks);
  readModel(bytes); // certify before returning a fixture
  return bytes;
}
if(require.main===module) {
  const bytes=generate(JSON.parse(process.argv[2]||'{}'));
  require('node:fs').writeFileSync(require('node:path').join(__dirname,'random.bin'),bytes);
  console.log('random.bin',bytes.length,'bytes');
}
module.exports={generate,small,large};
