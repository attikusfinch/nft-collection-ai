'use strict';
const assert=require('node:assert/strict');
const {generate:decoder}=require('./random.cjs');
const {shapes,readModel,sizes}=require('./infer.js');
const target={C:64,H1:160,H2:160,U:40,V:40,A:64,B:32,T:4};
function generate(opts={}) {
  const shape={...target};
  for(const key in shape)shape[key]=opts[key]??shape[key];
  const {T}=shape,{density=.30,routes=[5,3,1,2],unit=4,anchor=5,shift=8}=opts;
  const p=opts.p??Array.from({length:T-1},(_,i)=>Math.min(63,Math.max(1,Math.round(64*(T-1-i)/(T-i)))));
  const fine=opts.fine===2,place=opts.place??!fine,edge=opts.edge??(fine?'repeat':undefined);
  const layers=['L1','MID','L2','L3','UP1','UP2','RGB'].map((name,i)=>({
    name,words:i<4,shift:shift[name]??shift,...(i<4?{route:routes[i]}:
      {place:i<6&&(place===true||Array.isArray(place)&&place.includes(name)),time:false,
        edge:Array.isArray(edge)?(edge.includes(name)?'repeat':undefined):edge})}));
  const header={...shape,p,layers,...(fine?{fine:2}:{})},data=[];
  const dec=decoder({...shape,shift,place,words:[],time:[],density:opts.decoderDensity??.35,decoderLayers:shapes(header)});
  const i16=xs=>{
    const b=Buffer.alloc(xs.length*2);
    xs.forEach((v,i)=>b.writeInt16LE(v,i*2));
    return b;
  };
  for(const [i,l] of shapes(header).entries()) {
    if(i>=4) {
      data.push(...dec);break;
    }
    const {rows:n,input:d,sites,experts:e}=l,N=n*sites;
    const rate=density[l.name]??density;
    assert(rate>=0&&rate<=1);
    let state=(opts.seed??1337)+i*13331;
    const random=()=>((state=(Math.imul(state,1664525)+1013904223)>>>0)/4294967296);
    const jitter=r=>Math.floor(random()*(2*r+1))-r;
    const units=Array.from({length:n},(_,j)=>Array.isArray(unit)?unit[j]:unit);
    layers[i].narrow={anchor,units};
    const s=i===3?Int8Array.from({length:n*T},()=>jitter(40)):null;
    const b=new Int16Array(N*T),w=new Int8Array(n*d*e*T);
    const radius=Math.min(12,Math.max(1,Math.floor(600/Math.max(1,d*rate))));
    const k=Buffer.alloc(n,5);
    for(let t=0;t<T;t++)for(let j=0;j<n;j++) {
      let neg=0,pos=0;
      for(let r=0;r<e;r++) {
        const first=((t*e+r)*n+j)*d;
        let lo=0,hi=0;
        for(let a=0;a<d;a++)if(random()<rate) {
          const v=(random()<.5?-1:1)*(1+Math.floor(random()*radius));
          w[first+a]=v;
          if(v<0)lo+=63*v;else hi+=63*v;
        }
        neg=Math.min(neg,lo);pos=Math.max(pos,hi);
      }
      const center=900-Math.round((pos+neg)/2);
      for(let a=0;a<sites;a++)b[(t*n+j)*sites+a]=center+jitter(150);
    }
    data.push(k,Buffer.from(w),i16(b));
    for(let g=0;g<6;g++)data.push(i16(Int16Array.from({length:sizes[g]*N},(_,i)=>
      g===anchor?jitter(120):jitter(24)*units[Math.floor(i/sites)%n])));
    if(s)data.push(Buffer.from(s));
  }
  const json=Buffer.from(JSON.stringify(header)),prefix=Buffer.from(fine?'SCD3....':'SCD2....');
  prefix.writeUInt32LE(json.length,4);
  const bytes=Buffer.concat([prefix,json,...data]);
  readModel(bytes);
  return bytes;
}
module.exports={target,generate};
