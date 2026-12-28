// Portable SCD1/SCD2/SCD3 scalar oracle. Include as a classic script or require().
(function installSCD(root) {
'use strict';
const check=(v,msg)=>{if(!v)throw Error('SCD: '+msg);};
const sizes=[16,12,8,5,8,2];
const within=(x,lo,hi)=>Number.isInteger(x)&&x>=lo&&x<=hi;
function shapes({C,H1,H2,U,V,A,B,T,a,p,layers,fine},flow=p!==undefined) {
  if(flow)a=p;
  check(fine===undefined||flow&&fine===2&&C%4===0,'fine latent');
  check([C,H1,H2,U,V,A,B].every(x=>within(x,1,255))&&U<=H1,'dimensions');
  check(within(T,1,256)&&Array.isArray(a)&&a.length===T-1&&a.every(x=>within(x,1,63)),'schedule');
  check(Array.isArray(layers)&&layers.length===7,'layers');
  return [['L1',C,H1,8,1],['MID',4*U,4*V,4,2],['L2',H1+V,H2,8,1],
    ['L3',H2+C,C,8,1],fine?['UP1',C/4,A,16,1]:['UP1',C,4*A,8,2],['UP2',A,4*B,16,2],['RGB',B,48,32,4]]
    .map(([name,input,rows,side,growth],i)=>{
      const l=layers[i], {shift,words,time=flow?false:undefined,place=false}=l;
      const expert=flow&&i<4;
      if(fine&&i>=4)check(!place&&l.edge==='repeat',name+' fine decoder');
      check(l.edge===undefined||flow&&i>=4&&l.edge==='repeat',name+' edge');
      if(flow)check(!time&&(expert?words&&(l.route===null||within(l.route,0,5)):l.route==null),name+' routing');
      check(typeof place==='boolean'&&(!place||i===4||i===5),name+' place');
      check(l.name===name&&(shift===0||within(shift,4,65535))&&
        typeof words==='boolean'&&typeof time==='boolean'&&(i<4||(!words&&!time)),name+' header');
      return {name,input,rows,side,growth,shuffle:growth>1,place,sites:i<4||place?side*side:1,
        levels:i===6?255:63,shift,words,time,edge:l.edge,...(fine&&i===4?{fine}:{}),...(expert?{route:l.route,narrow:l.narrow,
          experts:l.route===null?1:sizes[l.route]}:{})};
    });
}
// Independent axes. Subtracting these minima makes every addend unsigned
// in the TVM tables. Each can only increase the running biased sum.
function bounds(l,j,p,T) {
  const at=j*l.sites+p, stride=l.rows*l.sites;
  const mins=[];
  let lo=l.b[at], hi=lo, offset=0;
  function group(xs,start,n,step) {
    let a=Infinity,b=-Infinity;
    for(let i=0;i<n;i++) {
      const v=xs[start+i*step];
      a=Math.min(a,v); b=Math.max(b,v);
    }
    mins.push(a); lo+=a; hi+=b;
  }
  if(l.words)for(const size of sizes) {
    group(l.word,at+offset*stride,size,stride);
    offset+=size;
  }
  if(l.time)group(l.timeBias,j,T,l.rows);
  return {mins,lo,hi};
}
function certifyFlow(l,T) {
  const {anchor,units}=l.narrow||{},n=l.rows,N=n*l.sites;
  check(n<=248&&n%2===0&&within(anchor,0,5)&&Array.isArray(units)&&
    units.length===n&&units.every(v=>within(v,1,256)),l.name+' narrow header');
  const minima=new Int16Array(6*N),floor=new Int32Array(N),ceil=new Int32Array(N);
  for(let at=0;at<N;at++) {
    const u=units[Math.floor(at/l.sites)];
    let offset=0,peak=0;
    for(let g=0;g<6;g++) {
      let a=Infinity,b=-Infinity;
      for(let i=0;i<sizes[g];i++) {
        const x=l.word[at+(offset+i)*N];
        a=Math.min(a,x);b=Math.max(b,x);
      }
      if(g!==anchor) {
        for(let i=0;i<sizes[g];i++)check((l.word[at+(offset+i)*N]-a)%u===0,l.name+' word unit');
        peak+=(b-a)/u;
      }
      minima[g*N+at]=a; floor[at]+=a;ceil[at]+=b;
      offset+=sizes[g];
    }
    check(peak<=255,l.name+' word byte carry at '+at);
  }
  const base=new Uint16Array(T*N);
  const ranges=Array.from({length:T*l.experts},(_,m)=>{
    const t=Math.floor(m/l.experts);
    return Array.from({length:n},(_,j)=>{
      check(l.k[j]<=9,'exponent');
      const s=l.s?.[t*n+j]??0;
      let neg=63*Math.min(0,s),pos=63*Math.max(0,s);
      const start=(m*n+j)*l.input;
      for(let i=start;i<start+l.input;i++) {
        const w=l.w[i];
        if(w<0)neg+=63*w;else pos+=63*w;
      }
      let lo=Infinity,hi=-Infinity;
      for(let i=j*l.sites;i<(j+1)*l.sites;i++) {
        const v=l.b[t*N+i]-32*s;
        base[t*N+i]=32768+v+floor[i];
        lo=Math.min(lo,v+floor[i]+neg);hi=Math.max(hi,v+ceil[i]+pos);
      }
      check(lo>=-32768&&hi<=32767&&neg>=-65535&&pos<=65535,l.name+' lane bound matrix '+m+' row '+j);
      return [lo,hi];
    });
  });
  return {base,minima,ranges};
}
function certify(l,T) {
  if(l.experts)return certifyFlow(l,T);
  const intervals=[];
  for(let j=0;j<l.rows;j++) {
    check(within(l.k[j],0,l.levels===255?7:9),l.name+' exponent');
    let neg=0,pos=0;
    for(const w of l.w.subarray(j*l.input,(j+1)*l.input)) {
      if(w<0)neg+=63*w; else pos+=63*w;
    }
    let low=Infinity,high=-Infinity;
    for(let p=0;p<l.sites;p++) {
      const {lo,hi}=bounds(l,j,p,T);
      low=Math.min(low,lo+neg); high=Math.max(high,hi+pos);
    }
    check(neg>=-65535&&pos<=65535&&low>=-32768&&high<=32767,
      l.name+' row '+j+' lane bound ['+low+','+high+']');
    intervals.push([low,high]);
  }
  return intervals;
}
function readModel(bytes) {
  if(bytes instanceof ArrayBuffer)bytes=new Uint8Array(bytes);
  const view=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  let p=0;
  function take(n) {
    check(p+n<=bytes.length,'short model');
    p+=n;
    return bytes.subarray(p-n,p);
  }
  function signed(n) {
    const start=p;
    take(n*2);
    const xs=new Int16Array(n);
    for(let i=0;i<n;i++)xs[i]=view.getInt16(start+2*i,true);
    return xs;
  }
  const utf8=new TextDecoder('utf-8',{fatal:true});
  const magic=utf8.decode(take(4)),flow=magic==='SCD2'||magic==='SCD3';
  check(flow||magic==='SCD1','magic');
  take(4);
  const header=JSON.parse(utf8.decode(take(view.getUint32(4,true))));
  check(magic==='SCD3'?header.fine===2:header.fine===undefined,'fine header');
  check(flow?header.a===undefined:header.p===undefined,'wrong schedule');
  const layers=shapes(header,flow);
  for(const l of layers) {
    const n=l.rows*l.sites;
    l.k=take(l.rows);
    const w=take(l.rows*l.input*(l.experts?header.T*l.experts:1));
    l.w=new Int8Array(w.buffer,w.byteOffset,w.length);
    l.b=signed(n*(l.experts?header.T:1));
    if(l.words)l.word=signed(51*n);
    if(flow&&l.name==='L3') {
      const v=take(header.T*l.rows);
      l.s=new Int8Array(v.buffer,v.byteOffset,v.length);
    }
    if(l.time)l.timeBias=signed(header.T*l.rows);
    certify(l,header.T);
  }
  check(p===bytes.length,'trailing data');
  return {...header,layers,magic};
}
function tags(y,seed) {
  check(typeof seed==='bigint'&&seed>=0n&&seed<1n<<64n,'uint64 seed');
  const breed=y.length===7?y[6]:Number(seed>>62n);
  check((y.length===6||y.length===7)&&within(breed,0,3)&&
    sizes.every((n,i)=>within(y[i],0,i===0?3:n-1)),'request');
  return [4*y[0]+breed,16+y[1],28+y[2],36+y[3],41+y[4],49+y[5]];
}
async function noise(C,seed,draw) {
  const data=new Uint8Array(11), out=new Uint8Array(64*C);
  new DataView(data.buffer).setBigUint64(0,seed);
  data[8]=draw;
  const jobs=[];
  for(let phase=0;phase<4;phase++)for(let ch=0;ch<C;ch++) {
    data[9]=phase; data[10]=ch;
    jobs.push(crypto.subtle.digest('SHA-256',data).then(hash=>{
      const bytes=new Uint8Array(hash);
      for(let i=0;i<16;i++) {
        const a=bytes[30-2*i],b=bytes[31-2*i];
        const p=8*(2*(i>>2)+(phase>>1))+2*(i%4)+phase%2;
        out[p*C+ch]=2+(a>>4)+(a&15)+(b>>4)+(b&15);
      }
    }));
  }
  await Promise.all(jobs);
  return out;
}
function runLayer(l,x,ids,t) {
  const {input:d,side:s,rows:n,sites,growth:g}=l;
  const out=new Uint8Array(s*s*n),v=new Uint8Array(d);
  const q=l.shift?Math.floor(d/l.shift):0;
  const expert=l.experts&&l.route!==null?ids[l.route]-sizes.slice(0,l.route).reduce((a,b)=>a+b,0):0;
  const start=l.experts?(t*l.experts+expert)*n*d:0;
  check(x.length===s*s*d,l.name+' input');
  for(let p=0;p<s*s;p++) {
    const r=Math.floor(p/s),c=p%s;
    for(let i=0;i<d;i++) {
      const src=i<q?(c?p-1:-1):i<2*q?(c+1<s?p+1:-1):i<3*q?(r?p-s:-1):i<4*q?(r+1<s?p+s:-1):p;
      v[i]=src<0?(l.edge==='repeat'?x[p*d+i]:0):x[src*d+i];
    }
    for(let j=0;j<n;j++) {
      const at=j*sites+p%sites;
      let z=l.b[at+(l.experts?t*sites*n:0)];
      if(l.s)z+=l.s[t*n+j]*(x[(p+1)*d-n+j]-32);
      if(l.words)for(const id of ids)z+=l.word[id*sites*n+at];
      if(l.time)z+=l.timeBias[t*n+j];
      for(let i=0;i<d;i++)z+=v[i]*l.w[start+j*d+i];
      const dest=(r*g+Math.floor(j/g)%g)*s*g+c*g+j%g;
      out[dest*(n/(g*g))+Math.floor(j/(g*g))]=Math.min(l.levels,Math.max(0,z>>l.k[j]));
    }
  }
  return out;
}
function concat(a,b) {
  const u=a.length/64,v=b.length/64, out=new Uint8Array(a.length+b.length);
  for(let i=0;i<64;i++) {
    out.set(a.subarray(i*u,i*u+u),i*(u+v));
    out.set(b.subarray(i*v,i*v+v),i*(u+v)+u);
  }
  return out;
}
function unshuffle(h,U,H1) {
  const out=new Uint8Array(64*U);
  for(let r=0;r<8;r++)for(let c=0;c<8;c++)for(let j=0;j<U;j++)
    out[((r>>1)*4+(c>>1))*4*U+4*j+2*(r%2)+c%2]=h[(r*8+c)*H1+j];
  return out;
}
function unfold(x) {
  const d=x.length/256;
  check(Number.isInteger(d)&&d>0,'fine channels');
  const y=new Uint8Array(x.length);
  for(let r=0;r<16;r++)for(let c=0;c<16;c++)for(let i=0;i<d;i++)
    y[(16*r+c)*d+i]=x[4*(((r>>1)*8+(c>>1))*d+i)+2*(r&1)+(c&1)];
  return y;
}
function decode(layers,x,visit) {
  for(const l of layers) {
    if(l.fine)x=unfold(x);
    x=runLayer(l,x);
    visit?.(l.name,x);
  }
  return x;
}
async function infer(model,y,seed,visit) {
  const {C,U,H1,T,layers,a}=model, ids=tags(y,seed);
  let x,old;
  for(let t=0;t<T;t++) {
    const e=t&&model.p?old:await noise(C,seed,t);
    if(!t)x=e;
    else {
      const k=model.p?64-model.p[t-1]:a[t-1];
      x=Uint8Array.from(x,(v,i)=>(k*v+(64-k)*e[i]+32)>>6);
    }
    visit?.(t?(model.p?'Euler':'re-noise'):'noise',x,t);
    old=x;
    const apply=(i,input)=>{
      const y=runLayer(layers[i],input,ids,t);
      visit?.(layers[i].name,y,t);
      return y;
    };
    const h1=apply(0,x);
    const m=apply(1,unshuffle(h1,U,H1));
    const h2=apply(2,concat(h1,m));
    x=apply(3,concat(h2,x));
  }
  return decode(layers.slice(4),x,visit);
}
const api={readModel,shapes,sizes,bounds,certify,tags,noise,runLayer,unfold,decode,infer};
if(typeof module!=='undefined')module.exports=api;
else {
  // A classic script can bootstrap the exact same oracle in a Blob
  // worker even when file: restrictions prevent importScripts().
  Object.defineProperty(api,'workerSource',{value:()=>'('+installSCD.toString()+')(globalThis);'});
  root.SCD1=root.SCD2=root.SCD3=api;
}
})(globalThis);
