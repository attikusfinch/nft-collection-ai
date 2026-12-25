// A smaller download for the same model file. Word columns of SCF7 are
// byte multiples of a per-row unit, except one full-width group whose
// neighbouring sites are close to each other. unpack() restores the exact
// original bytes, which the page then checks against the model digest.
const groups=[16,12,32,20,8,10];
const text=bytes=>new TextDecoder('utf-8',{fatal:true}).decode(bytes);
const head=bytes=>new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength).getUint32(4,true);
function plan(bytes) {
  const n=head(bytes);
  return {layers:JSON.parse(text(bytes.subarray(8,8+n))),start:8+n+256};
}
function* parts(l) {
  const sites=l.side*l.side;
  yield {plain:l.rows+l.rows*l.input*(l.name==='stem'?sites:1)+(l.words?0:2*l.rows)};
  if(l.words)for(const [i,n] of groups.entries())yield {full:i===l.narrow.anchor,count:n*l.rows*sites,sites,units:l.narrow.units};
}
function convert(input,size,reverse) {
  const {layers,start}=plan(input),out=new Uint8Array(size);
  let from=0,to=0;
  const copy=n=>{out.set(input.subarray(from,from+n),to);from+=n;to+=n;};
  copy(start);
  for(const l of layers)for(const p of parts(l)) {
    if(p.plain!==undefined){copy(p.plain);continue;}
    const {count,sites,units}=p;
    for(let j=0;j<count;j++) {
      if(p.full) {
        // Differences of adjacent sites, low bytes first, then high bytes.
        const first=j%sites===0;
        if(reverse) {
          const step=input[from+j]|input[from+count+j]<<8;
          const last=first?0:out[to+2*j-2]|out[to+2*j-1]<<8;
          const v=(last+step)&65535;
          out[to+2*j]=v;
          out[to+2*j+1]=v>>8;
        } else {
          const v=input[from+2*j]|input[from+2*j+1]<<8;
          const last=first?0:input[from+2*j-2]|input[from+2*j-1]<<8;
          const step=(v-last)&65535;
          out[to+j]=step;
          out[to+count+j]=step>>8;
        }
      } else {
        const unit=units[Math.floor(j/sites)%units.length];
        if(reverse) {
          const v=input[from+j]*unit;
          out[to+2*j]=v;
          out[to+2*j+1]=v>>8;
        } else {
          const v=(input[from+2*j]|input[from+2*j+1]<<8)/unit;
          if(!Number.isInteger(v)||v>255)throw Error('packed column');
          out[to+j]=v;
        }
      }
    }
    const wide=2*count,narrow=p.full?wide:count;
    from+=reverse?narrow:wide;
    to+=reverse?wide:narrow;
  }
  if(from!==input.length||to!==size)throw Error('packed size');
  return out;
}
function sizes(input) {
  const {layers,start}=plan(input);
  let raw=start,packed=start;
  for(const l of layers)for(const p of parts(l)) {
    raw+=p.plain??2*p.count;
    packed+=p.plain??(p.full?2:1)*p.count;
  }
  return {raw,packed};
}
const supported=bytes=>text(bytes.subarray(0,4))==='SCF7';
const pack=bytes=>convert(bytes,sizes(bytes).packed,false);
const unpack=bytes=>convert(bytes,sizes(bytes).raw,true);
module.exports={pack,unpack,supported};
