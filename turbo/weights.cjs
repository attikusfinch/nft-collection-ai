// Prism's trained integer model, in the original order. Keep the independent
// compact/sandbox/infer.cjs implementation as the oracle for every variant.
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const reference = require('../compact/sandbox/infer.cjs');
const queue = require('../prism/queue.json');
const ordinal = t => t >= 18 ? t - 3 : t;
const themeId = o => o >= 15 ? o + 3 : o;
const repeat = (n, f) => Array.from({length:n}, (_,i)=>f(i));
const clamp = (v, max) => Math.max(0, Math.min(v, max));

function readBank(name) {
  const bytes = Buffer.concat(['model','restore'].map(file =>
    fs.readFileSync(path.join(__dirname, '../prism', name, file+'.bin'))));
  let pos = 2272;
  function layer(d, n, count, name) {
    const weight = pos, scale = weight + d*n*count, bias = scale + 4*n*count;
    pos = bias + 8*n*count;
    return repeat(count, g => {
      const rows = repeat(n, j => {
        const t = g*n+j;
        const w = new Int8Array(bytes.buffer, bytes.byteOffset + weight + d*t, d);
        const s = bytes.readUInt32LE(scale + 4*t);
        const b = Number(bytes.readBigInt64LE(bias + 8*t));
        let min = 0, max = 0;
        for (const a of w) { if (a>0) max += a*63; else min += a*63; }
        assert(Number.isSafeInteger(b) && Math.max(Math.abs(min*s+b),Math.abs(max*s+b)) < 2**52);
        return {w,s,b,min,max};
      });
      return {name, d, n, g, rows};
    });
  }
  const modes = repeat(2, () => ({
    noise: layer(64,128,1,'noise')[0], mapping: layer(128,128,1,'mapping')[0],
    pose: layer(128,128,4,'pose'), project: layer(256,1024,4,'project'),
    up4: layer(256,128,4,'up4'), up8: layer(128,64,4,'up8'),
    pixel: layer(64,64,4,'pixel')
  }));
  assert.equal(pos,2781408);
  const face = layer(80,64,1,'face')[0], detail = layer(64,64,1,'detail')[0];
  assert.equal(pos + 480*577, bytes.length);
  return {bytes, modes, face, detail, codes:bytes.subarray(pos)};
}
const banks = ['a','b'].map(readBank);
function select(theme, seed) {
  const o = ordinal(theme), k = seed>>>15&1, mode = seed>>>18, g = Math.floor(o/15);
  assert(o>=0 && o<60 && themeId(o)===theme && Number.isInteger(seed) && seed>=0 && seed<524288);
  const {bytes,modes,face,detail,codes} = banks[k];
  const {noise,mapping,pose,project,up4,up8,pixel} = modes[mode];
  const slot = (seed>>>16&3)*2+mode;
  const offset = 577*(8*o+slot);
  return {bytes,theme,seed,o,k,mode,g,slot,noise,mapping,pose:pose[g],project:project[g],
    up4:up4[g],up8:up8[g],pixel:pixel[g],face,detail,origin:codes[offset],
    codes:codes.subarray(offset+1,offset+577)};
}

function dense(layer,x,dst=new Uint8Array(layer.n),skip) {
  const {d,n,rows} = layer;
  for (let i=0;i<n;i++) {
    const {w,s,b} = rows[i];
    let dot=0;
    for (let u=0;u<d;u++) dot += x[u]*w[u];
    dst[i]=clamp(Math.floor((dot*s+b)/262144)+(skip ? skip[i]-128 : 0),
      layer.name==='pixel'||layer.name==='detail'?255:63);
  }
  return dst;
}
function project(m) {
  const {bytes,theme,seed} = m;
  const x = new Uint8Array(64);
  let rng = seed&65535;
  for(let i=0;i<32;i++){
    rng=(Math.imul(1664525,rng)+1013904223)>>>0;
    x[i]=bytes[rng>>>24];
    x[i+32]=bytes[256+32*theme+i];
  }
  x[0]=(seed>>>16&1)*63;
  x[1]=(seed>>>17&1)*63;
  const context=dense(m.mapping,dense(m.noise,x));
  const plan=new Uint8Array(256);
  plan.set(context);
  plan.set(dense(m.pose,context),128);
  return dense(m.project,plan);
}
function up(layer, grid, size) {
  const d = layer.d/4, h=layer.n/4;
  const v = new Uint8Array(layer.d), y = new Uint8Array(layer.n);
  const z = new Uint8Array(size*size*layer.n);
  const next = i => size===8 ? Math.max(i-1,0) : Math.min(i+1,size-1);
  for (let i=0;i<size;i++) for (let j=0;j<size;j++) {
    for(let p=0;p<4;p++){
      const src = ((p&2?next(i):i)*size+(p&1?next(j):j))*d;
      v.set(grid.subarray(src,src+d),p*d);
    }
    dense(layer,v,y);
    if (size===16) {
      for(let t=0;t<8;t++) z.set(y.subarray(8*t,8*t+8),128*(8*i+t)+8*j);
    } else for(let p=0;p<4;p++){
      const a = (size===8?3-p:p)*h;
      z.set(y.subarray(a,a+h),((2*i+(p>>>1))*2*size+2*j+(p&1))*h);
    }
  }
  return z;
}
function restore(m,raw) {
  const z = raw.slice(), x=new Uint8Array(80), original=new Uint8Array(64);
  for(let p=0;p<36;p++){
    const base=((m.origin>>>4)+Math.floor(p/6))*1024+((m.origin&15)+p%6)*8;
    for(let q=0;q<64;q++){
      const at=base+(q>>>3)*128+(q&7);
      original[q]=raw[at]; x[q]=raw[at]>>>2;
    }
    x.set(m.codes.subarray(16*p,16*p+16),64);
    const res=dense(m.detail,dense(m.face,x),new Uint8Array(64),original);
    for(let q=0;q<64;q++)z[base+(q>>>3)*128+(q&7)]=res[q];
  }
  return z;
}
function forward(m) {
  const g4 = project(m), g8 = up(m.up4,g4,4), g16 = up(m.up8,g8,8);
  const raw = up(m.pixel,g16,16), pixels = restore(m,raw);
  return {g4,g8,g16,raw,pixels};
}
module.exports={select,project,up,restore,forward,dense,banks,queue,themeId,ordinal,repeat,reference};
if(require.main===module){
  const layers={};
  for(const {modes,face,detail} of banks){
    for(const l of [...modes.flatMap(m=>Object.values(m).flat()),face,detail]){
      (layers[l.name] ||= []).push(...l.rows);
    }
  }
  for(const [name,rows] of Object.entries(layers)){
    const bound = rows.map(r=>r.max-r.min).sort((a,b)=>a-b);
    console.log(name,rows.length,'span',bound[0],bound[bound.length>>>1],bound.at(-1),
      'over16',bound.filter(x=>x>65535).length,
      'abs-scaled',rows.reduce((m,r)=>Math.max(m,Math.abs(r.min*r.s+r.b),Math.abs(r.max*r.s+r.b)),0),
      'zero%',Math.round(100*rows.reduce((m,r)=>m+r.w.filter(a=>a===0).length,0)/(rows.length*rows[0].w.length)));
  }
  for(const [o,seeds] of queue.entries()) {
    const m=select(themeId(o),seeds[o]);
    const p=forward(m);
    assert.deepEqual(p.pixels,reference(m.bytes,m.theme,m.seed));
  }
  console.log('60/60 exact');
}
