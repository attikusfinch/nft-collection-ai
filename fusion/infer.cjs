// Deliberately scalar, portable reference. This file also runs in the
// standalone demo. It shares neither the compiler nor its packed arithmetic.
'use strict';
const check = (ok, what) => { if (!ok) throw Error('Fusion: ' + what); };
const wardrobeSizes = [4,12,8,5,8,2];
const sizes = [4, 8, 8, 5, 4, 3];
function readModel(bytes) {
  const buf = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const utf8 = x => new TextDecoder().decode(x);
  let p = 0;
  function part(n) {
    check(Number.isSafeInteger(n) && n >= 0 && p + n <= bytes.length, 'short model');
    const chunk = bytes.subarray(p, p + n);
    p += n;
    return chunk;
  }
  const version=utf8(part(4));
  check(['SCF1','SCF2','SCF3','SCF4','SCF5','SCF6','SCF7'].includes(version), 'model signature');
  const wardrobe=version==='SCF6'||version==='SCF7';
  // SCF7 keeps four cats behind each coat and four variants of each world.
  // Two latent signs pick one of the cats, two more pick the background.
  // Its style columns are separate for each of the five views.
  const coatCodes=version==='SCF7'?4:1,worldCodes=coatCodes;
  const viewCodes=wardrobe||version==='SCF5'?4:1;
  const extra=version==='SCF3'||version==='SCF4'||viewCodes>1, views=version!=='SCF1';
  const len = buf.getUint32(p, true);
  p += 4;
  const layers = JSON.parse(utf8(part(len)));
  const lut = part(256);
  check(lut.every(v => v <= 63), 'noise domain');
  check(Array.isArray(layers) && layers.length >= 4 && layers.length <= 7, 'depth');
  let d, s, spectrum=null;
  for (const [i, layer] of layers.entries()) {
    const stem = i === 0, last = i === layers.length - 1;
    if (stem) {
      d = layer.input;
      s = layer.side;
      check(d > 0 && d <= 32 && (s === 4 || s === 8), 'latent dimensions');
      check(viewCodes===1||d>=2, 'view code dimensions');
      check(coatCodes===1||d>=6, 'hidden code dimensions');
    }
    const {input, rows, side, words, shift, shuffle, levels} = layer;
    check(layer.name === (stem ? 'stem' : 'block' + (i - 1)), 'layer order');
    check(side === s && input === d && rows > 0 && rows <= 512, 'layer shape');
    check(!stem || (words && !shuffle && !shift), 'stem');
    check(shift === 0 || (shift >= 4 && Number.isInteger(shift)), 'shift');
    if (layer.spectrum) {
      spectrum=layer.spectrum;
      const native=Array.isArray(spectrum)&&spectrum.length===3&&spectrum[2]===256&&s===32&&rows<=48;
      check(last && !shuffle && Array.isArray(spectrum) && (native||s===16&&spectrum.length===2) &&
        spectrum.slice(0,2).every(v=>Number.isInteger(v)&&v>0&&v<=64) && rows===spectrum[0]+2*spectrum[1], 'spectral projection');
    }
    check(levels === (spectrum ? 127 : last ? 255 : 63), 'activation');
    if(layer.narrow) {
      const {shift,units,anchor}=layer.narrow;
      const adaptive=Array.isArray(units)&&units.length===rows&&shift===undefined&&
        units.every(v=>Number.isInteger(v)&&v>=1&&v<=256);
      const uniform=units===undefined&&Number.isInteger(shift)&&shift>=1&&shift<=8;
      check(words&&extra&&(adaptive||uniform)&&
        Number.isInteger(anchor)&&anchor>=0&&anchor<sizes.length,'packed word layout');
    }
    layer.wardrobe = wardrobe;
    layer.views = views;
    layer.extra = extra;
    layer.viewCodes = viewCodes;
    layer.coatCodes = coatCodes;
    layer.worldCodes = worldCodes;
    layer.k = part(rows);
    check(layer.k.every(v => v <= (spectrum ? 8 : last ? 7 : 9)), 'exponents');
    const matrix = () => {
      const weights = part(rows * d * (stem ? s*s : 1));
      return new Int8Array(weights.buffer, weights.byteOffset, weights.byteLength);
    };
    if (layer.route !== undefined) {
      const i = layer.route;
      check(version==='SCF4' && !stem && !last && words &&
        Number.isInteger(i) && i>=0 && i<sizes.length, 'routing attribute');
      layer.bank = Array.from({length:sizes[i]}, matrix);
      layer.w = layer.bank[0];
    } else {
      layer.w = matrix();
    }
    const columns=wardrobe?version==='SCF7'?98:54:extra?27+viewCodes*5:views?25:20;
    layer.b = new Uint16Array((words ? columns*s*s : 1)*rows);
    const start = p;
    part(layer.b.length * 2);
    for (let j = 0; j < layer.b.length; j++) layer.b[j] = buf.getUint16(start + 2*j, true);
    const growth=layer.growth??2;
    check(growth===2||(last&&shuffle&&growth===4&&s===32&&rows===48),'upsampling factor');
    d = rows / (shuffle ? growth*growth : 1);
    check(Number.isInteger(d), 'pixel shuffle');
    if (shuffle) s *= growth;
  }
  check(p === bytes.length && (spectrum ? s*8===(spectrum[2]??128) : d === 3 && (s === 64 || s === 128)), 'output shape');
  if(spectrum)for(const l of layers)l.laneOrder=s===32?'columns':'paired';
  return {layers, lut, size: spectrum?s*8:s, spectrum, dim: layers[0].input, views, extra, viewCodes, coatCodes, worldCodes, wardrobe};
}
function viewCode(model,noise) {
  return model.viewCodes===4?Number(noise[0]>=32)+2*Number(noise[1]>=32):0;
}
function coatCode(model,noise) {
  return model.coatCodes===4?Number(noise[2]>=32)+2*Number(noise[3]>=32):0;
}
function worldCode(model,noise) {
  return model.worldCodes===4?Number(noise[4]>=32)+2*Number(noise[5]>=32):0;
}
function tags(y,viewCodes=1,code=0,wardrobe=false,coatCodes=1,coat=0,worldCodes=1,scene=0) {
  const limits=wardrobe?wardrobeSizes:sizes;
  check([3,4,6].includes(y.length) && y.every((v,i)=>Number.isInteger(v) && v>=0 && v<limits[i]), 'prompt');
  check(Number.isInteger(code)&&code>=0&&code<viewCodes, 'view code');
  const more=4*(coatCodes-1),wide=more+8*(worldCodes-1);
  const offsets=wardrobe?[0,4+more,16+more,24+wide,44+wide,52+wide]:[0,4,12,20,20+5*viewCodes,24+5*viewCodes];
  return Array.from(y, (v,i)=>offsets[i]+(i===3?v*viewCodes+code:i===0?v*coatCodes+coat:i===2?v*worldCodes+scene:i===5&&worldCodes>1?v*5+y[3]:v));
}
// Local inference only. Store live taps contiguously once per immutable
// weight matrix. The stem has separate filters per spatial site and is
// dense. The other layers reuse the same sparse row at every position.
const cache=new WeakMap();
function filters(w,d,n) {
  let data=cache.get(w);
  if(data)return data;
  const start=new Uint32Array(n+1),indices=new Uint16Array(w.length),coeff=new Int8Array(w.length);
  let t=0;
  for(let j=0;j<n;j++) {
    for(let i=0;i<d;i++){
      const weight=w[j*d+i];
      if(weight!==0){indices[t]=i; coeff[t++]=weight;}
    }
    start[j+1]=t;
  }
  data={start,indices,coeff};
  cache.set(w,data);
  return data;
}
function runLayer(layer, x, y, code=0, variant=0, scene=0) {
  const {input:d, rows:n, side:s, words, shift, shuffle, levels, k, b} = layer;
  const stem = layer.name === 'stem';
  const growth=layer.growth??2;
  const t = shuffle ? s*growth : s, a = shuffle ? n/(growth*growth) : n;
  const out = new Uint8Array(t*t*a);
  const [coat, gear, world, view, neck, style] = tags(y,layer.viewCodes,code,layer.wardrobe,layer.coatCodes,variant,layer.worldCodes,scene), grid = n*s*s;
  check(y.length===(layer.extra?6:layer.views?4:3), 'wrong number of factors');
  const w = layer.bank ? layer.bank[y[layer.route]] : layer.w;
  const {start,indices,coeff} = stem ? {} : filters(w,d,n);
  const v = new Int32Array(d);
  const move = shift && Math.floor(d/shift);
  for (let p=0; p<s*s; p++) {
    const r=Math.floor(p/s), c=p%s;
    for (let i=0; i<d; i++) {
      const site = i<move ? (c ? p-1 : -1) : i<2*move ? (c+1<s ? p+1 : -1) :
        i<3*move ? (r ? p-s : -1) : i<4*move ? (r+1<s ? p+s : -1) : p;
      v[i] = stem ? x[i] : site<0 ? 0 : x[site*d+i];
    }
    for (let j=0; j<n; j++) {
      const at = j*s*s+p;
      let sum = (words ? b[grid*coat+at]+b[grid*gear+at]+b[grid*world+at]+
        (layer.views?b[grid*view+at]:0)+(layer.extra?b[grid*neck+at]+b[grid*style+at]:0) : b[j])-32768;
      if(stem) {
        const addr = d*at;
        for(let i=0;i<d;i++)sum+=v[i]*w[addr+i];
      } else {
        const end=start[j+1];
        for(let i=start[j];i<end;i++)sum+=v[indices[i]]*coeff[i];
      }
      check(sum >= -32768 && sum <= 32767, 'lane bound');
      const dest = !shuffle ? p*a+j : growth===4 ?
        ((r*4+(j>>2&3))*t+c*4+(j&3))*a+(j>>4) :
        ((r*2+(j>>1&1))*t+c*2+(j&1))*a+(j>>2);
      const z=sum >> k[j];
      out[dest] = z<0?0:z>levels?levels:z;
    }
  }
  return out;
}
function infer(model, y, noise, visit=null) {
  check(noise.length === model.dim && noise.every(v => Number.isInteger(v) && v >= 0 && v <= 63), 'noise');
  let t = noise;
  const code=viewCode(model,noise),variant=coatCode(model,noise),scene=worldCode(model,noise);
  for (const layer of model.layers) {
    t = runLayer(layer, t, y, code, variant, scene);
    if (visit) visit(layer, t);
  }
  return t;
}
function quantiles(model, digest) {
  check(digest.length === 32, 'seed expansion');
  return Uint8Array.from(digest.slice(0, model.dim), i => model.lut[i]);
}
if (typeof module !== 'undefined') module.exports = {readModel, tags, viewCode, coatCode, worldCode, infer, runLayer, quantiles};
