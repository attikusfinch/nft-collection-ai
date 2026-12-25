// Vectorize the spatial dimension. One lane per point on the coarse
// 4x4 lattice, not per pixel of a reference image. Code is compiled from
// the model, independently of both prompt and noise.
const assert = require('node:assert/strict');
const {Code} = require('../turbo/asm.cjs');
const {dot, termsFor, R16, pack, unpack} = require('../turbo/simd.cjs');
const {factor} = require('../turbo/factor.cjs');
const {weighted}=require('./factor.cjs');
const {split}=require('./coupled.cjs');
const seq = (n, fn) => Array.from({length:n}, (_,i) => fn(i));
const min = xs => Math.min(...xs), max = xs => Math.max(...xs);
const signs = 32768n*R16;
// Word columns of the six traits as [offset, count].
function wardrobeGroups(l) {
  let start=0;
  return [4*(l.coatCodes??1),12,8*(l.worldCodes??1),20,8,l.worldCodes>1?10:2].map(n=>[(start+=n)-n,n]);
}
function certify(l, intervals) {
  if(l.bank) {
    assert(!intervals,'choose a matrix before requesting per-row bounds');
    const proofs=l.bank.map(w=>certify({...l,bank:null,w}));
    return {low:min(proofs.map(p=>p.low)),high:max(proofs.map(p=>p.high)),
      minDot:min(proofs.map(p=>p.minDot)),maxDot:max(proofs.map(p=>p.maxDot))};
  }
  const stem = l.name === 'stem', n = l.rows, p = l.side*l.side;
  const groups=l.wardrobe?wardrobeGroups(l):[[0,4],[4,8],[12,8]];
  const width=5*(l.viewCodes??1);
  if(!l.wardrobe&&l.views)groups.push([20,width]);
  if(!l.wardrobe&&l.extra)groups.push([20+width,4],[24+width,3]);
  let low=Infinity, high=-Infinity, minDot=0, maxDot=0;
  for (let r=0; r<n; r++) {
    const k = l.k[r];
    let left=Infinity,right=-Infinity;
    assert((l.levels+1)*(1<<k) <= 32768, 'activation overflow');
    for (let a=0; a<(l.words?p:1); a++) {
      const start = l.input*(stem?r*p+a:r);
      const row = l.w.subarray(start, start+l.input);
      let lo=0, hi=0;
      for (const w of row) {
        if (w<0) lo += 63*w; else hi += 63*w;
      }
      assert(lo >= -65535 && hi <= 65535, 'TVM partial sum');
      minDot=Math.min(lo, minDot); maxDot=Math.max(hi, maxDot);
      if (l.words) {
        for (const [offset, count] of groups) {
          const vals=seq(count,j=>l.b[((offset+j)*n+r)*p+a]);
          lo += min(vals); hi += max(vals);
        }
      } else { lo += l.b[r]; hi += l.b[r]; }
      assert(lo>=0 && hi<=65535, 'packed lane carry');
      left=Math.min(left,lo-32768); right=Math.max(right,hi-32768);
    }
    if(intervals)intervals.push([left,right]);
    low=Math.min(low,left); high=Math.max(high,right);
  }
  return {low, high, minDot, maxDot};
}

// TVM charges PUSHINT with a variable payload for the 13-bit opcode,
// independently of the literal width. Keep the real byte count for BOCs.
class Program extends Code {
  int(value) {
    const before=this.bytes;
    super.int(value);
    const bytes=this.bytes-before;
    if(bytes>3)this.gas-=8*bytes-13;
    return this;
  }
}
function constants(levels,ks,flags=ks.map(()=>0)) {
  const out=new Map([['R',R16]]);
  for(const [i,k] of ks.entries()) {
    const kind=flags[i], limit=(levels+1)<<k;
    if(kind===3) {out.set('output',BigInt(levels)*R16);continue;}
    if(kind&12)out.set('cut'+k,BigInt(limit)*R16);
    else if(!(kind&2) && limit!==32768) {
      out.set('lo',32767n*R16);
      out.set(k,BigInt(32768-limit)*R16);
    }
  }
  out.set('sign',signs);
  out.set('max',BigInt(levels));
  return out;
}
// U = dot + B, where B includes a zero point of 32768 in each lane.
// Sign detects nonnegative sites. If the positive range is below 2T,
// bit T is the complete overflow test there. If U>=T in every lane,
// subtracting T from every site cannot borrow. Otherwise use the general
// 15-bit comparison. Negative sites are masked in all three paths.
function normalize(a, level, k, pos, range=0) {
  if(range===3) {
    if(k)a.shr(k);
    a.push(pos('output',1)).op('and');
    return;
  }
  const wide = !!(range&2) || (level+1)*(1<<k) === 32768;
  const mask = (depth,bit=15) => a.push(pos('max',depth)).put([0xa9,0xb4,bit-1]);
  a.push2(0,pos('sign',1)).op('and');
  mask(2);
  if (wide) {
    a.op('swap');
    if (k) a.shr(k);
    a.op('and');
  } else {
    if(range&8) {
      a.push2(1,pos('cut'+k,2)).op('and');
      mask(3,k+Math.log2(level+1));
    } else {
      if(range&4)a.push2(1,pos('cut'+k,2)).op('sub');
      else a.push2(1,pos('lo',2)).op('and').push(pos(k,3)).op('add');
      a.push(pos('sign',3)).op('and');
      mask(3);
    }
    a.op('rot');
    if (k) a.shr(k);
    a.op('or','and');
  }
}
function clampFlags(level,k,low,high) {
  const T=(level+1)<<k;
  assert(low>=-32768 && high<=32767 && T<=32768);
  if(high<T)return low>=0 ? 3:2;
  if(high<2*T)return 8;
  return low>=T-32768?4:0;
}
function rowsOf(l) {
  return seq(l.rows,j=>({w:l.w.subarray(j*l.input,(j+1)*l.input)}));
}
function order(l) {
  if (!l.shuffle) return seq(l.rows,i=>i);
  const n=(l.growth??2)**2, q=l.rows/n;
  return seq(l.rows,i=>n*(i%q)+Math.floor(i/q));
}
// A fixed permutation of the 4x4 coarse sites, used by the entire
// network. JPEG keeps the reversed column bits already in their final
// positions. A 256px scan word holds one row; a 128px word holds two.
function tile(i,layout) {
  if(layout==='columns')return [i%4,3-(i>>2)];
  if(layout==='paired')return [(i>>3)*2+(i&1),3-((i>>1)&3)];
  assert(!layout);
  return [i>>2,i%4];
}
function locations(s,phase,laneOrder) {
  const m=s/4;
  return seq(16,i=>{
    const [row,col]=tile(i,laneOrder);
    return (row*m+Math.floor(phase/m))*s+col*m+phase%m;
  });
}
function stemDot(a,l,r,phase,depth) {
  const sites=locations(l.side,phase,l.laneOrder);
  let have=0;
  for (let j=0;j<l.input;j++) {
    // A single signed integer defined by the polynomial sum(w_i 2^(16i)).
    // Individual negative coefficients can borrow across positions. The
    // proved final range ensures that every borrow is cancelled by B.
    let c=0n;
    for (let i=15;i>=0;i--) c=(c<<16n)+BigInt(l.w[(r*l.side*l.side+sites[i])*l.input+j]);
    if (!c) continue;
    a.push(depth+have-j).int(c).op('mul');
    if (have) a.op('add');
    have=1;
  }
  if (!have) a.int(0);
}
// Entry: [bias tuple if needed], then the activation tuple. Return one
// tuple, grouped by the target phase for an immediate pixel shuffle.
function compileOnce(l, options={}) {
  const first = options.first || 0, count = options.count || l.rows, phase = options.phase || 0;
  assert(first>=0 && count>0 && count<=255 && first+count<=l.rows);
  const selected = order(l).slice(first,first+count);
  const stem=l.name==='stem', d=l.input, a=new Program();
  // The word reader already returns all row biases in program order.
  // Untuple once under the inputs. Even the deep PICK encoding is
  // cheaper than a tuple lookup with a fresh integer index per row.
  const flat=l.words&&options.stackBias===true;
  // Two more stack layouts. "pin" slides completed outputs under the
  // clamp masks, so common constants are always in the 4-bit window.
  // "replace" overwrites each spent bias and keeps every input in place.
  const pin=options.layout==='pin', replace=options.layout==='replace';
  if(flat)a.op('swap').int(count).op('untuple').int(count).put([0x61]);
  a.int(d).op('untuple');
  const direct=options.direct??true;
  const ranges=options.intervals??[];
  if(!ranges.length)certify(l,ranges);
  const flags=selected.map(j=>options.bounds===false?0:clampFlags(l.levels,l.k[j],...ranges[j]));
  const cs=constants(l.levels,selected.map(j=>l.k[j]),flags);
  if(l.words||direct)cs.delete('R');
  const chunk=options.chunk||count;
  const extra=Math.ceil(count/chunk)-1;
  if(replace&&(!flat||extra))return null;
  if(pin&&(cs.size>15||extra&&chunk>16))return null;
  const share=options.coupled!==false && first===0 && count===l.rows ? split(l):null;
  const terms=share?share.rows.length:0;
  const maxDefs=Math.min(244-d,Math.max(0,254-d-chunk-extra-cs.size-terms));
  const source=rowsOf(l);
  const matrix={name:l.name,d,rows:share?share.rows:selected.map(j=>source[j])};
  const limit=Math.min(maxDefs,options.pairs??192);
  const key=[limit,options.ratio].join('/');
  const f=options.factors?.get(key)??(stem ? {defs:[]} : options.ratio ? weighted(matrix,limit,options.ratio)
    : factor(matrix,{maxPairs:limit,threshold:options.threshold??2}));
  options.factors?.set(key,f);
  for (const [i,v] of f.defs.entries()) {
    const j=d+i-1;
    if(!v.p || v.p===1) a.push2(j-v.a,j-v.b);
    else a.push(j-v.a).mul(v.p).push(j-v.b+1);
    a.mul(Math.abs(v.q??1)).op(v.sign>0?'add':'sub');
  }
  const sharedBase=d+f.defs.length;
  if(share) for(let i=0;i<terms;i++)
    dot(a,termsFor(f.rows[i]),sharedBase-1+i);
  for (const v of cs.values()) a.int(v);
  const base=sharedBase+terms+cs.size;
  if(replace&&base+count>255)return null;
  const ix=[...cs.keys()].reverse();
  for (const [t,j] of selected.entries()) {
    const pending=replace?0:Math.floor(t/chunk)+(t%chunk);
    const depth=base-1+pending;
    const pos=(key,extra)=>ix.indexOf(key)+(pin?0:pending)+extra;
    if (stem) stemDot(a,l,j,phase,depth);
    else if(share) {
      const [y,c]=share.refs[j];
      a.push2(depth-sharedBase-y,depth-sharedBase-c).op('add');
    } else dot(a,termsFor(f.rows[t]),depth);
    if(flat) {
      a.push(depth+count+1-t).op('add');
    } else if (l.words) {
      a.push(depth+2).int(t).put([0x6f,0x81]).op('add'); // INDEXVAR
    } else if(direct) {
      a.int(BigInt(l.b[j])*R16).op('add');
    } else {
      a.push(pos('R',1)).int(l.b[j]).op('mul','add');
    }
    normalize(a,l.levels,l.k[j],pos,flags[t]);
    if(replace)a.put([0x57,base+count-t]); // POP s(i)
    const tuck=()=>a.put([0x55,(cs.size-1)<<4]); // ROLLREV
    if(pin)tuck();
    // Compact completed groups into temporary tuples. This allows more
    // common subexpressions to stay in the short register address space.
    if(extra && (t%chunk===chunk-1 || t+1===count)) {
      const n=1+t%chunk;
      if(pin)a.put([0x55,((n-1)<<4)+(cs.size-1)]);
      a.int(n).op('tuple');
      if(pin)tuck();
    }
  }
  if(pin)a.put([0x5f,cs.size]); // BLKDROP
  if(replace)a.int(base).op('dropx');
  if(extra) for(let i=0;i<=extra;i++) {
    const slot=extra-i+chunk*i;
    if(slot) a.int(slot).put([0x61]);
    a.int(Math.min(count-i*chunk,chunk)).op('untuple');
  }
  a.int(count).op('tuple');
  if(!replace)a.keep(base+(flat?count:Number(l.words))-(pin?cs.size:0));
  const chunks=[];
  for(let i=0;i<a.parts.length;i+=400) {
    const piece=new Code();
    piece.parts=a.parts.slice(i,i+400);
    chunks.push(piece.finish());
  }
  return {code:a.finish(), chunks, terms, layout:options.layout, estimate:a.gas+d+count+(flat?count:0)+(extra?3*count:0), chunk, cells:a.parts.length,
          bytes:a.bytes, defs:f.defs.length, phase, selected};
}
function compile(l,options={}) {
  if(l.bank) {
    const one=w=>compile({...l,bank:null,w},options);
    if(options.branch!==undefined){
      assert(l.bank[options.branch]);
      return one(l.bank[options.branch]);
    }
    const variants=l.bank.map(one);
    for(const p of variants)assert.deepEqual(p.selected,variants[0].selected);
    // A schedule may only assume a cache discount common to all paths.
    return {route:l.route,variants,selected:variants[0].selected,phase:variants[0].phase,
      cells:min(variants.map(p=>p.cells)),estimate:max(variants.map(p=>p.estimate))};
  }
  if(options.chunk!==undefined || (l.name==='stem'&&!options.registers))return compileOnce(l,options);
  const n=options.count||l.rows;
  const intervals=[];
  certify(l,intervals);
  const stem=l.name==='stem';
  const chunks=stem?[n]:[n,...[8,16,32].filter(k=>k<n)];
  const ratios=stem?[0]:options.ratio!==undefined?[options.ratio]:[0,5,7];
  const layouts=options.registers?[undefined,'pin','replace']:[undefined];
  const factors=new Map();
  const candidates=[];
  // A weighted decomposition is useful only for some weight distributions.
  // Compare complete programs, including the cost of temporary tuples.
  for(const ratio of ratios)for(const chunk of chunks)for(const layout of layouts) {
    if(chunk===n && n+l.input>241)continue;
    const p=compileOnce(l,{...options,chunk,ratio,intervals,layout,factors});
    if(!p)continue;
    p.ratio=ratio;
    candidates.push(p);
  }
  assert(candidates.length);
  return candidates.sort((a,b)=>a.estimate-b.estimate||a.bytes-b.bytes)[0];
}
function plane(x,s,d,p=0,first=0,count=d,laneOrder=false) {
  const sites=locations(s,p,laneOrder);
  return seq(count,i=>pack(sites.map(r=>x[r*d+first+i])));
}
function embedding(l, rows, phase, token) {
  const s=l.side,sites=locations(s,phase,l.laneOrder);
  return rows.map(j=>pack(sites.map(r=>l.b[(token*l.rows+j)*s*s+r])));
}
module.exports={wardrobeGroups,tile,certify,compile,plane,embedding,order,seq,normalize,constants,clampFlags};
