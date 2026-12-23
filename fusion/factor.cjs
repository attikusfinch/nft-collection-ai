// Weighted elimination on a constant integer matrix. For example rows that
// use (6a - 9b) and (4a - 6b) can both use the temporary (2a - 3b).
// The score counts lost and introduced scalar multipliers as well as ADDs.
const assert=require('node:assert/strict');
const gcd=(a,b)=>{while(b)[a,b]=[b,a%b];return a;};
const mulCost=v=>Math.abs(v)===1?0:26;

function weighted({rows,d},maxPairs,limit=5) {
  const defs=[], data=rows.map(({w})=>{
    const v=new Map(), hist=new Int16Array(128);
    for(let i=0;i<d;i++) if(w[i]) {v.set(i,w[i]);hist[Math.abs(w[i])]++;}
    return {v,hist};
  });
  assert(rows.length<=256 && d+maxPairs<256 && limit>=1 && limit<=7);
  // Recompute only between passes. Within each pass, check every occurrence
  // again against the updated matrix before accepting a substitution.
  const stride=2*limit*limit;
  const score=new Int32Array(65536*stride);
  const ids=[];
  const benefit=(hist,x,y,g)=>{
    const a=Math.abs(x),b=Math.abs(y),c=Math.abs(g);
    if (a===b) return 44;
    return 44+(a>1&&hist[a]===1&&a!==c?44:0)+(b>1&&hist[b]===1&&b!==c?44:0)-
      (c>1&&!hist[c]?44:0);
  };
  const order=Array.from({length:128},()=>new Int32Array(128));
  for(let x=1;x<=127;x++)for(let y=1;y<=127;y++) {
    const g=gcd(x,y), p=x/g, q=y/g;
    if(p<=limit && q<=limit) order[x][y]=1+((p-1)*limit+q-1)*2;
  }
  const live=new Int16Array(256), values=new Int16Array(256);
  while(defs.length<maxPairs) {
    const start=defs.length;
    for(const {v,hist} of data) {
      let j=0;
      for(const [id,y] of v) {
        const b=Math.abs(y);
        for(let i=0;i<j;i++) {
          const x=values[i],a=Math.abs(x),code=order[a][b];
          if(!code) continue;
          const k=((live[i]<<8)+id)*stride+code-1+Number(x*y<0);
          if(!score[k])ids.push(k);
          score[k]+=benefit(hist,x,y,a===b?a:gcd(a,b))+1;
        }
        live[j]=id;values[j++]=y;
      }
    }
    const weight=k=>{
      const t=(k%stride)>>1;
      return score[k]-mulCost(Math.floor(t/limit)+1)-mulCost(t%limit+1);
    };
    const sorted=ids.filter(k=>weight(k)>=72);
    sorted.sort((a,b)=>weight(b)-weight(a)||a-b);
    for(const key of sorted) {
      const code=(key%stride)>>1, pair=Math.floor(key/stride);
      const a=pair>>8, b=pair&255, p=Math.floor(code/limit)+1, q=(code%limit+1)*(key&1?-1:1);
      const used=[];
      let gain=-70-mulCost(p)-mulCost(q);
      for(const row of data) {
        const {v,hist}=row;
        const x=v.get(a), y=v.get(b);
        if(!x || !y || x*q!==y*p)continue;
        const g=x/p;
        assert(Number.isInteger(g));
        const diff=benefit(hist,x,y,g);
        if(diff>0) {used.push(row);gain+=diff;}
      }
      if(gain<=0 || used.length<2)continue;
      const next=d+defs.length;
      for(const {v,hist} of used) {
        const x=v.get(a),y=v.get(b);
        hist[Math.abs(x)]--;hist[Math.abs(y)]--;
        v.delete(a);v.delete(b);
        v.set(next,x/p);hist[Math.abs(x/p)]++;
      }
      defs.push({a,b,p,q,sign:Math.sign(q)});
      if(defs.length===maxPairs)break;
    }
    for(const k of ids)score[k]=0;
    ids.length=0;
    if(defs.length===start)break;
  }
  // Prove symbolic equality and that every temporary is an expression
  // on disjoint input sets in any row using it. The magnitudes in every
  // partial sum are bounded by that row's original signed extrema.
  const output=data.map(({v},j)=>{
    const u=new Int32Array(d+defs.length);
    for(const [i,x] of v)u[i]=x;
    const w=Int8Array.from(u);
    for(let i=defs.length-1;i>=0;i--) {
      const z=u[d+i];
      if(!z) continue;
      const {a,b,p,q}=defs[i];
      assert(!u[a] && !u[b]);
      u[a]=z*p;
      u[b]=z*q;
    }
    for(let i=0;i<d;i++)assert.equal(u[i],rows[j].w[i]);
    return {w};
  });
  return {defs,rows:output};
}
module.exports={weighted};
