// Detect a factored 4x RGB projection from the integer weights alone.
// Check every equality and every partial-sum bound. Never approximate:
// an arbitrary 48-row matrix just uses the ordinary kernel.
const assert=require('node:assert/strict');
const block=p=>2*(p>>3)+((p&3)>>1);
function split(l) {
  if(l.growth!==4 || l.rows!==48 || l.words || !l.shuffle) return null;
  const rows=Array.from({length:28},()=>({w:new Int8Array(l.input)}));
  const pick=(j,i)=>l.w[j*l.input+i];
  for(let group=0;group<4;group++) {
    const p=(group>>1)*8+(group&1)*2;
    const points=[p,p+1,p+4,p+5];
    for(let i=0;i<l.input;i++) {
      const y=points.map(t=>pick(t,i));
      const offsets=[0,pick(16+p,i)-y[0],pick(32+p,i)-y[0]];
      for(let c=1;c<3;c++)for(let k=1;k<4;k++)
        if(pick(c*16+points[k],i)!==y[k]+offsets[c])return null;
      // Move a common constant between Y and C. Prefer the mode of
      // the seven values for the fewest nonzero factors. The median
      // breaks ties while minimizing the absolute sum.
      const all=[...y,...offsets.map(x=>-x)];
      let best=Infinity,weight=null;
      const lo=Math.max(...all)-127,hi=Math.min(...all)+127;
      if(lo>hi)return null;
      for(const x of all) {
        const v=Math.max(lo,Math.min(hi,x));
        const score=all.reduce((a,b)=>a+(v===b?0:1024+Math.abs(v-b)),0);
        if(score<best){weight=v;best=score;}
      }
      for(let k=0;k<4;k++)rows[points[k]].w[i]=y[k]-weight;
      for(let c=0;c<3;c++)rows[16+4*c+group].w[i]=offsets[c]+weight;
    }
  }
  const refs=Array.from({length:48},(_,j)=>{
    const a=j%16,b=16+4*Math.floor(j/16)+block(a);
    for(let i=0;i<l.input;i++)assert.equal(rows[a].w[i]+rows[b].w[i],pick(j,i));
    return [a,b];
  });
  // The expanded W is checked independently by certify(). Both signed
  // intermediate dot products must also fit the entire packed register.
  for(const {w} of rows) {
    let pos=0,neg=0;
    for(const v of w)if(v>0)pos+=v*63;else neg-=v*63;
    if(pos>65535||neg>65535)return null;
  }
  return {rows,refs};
}
module.exports={split};
