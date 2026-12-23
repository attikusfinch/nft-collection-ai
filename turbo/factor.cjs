// Offline common-subexpression elimination for constant matrices. Group
// equal or opposite coefficients. A temporary is one exact ADD or SUB of
// two earlier columns, never an approximation or a pruning threshold.
const assert=require('node:assert/strict');
const {repeat}=require('./weights.cjs');
function complexity(w) {
  const ks=new Set();
  let cost=0;
  for(const x of w)if(x!==0){cost+=44;ks.add(Math.abs(x));}
  return cost+44*ks.size;
}
function differential(layer,history) {
  const data=layer.rows.map((r,i)=>{
    let w=r.w,base=[],score=complexity(w);
    function predict(ids) {
      const subtract=Int16Array.from(r.w);
      for(const [id,sign] of ids){
        const before=layer.rows[id].w;
        for(let n=0;n<before.length;n++)subtract[n]-=sign*before[n];
      }
      const cost=complexity(subtract)+46+ids.length*44;
      if(cost<score) {
        let min=0,max=0;
        for(const x of subtract)if(x<0)min+=x*63;else max+=x*63;
        // The two neighboring dots are differenced first. The running
        // expression then equals the change from the last predictor.
        if(max<=65535 && min>=-65535 && subtract.every(v=>v>=-127&&v<=127)){
          w=subtract;base=ids;score=cost;
        }
      }
    }
    for(let j=i-1;j>=Math.max(0,i-history);j--)predict([[j,1]]);
    if(layer.name==='pixel' && history>=9 && i>=9 && (i&7)){
      const left=i-1,above=i-8,corner=i-9;
      const bound=(u,v)=>{
        let low=0,high=0;
        const x=layer.rows[u].w,y=layer.rows[v].w;
        for(let j=0;j<x.length;j++){
          const a=(x[j]-y[j])*63;
          if(a>0)high+=a;else low+=a;
        }
        return low>=-65535&&high<=65535;
      };
      if(bound(above,corner)&&bound(i,left))predict([[above,1],[corner,-1],[left,1]]);
    }
    return {w,base,save:false};
  });
  for(const {base} of data)for(const [id] of base)data[id].save=true;
  return data;
}

function factor(layer,{history=0,maxPairs=0,threshold=3}={}) {
  const {d}=layer, defs=[];
  const data=differential(layer,history);
  const rows=data.map(({w})=>{
    const m=new Map();
    for(let i=0;i<d;i++)if(w[i])m.set(i,w[i]);
    return m;
  });
  // Each index fits one byte. Normalize the sign of the first term.
  const freq=new Int16Array(2*256*256);
  const key=(i,j,neg)=>2*((i<<8)+j)+neg;
  if(maxPairs)for(const row of rows) {
    const bucket=new Map();
    for(const [j,w] of row){
      let group=bucket.get(Math.abs(w));
      if(!group)bucket.set(Math.abs(w),group=[]);
      for(const [i,v] of group)freq[key(i,j,Number(w!==v))]++;
      group.push([j,w]);
    }
  }
  // New columns always have a larger id. Maintain frequencies only for
  // the affected rows, instead of rebuilding all candidate pairs.
  for(let t=0;t<maxPairs;t++){
    let best=threshold-1,bin=-1;
    const id=d+t;
    for(let i=0;i<id;i++){
      const stop=(i<<9)+2*id;
      for(let p=(i<<9)+2*(i+1);p<stop;p++){
        if(freq[p]>best){bin=p;best=freq[p];}
      }
    }
    if(bin===-1)break;
    const a=bin>>9,b=bin>>1&255,sign=bin&1?-1:1;
    let count=0;
    for(const row of rows){
      const u=row.get(a),v=row.get(b);
      if(!u||u!==v*sign)continue;
      count++;
      row.delete(a);row.delete(b);
      for(const [j,w] of row){
        if(Math.abs(w)!==Math.abs(u))continue;
        freq[key(Math.min(a,j),Math.max(a,j),Number(w!==u))]--;
        freq[key(Math.min(b,j),Math.max(b,j),Number(w!==v))]--;
        freq[key(j,id,Number(w!==u))]++;
      }
      row.set(id,u);
    }
    assert.equal(count,best);
    freq[bin]=0;
    defs.push({a,b,sign,count});
  }
  // Exact symbolic reconstruction proves equality over all input vectors.
  for(let k=0;k<rows.length;k++){
    const col=new Int32Array(d+defs.length);
    for(const [i,w] of rows[k])col[i]=w;
    for(let j=defs.length-1;j>=0;j--){
      const {a,b,sign}=defs[j];
      col[a]+=col[j+d];
      col[b]+=sign*col[j+d];
    }
    const {base}=data[k];
    for(let i=0;i<d;i++) {
      const val=col[i]+base.reduce((s,[j,sign])=>s+sign*layer.rows[j].w[i],0);
      assert.equal(val,layer.rows[k].w[i]);
    }
    data[k].w=Int8Array.from(repeat(d+defs.length,i=>rows[k].get(i)||0));
  }
  return {defs,rows:data,history};
}
module.exports={factor,differential};
