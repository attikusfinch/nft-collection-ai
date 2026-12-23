// Optional exchange of deployment space for gas. The grid of a word
// is a table of vectors. Pre-sum two small tables on the host, reading
// a single vector at inference. This is exact and contains no images,
// pair-specific learned parameters, or restrictions on token combinations.
const assert=require('node:assert/strict');
function combine(groups,limit) {
  assert(Number.isInteger(limit)&&limit>=0&&limit<=3);
  const pairs=Math.min(limit,Math.floor(groups.length/2));
  if(!pairs)return groups;
  const ordered=[...groups].sort((a,b)=>a.columns.length-b.columns.length);
  // For a fixed number of pairs, an optimal choice for additional
  // storage uses the smallest 2*p tables, pairing opposite extremes.
  const out=ordered.slice(2*pairs);
  for(let i=0;i<pairs;i++) {
    const a=ordered[2*pairs-1-i], b=ordered[i];
    const key='(('+a.key+')*'+b.columns.length+'+('+b.key+'))';
    const columns=[];
    for(const x of a.columns)for(const y of b.columns) {
      assert.equal(x.length,y.length);
      columns.push(x.map((v,j)=>v+y[j]));
    }
    assert(columns.length<=64);
    out.push({key,columns});
  }
  return out;
}
module.exports={combine};
