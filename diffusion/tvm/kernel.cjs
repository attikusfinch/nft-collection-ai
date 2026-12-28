'use strict';
const {compile}=require('../../fusion/kernel.cjs');

// Compare complete bytecode costs. A cell used in a later phase of the
// same transaction receives a cache discount. This heuristic only selects
// programs. The final schedule is always tested on the actual TVM.
function select(layer,base,tune) {
  const count=base.count;
  if(!tune)return compile(layer,{...base,chunk:Math.min(count,16)});
  const discount={L1:36,MID:0,L2:36,L3:36,UP1:0,UP2:46,RGB:65}[layer.name];
  const factors=new Map(),ratios=layer.w.includes(-128)?[0]:[0,5,7];
  const sizes=new Set([Math.min(count,16),Math.min(count,8),Math.min(count,32),count]);
  let best;
  for(const ratio of ratios)for(const chunk of sizes) {
    if(chunk===count&&count+layer.input>241&&count>16)continue;
    for(const layout of [undefined,'pin','replace']) {
      const p=compile(layer,{...base,chunk,layout,ratio,factors});
      if(!p)continue;
      const score=p.estimate-discount*p.cells;
      if(!best||score<best.score)best={...p,ratio,score};
    }
  }
  return best;
}
module.exports={select};
