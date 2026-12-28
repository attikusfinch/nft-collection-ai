'use strict';
// Compare actual cell DAGs. Counting the complete dictionary handles
// shared subtrees, code continuations and page-key overhead.
const fs=require('node:fs'),path=require('node:path');
const assert=require('node:assert/strict');
const {beginCell}=require('@ton/core');
const {stats,dictionary}=require('../../turbo/model.cjs');
const {readModel}=require('./infer.js');
const {generate}=require('./flow-random.cjs');
const {plan}=require('./compiler.cjs');
const {presets}=require('./test-flow.cjs');

function measure(model,compact) {
  const p=plan(model,{compact});
  const data=beginCell().storeDict(dictionary(p.pages)).endCell();
  const banks={};
  for(const [name,v] of Object.entries(p.routes)) {
    const cells=ids=>stats(...Array.from(ids,k=>p.pages[k])).cells;
    const words=v.initial.flatMap(s=>[...s]),base=v.phases.flatMap(s=>[...s]);
    const matrices=v.matrices.map(x=>x.id);
    banks[name]={matrices:matrices.length,dots:cells(matrices),shared:cells(v.common),
      programs:cells([...matrices,...v.common]),packedWords:cells(words),anchorAndPosition:cells(base)};
  }
  return {modelCells:stats(data).cells,banks};
}
const results={};
for(const [name,opts] of Object.entries(presets)) {
  const model=readModel(generate(opts));
  const inline=measure(model,false),split=measure(model,true);
  const saved=inline.modelCells-split.modelCells;
  assert(saved>0);
  results[name]={inline,split,saved};
  console.log(name,inline.modelCells,split.modelCells,saved);
}
fs.writeFileSync(path.join(__dirname,'flow-storage.json'),JSON.stringify(results,null,2)+'\n');
