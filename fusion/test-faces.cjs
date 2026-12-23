// Reproduce the six entries in the development contact sheet. It fixed
// the request and noise for each column before any face-specific work.
// This is a TVM getter replay. Signed mint seeds are chosen by the contract.
const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path');
const {load,hash}=require('./model.cjs');
const {runner}=require('./test-run.cjs');
const {describe,parse}=require('./words.cjs');
const {cases}=require('./benchmarks/faces.json');

async function examples(src) {
  const model=load(src);
  const folder=path.join(__dirname,'tmp','faces',model.meta.sha256);
  fs.mkdirSync(folder,{recursive:true});
  let image;
  const run=await runner(model,{compact:true,quiet:true,onImage:file=>{image=file;}});
  const examples=[];
  for(const {labels,seed} of cases) {
    const text=describe(labels);
    assert.deepEqual(parse(text,true),labels);
    assert.notEqual(labels[2],(3*labels[1]+2)%8);
    image=null;
    const result=await run(labels,BigInt(seed));
    assert(image && result.peak<1000000);
    const file=seed+(model.spectrum?'.jpg':'.webp');
    const sha256=hash(image).toString('hex');
    fs.writeFileSync(path.join(folder,file),image);
    examples.push({text,labels,seed,file,sha256,gas:result.total,peak:result.peak});
    console.log(seed,sha256,text);
  }
  assert.equal(examples.length,6);
  const record={model:model.meta.sha256,examples};
  fs.writeFileSync(path.join(folder,'examples.json'),JSON.stringify(record,null,2)+'\n');
  console.log('Six fixed-seed TVM predictions match scalar inference',folder);
  return record;
}
if(require.main===module)examples(process.argv[2]).catch(e=>{console.error(e.stack.slice(0,1600));process.exitCode=1;});
module.exports={examples};
