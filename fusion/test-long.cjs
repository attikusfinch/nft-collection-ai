// Run a complete purchase, including wallet fees, at the actual prompt
// limit. The parser-only cost does not include storing an additional order.
const assert=require('node:assert/strict');
const path=require('node:path'),fs=require('node:fs');
const {toNano}=require('@ton/core');
const {catalog}=require('./words.cjs');
const {requests}=require('./check-images.cjs');
const {setup,mint}=require('./mint.cjs');
async function test(src) {
  const ctx=await setup(src);
  try {
    assert(ctx.model.model.extra);
    const {wardrobe}=ctx.model.model;
    const {describe}=catalog(wardrobe);
    const longest={en:'',ru:''};
    for(const held of [false,true])for(const y of requests(held,true,wardrobe)) {
      for(const lang of ['ru','en']) {
        const t=describe(y,lang);
        if(Buffer.byteLength(t)>Buffer.byteLength(longest[lang]))longest[lang]=t;
      }
    }
    const samples=['A '.repeat(17)+' '.repeat(73)+'CROWN',longest.en,longest.ru];
    const outputs=[];
    for(const [i,t] of samples.entries()) {
      const text=t+' '.repeat(112-Buffer.byteLength(t));
      assert.equal(Buffer.byteLength(text),112);
      const {result}=await mint(ctx,text,i);
      assert.equal(result.wallet,'W5R1');
      assert(toNano(result.spent)<toNano('1'));
      outputs.push({text:t,bytes:112,words:t.trim().split(/\s+/).length,labels:result.labels,
        gas:result.gas,peak:result.peak,first:result.profile[0],spent:result.spent,fees:result.fees});
    }
    const report={model:ctx.model.model.meta.sha256,code:ctx.model.init.code.hash().toString('hex'),outputs};
    const dir=src?path.dirname(src):path.join(__dirname,'tmp');
    fs.mkdirSync(dir,{recursive:true});
    fs.writeFileSync(path.join(dir,'long.json'),JSON.stringify(report,null,2)+'\n');
    console.log(outputs);
  } finally {ctx.user.dispose();}
}
if(require.main===module)test(process.argv[2]).catch(e=>{console.error(e.stack.slice(0,1600));process.exitCode=1;});
module.exports={test};
