// Compile the existing web templates without writing any public artefacts.
const {Address,Cell}=require('@ton/core');
const {createHash}=require('node:crypto');
const assert=require('node:assert/strict');
const {prepare}=require('../web/prepare-admin.cjs');
const plan=require('../docs/admin-data/plan.json');
async function checkLegacy(){
  const {c,g}=await prepare(new Address(0,Buffer.alloc(32,1)));
  assert.equal(g.uploads.length,plan.count);
  const bytes=Buffer.concat(g.uploads.map(p=>p.toBoc()));
  assert.equal(createHash('sha256').update(bytes).digest('hex'),plan.sha256);
  const pub={generator:g.init.code,collection:c.code,item:c.data.refs[0],fixed:c.data.refs[1]};
  for(const [name,actual] of Object.entries(pub)) {
    const published=Cell.fromBase64(plan[name]);
    console.log(name,actual.hash().toString('hex'),published.equals(actual)?'identical':'changed');
    assert(actual.equals(published),name+' differs from existing Studio Cats template '+published.hash().toString('hex'));
  }
}
if(require.main===module)checkLegacy().catch(err=>{console.error(err.stack);process.exitCode=1;});
module.exports={checkLegacy};
