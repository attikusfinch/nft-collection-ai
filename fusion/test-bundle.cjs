const assert=require('node:assert/strict');
const {build}=require('./build.cjs');
const {pack,decode}=require('./bundle.cjs');
const {hash}=require('./model.cjs');
const {LOCAL_ADMIN}=require('../turbo/vm.cjs');
async function test(src) {
  const m=await build(LOCAL_ADMIN,src);
  const {manifest,bytes}=pack(m);
  const r=decode(manifest,bytes);
  assert(r.to.equals(m.address));
  const bodies=r.groups.flat();
  assert.equal(bodies.length,m.uploads.length);
  for(const [i,c] of bodies.entries())assert(c.equals(m.uploads[i]));
  for(const changes of [
    {network:'-239'}, {owner:'0:'+'35'.repeat(32)}, {price:undefined,code:'00'.repeat(32)},
    {address:'0:'+'30'.repeat(32)}, {count:m.pages.length-1},{itemCode:'00'.repeat(32)},
    {batches:[1]}, {config:'00'.repeat(32)}, {ready:'00'.repeat(32)}, {offsets:[0]}
  ])assert.throws(()=>decode({...manifest,...changes},bytes));
  assert.throws(()=>decode(manifest,bytes.subarray(0,-1)));
  // Even a valid BOC with a recomputed outer file hash must match the
  // chain of page hashes committed by the deployed StateInit.
  const offsets=[0];
  const pieces=[...m.uploads].reverse().map(c=>c.toBoc());
  for(const p of pieces)offsets.push(offsets.at(-1)+p.length);
  const changed=Buffer.concat(pieces);
  assert.throws(()=>decode({...manifest,offsets,sha256:hash(changed).toString('hex')},changed),/Page commitment/);
  console.log('Offline bundle verified',manifest.count,'pages',manifest.batches.length,'batches',bytes.length,'bytes');
}
if(require.main===module)test(process.argv[2]).catch(e=>{console.error(e.stack.slice(0,1500));process.exitCode=1;});
module.exports={test};
