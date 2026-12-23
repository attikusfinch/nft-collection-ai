// Local serialization and failure tests. Do not read keys or contact an RPC.
const assert=require('node:assert/strict');
const {createHash}=require('node:crypto');
const {toNano,Address}=require('@ton/core');
const {pack,decode}=require('./bundle.cjs');
const {options}=require('./options.cjs');
const {build}=require('./model.cjs');
const {LOCAL_ADMIN}=require('./vm.cjs');
async function run(){
  for(const args of ['--open --student','--edition --free-seeds','--on-read --portable',
    '--jpeg32 --jpeg','--jpeg32 --delta','--jpeg32 --webp','--jpeg32 --edition','--jpeg32 --open','--jpeg32 --checksums',
    '--jpeg --open','--jpeg --edition','--jpeg --webp','--jpeg --gif','--jpeg --checksums','--jpeg --delta','--jpeg --student','--jpeg --separate',
    '--gif --open','--webp --gif','--delta --student','--delta --open','--delta --gif','--delta --edition','--webp --edition','--webp --separate','--webp --checksums','--gif --checksums','--gif --separate','--portable --free-seeds']){
    assert.throws(()=>options(args.split(' ')));
  }
  const opts=options([]);
  await assert.rejects(build(new Address(0,Buffer.alloc(32)),opts),/Missing admin/);
  await assert.rejects(build(new Address(-1,LOCAL_ADMIN.hash),opts),/Missing admin/);
  await assert.rejects(build(LOCAL_ADMIN,{...opts,budget:{item:toNano('0.01')}}),/Insufficient/);
  await assert.rejects(build(LOCAL_ADMIN,{...opts,budget:{price:toNano('0.02')}}));
  const model=await build(LOCAL_ADMIN,opts);
  assert.throws(()=>pack(model,'-239'),/Fixture/);
  assert.throws(()=>pack({...model,subset:[0]}),/complete Studio/);
  const {manifest,bytes}=pack(model);
  const restored=decode(manifest,bytes);
  assert(restored.to.equals(model.address));
  assert.equal(restored.pages.length,129);
  for(const [i,p] of restored.pages.entries())assert(p.body.equals(model.uploads[i]));
  const changes={address:'wrong',variant:'wrong',owner:'wrong',price:'0.19',config:'missing',count:0,
    deploy:'0.1',perPage:'1',sha256:'wrong',ready:'wrong',code:'wrong',itemCode:'wrong',network:'-1'};
  for(const [key,value] of Object.entries(changes))assert.throws(()=>decode({...manifest,[key]:value},bytes),key);
  const truncated=bytes.subarray(0,-1);
  assert.throws(()=>decode(manifest,truncated));
  const i=manifest.offsets[1],j=manifest.offsets[2];
  assert.equal(i,j-i);
  const swapped=Buffer.concat([bytes.subarray(i,j),bytes.subarray(0,i),bytes.subarray(j)]);
  const sha256=createHash('sha256').update(swapped).digest('hex');
  assert.throws(()=>decode({...manifest,sha256},swapped),/Wrong upload chain/);
  console.log('Verified',restored.pages.length,'unsigned messages, shuffled pages and invalid bundle fields');
}
if(require.main===module)run().catch(e=>{console.error(e.stack.slice(0,1500));process.exitCode=1;});
module.exports={run};
