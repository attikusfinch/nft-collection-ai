'use strict';
const assert=require('node:assert/strict');
const {external,beginCell,Cell}=require('@ton/core');
const {context,build,check,coin,gas,dump,fail,forwarding}=require('./sandbox.cjs');
async function upload(b) {
  const c=await context(b,{deploy:false});
  const funds=coin('15');
  const deployment=check(await c.send(Cell.EMPTY,funds,b.owner,{stateInit:b.init,bounce:false}));
  const start=await c.balance();
  assert((await c.state()).equals(b.init.data));
  const forward=await forwarding(deployment.inMessage);
  const submit=body=>c.one(external({to:c.to,body}));
  const wrong=beginCell().storeUint(0x55504c44,32).storeUint(0,256).storeRef(Cell.EMPTY).endCell();
  const low=await context(b,{data:b.init.data,funds:coin('1')});
  const lowBefore=await low.balance();
  await assert.rejects(low.one(external({to:low.to,body:b.uploads[0]})),e=>e.exitCode===402);
  assert.equal(await low.balance(),lowBefore);
  assert((await low.state()).equals(b.init.data));
  async function reject(body) {
    const before=await c.balance(),state=await c.state();
    await assert.rejects(submit(body),e=>e.exitCode===403||/not accepted|exit_code=403|exit code: 403/.test(e.message));
    assert.equal(before,await c.balance());assert(state.equals(await c.state()));
  }
  await reject(wrong);
  await reject(b.uploads[1]);
  const trace=[];
  for(const [i,page] of b.uploads.entries()) {
    const t=check(await submit(page));
    trace.push(gas(t));
    if(i===0){await reject(page);await reject(b.uploads[2]);}
    if(i%25===0)console.log('uploaded',i+1,trace.at(-1));
  }
  assert((await c.state()).equals(b.ready));
  await reject(b.uploads.at(-1));
  assert.equal(await c.amount('get_upload_count'),BigInt(b.pages.length));
  const end=await c.balance();
  const result={pages:trace.length,deployGas:gas(deployment),deploy:funds-start,forward,upload:start-end,
    total:funds-end+forward,peakGas:Math.max(...trace),stored:await c.cells(),sealed:true,lowBalanceRefused:true};
  dump('upload',result);console.log(result);
}
if(require.main===module)build(process.argv[2]).then(upload).catch(fail);
module.exports={upload};
