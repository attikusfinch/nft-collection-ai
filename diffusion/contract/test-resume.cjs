'use strict';
const assert=require('node:assert/strict');
const {Cell}=require('@ton/core');
const {createShardAccount,createEmptyShardAccount}=require('@ton/sandbox');
const {compileTolk}=require('../../turbo/vm.cjs');
const {context,build,check,out,gas,verify,tag,mint,retry,buyer,other,tariff,coin,dump,fail}=require('./sandbox.cjs');

async function interrupted(b) {
  const c=await context(b);
  const started=check(await c.send(mint(b.price,'silver wizard'),b.price));
  const trace=[],n=b.cal.cuts.length;
  let msg=out(started),last,paused;
  for(let k=0;k<n;k++) {
    // Drop exactly the queued STEP. Each restored checkpoint produces
    // only one segment before we interrupt the next self-message.
    const before=await c.order(0);
    assert.equal(before.segment,k);
    assert(before.buyer.equals(buyer));
    if(last)assert.equal(before.seed,last.seed);
    const stale=msg;
    if(k===20) {
      c.bc.setConfig(tariff(30));
      const stopped=check(await c.one(msg));
      assert(!out(stopped));
      const after=await c.order(0);
      assert(after.segment===k&&after.credit===before.credit&&after.checkpoint.equals(before.checkpoint));
      paused=k;
    }
    c.bc.now+=1200;
    const due=await c.amount('get_retry_price',0);
    assert(due>0n&&due<b.price);
    if(k===paused) {
      assert(due>coin('0.2'));
      const short=check(await c.send(retry(0,due,before.seed),due-1n,other));
      assert(out(short).info.dest.equals(other));
    }else assert(due<coin('0.01'));
    const res=check(await c.send(retry(0,due,before.seed),due+coin('0.05'),other));
    assert(out(res).info.dest.equals(other)&&out(res).info.value.coins===coin('0.05'));
    if(k===0) {
      const delayed=check(await c.one(stale));
      assert(!out(delayed));
      assert.equal((await c.order(0)).segment,0);
    }
    const tx=check(await c.one(out(res,1)));
    msg=out(tx);
    trace.push({segment:k,credit:before.credit,due,gas:gas(tx)});
    if(k%10===0)console.log('resumed',k,due);
    last=before;
  }
  assert.equal((await c.order(0)).segment,n);
  const target=msg.info.dest;
  // Force a real INIT bounce in Sandbox, then remove the test double.
  const {code}=await compileTolk('fun onInternalMessage(){throw 501;}');
  await c.bc.setShardAccount(target,createShardAccount({address:target,code,data:Cell.EMPTY,balance:coin('1')}));
  const failed=await c.one(msg);
  assert(failed.description.aborted&&out(failed).info.bounced);
  const before=await c.order(0);
  check(await c.one(out(failed)));
  const after=await c.order(0);
  assert(after.credit>before.credit&&after.checkpoint.equals(before.checkpoint));
  await c.bc.setShardAccount(target,createEmptyShardAccount(target));
  c.bc.now+=1200;
  const charge=await c.amount('get_retry_price',0);
  const again=check(await c.send(retry(0,charge,after.seed),charge,other));
  assert(out(again).info.dest.equals(target));
  const ok=check(await c.one(out(again)));
  const ack=out(ok);
  assert(ack.info.dest.equals(c.to));
  // Leave the ACK in flight for a week. The compact receipt keeps the
  // index reserved while freeing the concurrency slot. Re-delivery is
  // authenticated against the exact metadata and original buyer.
  c.bc.now+=604800;
  const saved=await c.order(0);
  const archived=check(await c.send(tag('EXPR').storeUint(0,12).endCell()));
  assert(out(archived).info.dest.equals(buyer)&&out(archived).info.value.coins===saved.credit);
  assert.deepEqual(await c.supply(),[0,1,3840,0]);
  const relay=(who,metadata=after.checkpoint)=>tag('RELY').storeUint(0,12).storeAddress(who).storeRef(metadata).endCell();
  const fee=await c.amount('get_relay_price');
  async function refuse(body,value=coin('0.15')) {
    const tx=check(await c.send(body,value,other));
    assert(out(tx).info.dest.equals(other)&&out(tx).info.value.coins>value-coin('0.01'));
    assert(!out(tx,1));
  }
  await refuse(relay(other));
  await refuse(relay(buyer,Cell.EMPTY));
  await refuse(relay(buyer),fee-1n);
  // Hold a valid second delivery until after archiving. A bounced
  // delivery must still go back to the original buyer.
  const itemState=(await c.account(target)).account;
  await c.bc.setShardAccount(target,createShardAccount({address:target,code,data:Cell.EMPTY,balance:coin('1')}));
  const toReject=check(await c.send(relay(buyer),fee,other));
  const rejected=await c.one(out(toReject));
  assert(rejected.description.aborted&&out(rejected).info.bounced);
  const returned=out(check(await c.one(out(rejected))));
  assert(returned.info.dest.equals(buyer)&&returned.info.value.coins>coin('0.04'));
  await c.bc.setShardAccount(target,itemState);
  const replay=check(await c.send(relay(buyer),coin('0.15'),other));
  assert(out(replay,1).info.dest.equals(other)&&out(replay,1).info.value.coins===coin('0.15')-fee);
  const reack=out(check(await c.one(out(replay))));
  check(await c.one(reack));
  check(await c.one(ack));
  await refuse(relay(buyer));
  assert.deepEqual(await c.supply(),[1,1,3840,0]);
  const nft=await verify(c,0,buyer);
  assert.equal(nft.labels[0],3);assert.equal(nft.labels[1],3);
  const report={paused,trace,charge,relayFee:fee,archivedBounce:returned.info.value.coins,nft};
  dump('resume',report);
  console.log('verified checkpoints',trace.length,'bounce and missing ACK',charge);
}
async function drift(b) {
  const c=await context(b);
  let msg=out(check(await c.send(mint(b.price),b.price)));
  const trace=[];
  while(msg) {
    if(trace.length===1)c.bc.setConfig(tariff(4));
    const t=check(await c.one(msg));
    trace.push(gas(t));msg=out(t);
  }
  assert.deepEqual(await c.supply(),[1,1,3840,0]);
  const nft=await verify(c,0,buyer);
  dump('drift',{trace,nft});
  console.log('4% drift completed',trace.length);
}
async function main(b){
  if(!process.argv.includes('--drift'))await interrupted(b);
  if(!process.argv.includes('--interrupt'))await drift(b);
}
if(require.main===module)build(process.argv.slice(2).find(a=>!a.startsWith('--'))).then(main).catch(fail);
module.exports={interrupted,drift};
