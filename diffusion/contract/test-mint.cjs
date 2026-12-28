'use strict';
const assert=require('node:assert/strict');
const {beginCell}=require('@ton/core');
const {buyer,other,normal,coin,mint,context,build,check,out,gas,verify,dump,fail,forwarding}=require('./sandbox.cjs');
async function test(b) {
  const c=await context(b),before=await c.balance();
  const reserve=await c.amount('get_reserve');
  console.log('reserve',reserve,'price',b.price,'cells',b.size.cells);
  const sent=b.price+coin('0.1');
  let t=check(await c.send(mint(b.price),sent));
  assert.equal(out(t).info.value.coins,sent-b.price);
  assert(out(t).info.dest.equals(buyer));
  const tx=[t];
  const snapshot=await c.order(0);
  console.log('accepted',gas(t),snapshot.segment);
  let msg=out(t,1);
  while(msg) {
    t=check(await c.one(msg));
    tx.push(t);
    if(tx.length%10===0)console.log(tx.length,gas(t));
    msg=out(t);
    assert(tx.length<=b.cal.cuts.length+3);
  }
  assert.deepEqual(await c.supply(),[1,1,3840,0]);
  const nft=await verify(c,0,buyer);
  const kept=(await c.balance())-before;
  const compute=tx.reduce((s,t)=>s+t.description.computePhase.gasFees,0n);
  const forward=await forwarding(tx[0].inMessage);
  assert.equal(tx.length,b.cal.cuts.length+3);
  b.cal.gas.forEach((g,k)=>assert(gas(tx[k+1])<=g+(k===b.cal.gas.length-1?60000:24000)));
  const report={sent,refund:sent-b.price,price:b.price,forward,net:b.price+forward,kept,compute,fees:b.price-kept-nft.balance,
    reserve,size:b.size,transactions:tx.length,peak:Math.max(...tx.map(gas)),gas:tx.map(gas),nft};
  // Extra transfer/static-query checks are outside the mint bill.
  const init=tx.at(-2).inMessage,to=init.info.dest;
  const staticQuery=beginCell().storeUint(0x2fcb26a2,32).storeUint(27,64).endCell();
  const response=out(check(await c.send(staticQuery,normal,other,{to}))).body.beginParse();
  assert.equal(response.loadUint(32),0x8b771735);
  assert.equal(response.loadUint(64),27);
  assert.equal(response.loadUintBig(256),0n);
  assert(response.loadAddress().equals(c.to));
  const transfer=beginCell().storeUint(0x5fcc3d14,32).storeUint(28,64).storeAddress(other)
    .storeAddress(buyer).storeBit(0).storeCoins(0).storeBit(0).endCell();
  for(const body of [transfer,init.body]) {
    const bad=await c.send(body,normal,other,{to});
    assert(bad.description.aborted&&bad.description.computePhase.exitCode===401);
  }
  check(await c.send(transfer,normal,buyer,{to}));
  check(await c.one(out(check(await c.one(init)))));
  assert.deepEqual(await c.supply(),[1,1,3840,0]);
  assert.deepEqual((await verify(c,0,other)).traits,nft.traits);
  report.transfer=true;
  report.sha256=b.cal.sha256;
  dump('mint',report);
  console.log({...report,gas:undefined});
}
if(require.main===module)build(process.argv[2]).then(test).catch(fail);
module.exports={test};
