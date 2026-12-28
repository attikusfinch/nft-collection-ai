'use strict';
const assert=require('node:assert/strict');
const {Cell,beginCell}=require('@ton/core');
const {context,build,check,out,tag,mint,retry,buyer,other,admin,normal,coin,dump,fail,ops}=require('./sandbox.cjs');
const text=s=>beginCell().storeUint(0,8).storeStringTail(s).endCell();
const edit=tag('EDIT').storeRef(text('Test name')).storeRef(text('ipfs://art')).endCell();
const propose=to=>tag('PROP').storeAddress(to).endCell();
const price=v=>tag('PRIC').storeCoins(v).endCell();
const ack=beginCell().storeUint(ops.ACK,32).storeUint(0,64).storeUint(0,64).endCell();
const step=beginCell().storeUint(ops.STEP,32).storeUint(0,12).storeUint(0,256).endCell();
const expire=tag('EXPR').storeUint(0,12).endCell();
const withdraw=tag('WITH').endCell(),accept=tag('ACCP').endCell();
const exact='black crown beach left scarf photo';

async function policy(b){
  const c=await context(b);
  const pending=await context(b,{data:b.init.data});
  const pre=check(await pending.send(mint(b.price),b.price));
  assert(out(pre).info.dest.equals(buyer)&&out(pre).info.value.coins>b.price-coin('0.01'));
  assert.deepEqual(await pending.supply(),[0,0,3840,0]);
  const adminIs=async who=>assert((await c.get('get_admin')).readAddress().equals(who));
  let refused=0,denied=0;
  async function reject(body,code=401,who=other,value=normal) {
    const before=await c.state();
    const t=await c.send(body,value,who);
    assert(t.description.aborted);
    if(code!==null)assert.equal(t.description.computePhase.exitCode,code);
    assert((await c.state()).equals(before));
    denied++;
  }
  async function refund(body,v=b.price,opts={}) {
    const before=await c.state(),balance=await c.balance();
    const t=check(await c.send(body,v,other,opts));
    assert(out(t).info.dest.equals(other)&&out(t).info.value.coins>v-coin('0.025'));
    assert.equal(await c.balance(),balance-(t.description.storagePhase?.storageFeesCollected??0n));
    assert((await c.state()).equals(before));
    refused++;
    return t;
  }
  await adminIs(b.owner);
  const collection=await c.get('get_collection_data');
  assert.equal(collection.readNumber(),0);collection.readCell();assert(collection.readAddress().equals(b.owner));
  assert.equal(await c.amount('get_mint_price'),b.price);
  assert.equal(await c.amount('get_cost_bound'),b.bound);
  for(const body of [withdraw,propose(other),accept,price(b.price),edit,step,ack])await reject(body);
  await reject(b.uploads[0],400);
  await reject(tag('INIT').endCell(),400);
  await reject(beginCell().storeUint(0xdeadbeef,32).storeUint(0,64).endCell(),400);
  await refund(tag('RELY').storeUint(0,12).storeAddress(other).storeRef(Cell.EMPTY).endCell(),normal);
  for(const body of [ack,step,mint(b.price),withdraw,propose(other),edit,accept,price(b.price),
      retry(0,b.price,0n),expire,tag('INIT').endCell(),tag('ROYAL').endCell(),b.uploads[0]]) {
    const before=await c.state();
    const bounced=beginCell().storeUint(0xffffffff,32).storeSlice(body.beginParse()).endCell();
    const tx=check(await c.send(bounced,normal,other,{bounce:false,bounced:true}));
    assert((await c.state()).equals(before)&&!out(tx));
  }
  await reject(price(b.bound-1n),402,b.owner);
  await reject(price((await c.amount('get_price_cap'))+1n),402,b.owner);
  await refund(mint(b.price),b.price-1n);
  await refund(mint(b.price),b.price-1n,{bounce:false});
  await refund(mint(b.price),coin('0.01'),{bounce:false});
  await refund(mint(b.price,'white black'));
  await refund(mint(b.price,'unknown'));
  await refund(retry(0,b.price,0n));
  for(const body of [beginCell().storeUint(ops.MINT,32).endCell(),tag('MINT').storeUint(15,4).storeRef(Cell.EMPTY).endCell(),
    tag('MINT').storeCoins(b.price).endCell()])await refund(body,b.price,{bounce:false});
  const higher=b.price+coin('0.1');
  check(await c.send(price(higher),normal,b.owner));
  await refund(mint(b.price),higher);
  check(await c.send(price(b.price),normal,b.owner));
  check(await c.send(propose(admin),normal,b.owner));
  assert((await c.get('get_pending_owner')).readAddress().equals(admin));
  await adminIs(b.owner);
  await reject(accept);
  check(await c.send(accept,normal,admin));
  await adminIs(admin);
  await reject(withdraw,401,b.owner);
  await reject(accept,401,admin);
  check(await c.send(edit,normal,admin));
  const royalty=await c.get('royalty_params');
  assert.equal(royalty.readNumber(),5);assert.equal(royalty.readNumber(),100);assert(royalty.readAddress().equals(admin));
  const reply=out(check(await c.send(tag('ROYAL').endCell(),normal,other)));
  const s=reply.body.beginParse();
  assert.equal(s.loadUint(32),0xa8cb00ad);assert.equal(s.loadUint(64),17);
  assert.equal(s.loadUint(16),5);assert.equal(s.loadUint(16),100);assert(s.loadAddress().equals(admin));
  console.log('admin and public messages passed',denied,refused);
  const first=check(await c.send(mint(b.price,exact),b.price));
  const old=out(first);
  const original=await c.order(0);
  assert((await c.get('is_taken',[original.attrs])).readBoolean());
  assert((await c.get('is_pending',[0])).readBoolean());
  assert.equal(await c.amount('get_prompt',beginCell().storeStringTail('black crown beach left scarf photo').endCell()),0x111111n);
  await refund(mint(b.price,exact));
  await refund(retry(0,b.price,0n));
  await reject(expire,405);
  await reject(ack);await reject(old.body);
  const before=await c.state();
  const fake=beginCell().storeUint(0xffffffff,32).storeUint(ops.INIT,32).storeUint(0,64).endCell();
  check(await c.send(fake,normal,other,{bounce:false,bounced:true}));
  assert((await c.state()).equals(before));
  for(let i=1;i<8;i++)assert(out(check(await c.send(mint(b.price),b.price))).info.dest.equals(c.to));
  assert.deepEqual(await c.supply(),[0,8,3840,8]);
  await refund(mint(b.price));
  const keep=await c.amount('get_reserve');
  assert(keep>8n*original.credit);
  check(await c.send(withdraw,normal,admin));
  assert.equal(await c.balance(),keep);
  // A retry just before the deadline gets one full delivery interval.
  // Further requests after the deadline cannot postpone expiry.
  c.bc.now+=604799;
  const due=await c.amount('get_retry_price',0);
  await refund(retry(0,due-1n,original.seed),normal);
  const redispatched=check(await c.send(retry(0,due,original.seed),due,other));
  assert(out(redispatched).info.dest.equals(c.to));
  c.bc.now+=1;
  await reject(expire,405);
  c.bc.now+=1199;
  await refund(retry(0,due,original.seed),normal);
  assert(!out(check(await c.one(out(redispatched)))));
  assert.equal((await c.order(0)).segment,0);
  const cancelled=check(await c.send(expire,normal,other));
  assert(out(cancelled).info.dest.equals(buyer)&&out(cancelled).info.value.coins===original.credit);
  assert.deepEqual(await c.supply(),[0,8,3840,7]);
  assert(!(await c.get('is_taken',[original.attrs])).readBoolean());
  check(await c.send(Cell.EMPTY,coin('1'),admin));
  const reused=check(await c.send(mint(b.price,exact),b.price,other));
  assert(out(reused).info.dest.equals(c.to));
  const replacement=await c.order(0);
  assert(replacement.buyer.equals(other)&&replacement.seed!==original.seed);
  const stale=check(await c.one(old));
  assert(!out(stale));
  assert(!out(check(await c.one(out(redispatched)))));
  const expectedItem=(await c.get('get_nft_address_by_index',[0])).readAddress();
  await reject(ack,405,expectedItem);
  assert.equal((await c.order(0)).segment,0);
  c.bc.now+=1200;
  await refund(retry(0,due,original.seed),normal);
  assert.equal((await c.order(0)).updated,replacement.updated);
  console.log('expired slot reused safely');
  return {denied,refused,keep,expired:original.credit};
}

async function storage(b) {
  const c=await context(b);
  // Change state to populate actual Sandbox storageStats before aging.
  check(await c.send(price(b.price+1n),normal,b.owner));
  check(await c.send(price(b.price),normal,b.owner));
  const size=await c.cells();
  assert(size>=b.size.cells);
  const keep=await c.amount('get_reserve');
  check(await c.send(withdraw,normal,b.owner));
  assert.equal(await c.balance(),keep);
  c.bc.now+=200*86400;
  const before=await c.state();
  const cold=check(await c.send(mint(b.price),b.price,buyer,{bounce:false}));
  const rent=cold.description.storagePhase.storageFeesCollected;
  assert(rent>coin('1')&&rent<keep);
  assert(out(cold).info.dest.equals(buyer)&&out(cold).info.value.coins>b.price-coin('0.01'));
  assert((await c.state()).equals(before));
  assert.equal(await c.balance(),keep-rent);
  const low=await c.send(withdraw,normal,b.owner);
  assert(low.description.aborted&&low.description.computePhase.exitCode===402);
  const tooLow=check(await c.send(mint(b.price),b.price));
  assert(out(tooLow).info.dest.equals(buyer));
  check(await c.send(Cell.EMPTY,rent+coin('0.2'),b.owner));
  assert(out(check(await c.send(mint(b.price),b.price))).info.dest.equals(c.to));
  // Non-bounceable value is credited before storage. With a depleted
  // balance, TON can collect part of the rent from the incoming payment.
  const poor=await context(b,{funds:coin('0.01')});
  check(await poor.send(price(b.price+1n),normal,b.owner));
  const available=await poor.balance();
  poor.bc.now+=6*86400;
  const depleted=check(await poor.send(mint(b.price+1n),b.price+1n,buyer,{bounce:false}));
  const charged=depleted.description.storagePhase.storageFeesCollected;
  assert(charged>available);
  const returned=out(depleted).info.value.coins;
  assert(out(depleted).info.dest.equals(buyer)&&returned>b.price-(charged-available)-coin('0.01'));
  assert.deepEqual(await poor.supply(),[0,0,3840,0]);
  console.log('200 days',size,rent,'reserve',keep);
  return {size,rent,keep,depleted:{available,charged,returned}};
}
async function main(b){
  const result={storage:await storage(b),policy:await policy(b)};
  dump('policy',result);
  console.log(result);
}
if(require.main===module)build(process.argv[2]).then(main).catch(fail);
module.exports={main,policy,storage};
