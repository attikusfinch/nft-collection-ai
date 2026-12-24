import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {Address,Cell,Dictionary,beginCell,contractAddress,loadStateInit} from '@ton/core';
import {Blockchain} from '@ton/sandbox';
import {buildPlan} from '../docs/admin-data/init.mjs';
import {CAP,readSupply,unavailable,resolveOrder} from '../docs/supply.mjs';

const chain=await Blockchain.create({config:Cell.fromBoc(readFileSync('cfg.boc'))[0]});
const owner=await chain.treasury('edition-owner'),sink=await chain.treasury('generation-sink');
const template=JSON.parse(readFileSync('docs/admin-data/plan.json'));
const plan=buildPlan(template,{address:owner.address.toRawString(),chain:'-3'});
const base=loadStateInit(Cell.fromBase64(plan.collection.stateInit).beginParse());
const code=base.code;
assert.notEqual(plan.collection.address,plan.uncapped.address);
assert.notEqual(plan.collection.address,plan.previous.address);
const themes=Array.from({length:60},(_,i)=>i<15?i:i+3);
async function deploy(counts){
  // Use the actual production code and queues with a lightweight sink. Preload
  // accepted+confirmed counts for boundary cases instead of rendering 3,839 PNGs.
  const draws=Dictionary.empty(Dictionary.Keys.Uint(8),Dictionary.Values.BigUint(36));
  let ordered=0;
  for(const theme of themes){
    const n=counts(theme);
    if(n)draws.set(theme,(BigInt(n)<<16n)+BigInt((1<<(n%4))-1));
    ordered+=n;
  }
  const data=beginCell().storeAddress(owner.address).storeAddress(sink.address)
    .storeUint(ordered,64).storeCoins(10000000000n).storeRef(base.data.refs[0]).storeRef(base.data.refs[1])
    .storeUint(ordered,32).storeBit(0).storeDict(draws).endCell();
  const init={code,data},to=contractAddress(0,init);
  const r=await owner.send({to,init,value:700000000n,body:Cell.EMPTY});
  assert(!r.transactions[1].description.aborted);
  return to;
}
async function send(to,theme,exit=0,retry){
  const b=beginCell().storeUint(retry===undefined?0x4d494e54:0x52455452,32).storeUint(1,64);
  if(retry===undefined)b.storeUint(theme,8);else b.storeUint(retry,64);
  const result=await owner.send({to,body:b.endCell(),value:10000000000n});
  const tx=result.transactions[1];
  assert.equal(tx.description.computePhase.exitCode,exit);
  if(exit)return;
  assert(!tx.description.aborted);
  const msg=tx.outMessages.get(0);
  assert(msg.info.dest.equals(sink.address));
  const s=msg.body.beginParse();
  assert.equal(s.loadUint(32),0x41555241);
  return {theme:s.loadUint(8),seed:s.loadUint(19),index:s.loadUint(64)};
}
async function supply(to){
  const r=await chain.runGetMethod(to,'get_supply');
  const stack=Array.from({length:4},()=>['num','0x'+r.stackReader.readBigNumber().toString(16)]);
  const original=globalThis.fetch;
  try{
    globalThis.fetch=async(url,options)=>{
      const request=JSON.parse(options.body);
      assert.equal(request.method,'get_supply');
      assert(Address.parse(request.address).equals(to));
      return new Response(JSON.stringify({ok:true,result:{exit_code:0,stack}}));
    };
    return await readSupply({network:'-3',address:to.toString({testOnly:true})});
  }finally{globalThis.fetch=original}
}
const pirate=await deploy(()=>0);
assert.deepEqual(await supply(pirate),{minted:0,ordered:0,sold:0n});
const seen=new Set();
for(let n=0;n<64;n++){
  const r=await send(pirate,18);
  assert.equal(r.index,n);
  seen.add(r.seed);
}
assert.equal(seen.size,64);
await send(pirate,18,406);
const p=await supply(pirate);
assert.equal(p.ordered,64);
assert.equal(p.minted,0);
assert(unavailable(p,6,0));
assert(!unavailable(p,6,3));
assert([19,20].includes((await send(pirate,134)).theme));
const fullScene=await deploy(t=>[18,19,20].includes(t)?64:0);
assert(unavailable(await supply(fullScene),6,3));
await send(fullScene,134,406);
assert.equal((await send(fullScene,21)).index,192);
const last=await deploy(t=>t===62?63:64);
const before=await supply(last);
assert.equal(before.ordered,CAP-1);
assert(!unavailable(before,20,2));
assert(!unavailable(before,20,3));
assert.deepEqual(resolveOrder(before,-1,3),[-1,-1]);
assert.deepEqual(resolveOrder(before,-1,2),[20,2]);
assert.deepEqual(resolveOrder(before,20,3),[20,-1]);
assert.deepEqual(resolveOrder(before,20,2),[20,2]);
assert(unavailable(before,-1,1));
assert.throws(()=>resolveOrder(before,-1,0));
assert.throws(()=>resolveOrder(null,-1,3));
const order=await send(last,255);
assert.equal(order.theme,62);
assert.equal(order.index,CAP-1);
for(const t of [0,62,148,255])await send(last,t,406);
assert.deepEqual(await send(last,0,0,CAP-1),order);
const after=await supply(last);
assert.equal(after.ordered,CAP);
assert.equal(after.minted,CAP-1);
assert.equal(after.sold,((1n<<63n)-1n)^(7n<<15n));
assert(unavailable(after,20,3));
assert.throws(()=>resolveOrder(after,-1,3));
console.log('Edition OK: unique first 64, 65th denied, coat fallback, full scene, last random spot, 3841st denied, retry and pending counts');

// Complete the pending final order via the test generator. Redeliver the same
// initialization after a normal transfer to check ownership and ACK idempotence.
const png=beginCell().storeUint(0x504e4721,32).storeUint(order.theme,8).storeUint(order.seed,19)
  .storeUint(order.index,64).storeRef(Cell.EMPTY).endCell();
const delivery=await sink.send({to:last,value:200000000n,body:png});
assert(delivery.transactions.every(tx=>!tx.description.aborted));
const initMessage=delivery.transactions[1].outMessages.get(0);
const item=initMessage.info.dest;
const completed=await supply(last);
assert.equal(completed.minted,CAP);
const next=await chain.treasury('edition-recipient');
async function holder(){
  const s=(await chain.runGetMethod(item,'get_nft_data')).stackReader;
  assert.equal(s.readNumber(),-1);
  assert.equal(s.readNumber(),CAP-1);
  assert(s.readAddress().equals(last));
  return s.readAddress();
}
assert((await holder()).equals(owner.address));
const transfer=beginCell().storeUint(0x5fcc3d14,32).storeUint(2,64).storeAddress(next.address)
  .storeAddress(owner.address).storeBit(0).storeCoins(0).storeBit(0).endCell();
const args={to:item,value:50000000n,body:transfer};
assert.equal((await next.send(args)).transactions[1].description.computePhase.exitCode,401);
assert((await holder()).equals(owner.address));
assert(!(await owner.send(args)).transactions[1].description.aborted);
assert((await holder()).equals(next.address));
const duplicate=await chain.sendMessage(initMessage);
assert(duplicate.transactions.every(tx=>!tx.description.aborted));
assert((await holder()).equals(next.address));
assert.deepEqual(await supply(last),completed);
console.log('Final item #3839: mint and transfer confirmed, repeated INIT keeps holder and supply');
