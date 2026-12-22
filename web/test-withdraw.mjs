import {readFileSync} from 'node:fs';
import assert from 'node:assert/strict';
import {Blockchain} from '@ton/sandbox';
import {Address,Cell,loadStateInit,fromNano,beginCell} from '@ton/core';
import {buildPlan} from '../docs/admin-data/init.mjs';
import {withdrawal,withdrawable} from '../docs/admin.mjs';
import {withdrawalBody} from '../prism/withdraw-body.cjs';

const chain=await Blockchain.create({config:Cell.fromBoc(readFileSync('cfg.boc'))[0]});
const owner=await chain.treasury('withdraw-owner'),other=await chain.treasury('withdraw-other');
const account={chain:'-3',address:owner.address.toRawString()};
const plan=buildPlan(JSON.parse(readFileSync('docs/admin-data/plan.json')),account);
const balance=async a=>(await chain.getContract(a)).balance;
const query=0xfedcba9876543210n;
for(const source of ['collection','uncapped','previous','generator']){
  const kind=source==='generator'?'generator':'collection';
  const target={...plan,[kind]:plan[source]};
  const to=Address.parse(target[kind].address);
  const init=loadStateInit(Cell.fromBase64(target[kind].stateInit).beginParse());
  const reserve=kind==='collection'?500000000n:1000000000n;
  if(source==='collection'){
    await owner.send({to,init,value:300000000n,body:Cell.EMPTY});
    const req={to,value:20000000n,body:withdrawalBody(query)};
    assert.equal((await owner.send(req)).transactions[1].description.computePhase.exitCode,402);
    const extra=beginCell().storeSlice(req.body.beginParse()).storeBit(0).endCell();
    assert.equal((await owner.send({...req,body:extra})).transactions[1].description.computePhase.exitCode,9);
  }
  await owner.send({to,init,value:2000000000n,body:Cell.EMPTY});
  for(const invalid of [reserve,0n,reserve-1n])await assert.rejects(withdrawal(target,account,kind,invalid,query));
  await assert.rejects(withdrawal(target,{...account,chain:'-239'},kind,2000000000n,query));
  await assert.rejects(withdrawal(target,{...account,address:other.address.toRawString()},kind,2000000000n,query));
  await assert.rejects(withdrawal(target,account,'previous',2000000000n,query));
  const tx=await withdrawal(target,account,kind,await balance(to),query);
  assert.equal(tx.network,account.chain);
  assert.equal(tx.from,account.address);
  assert.equal(tx.messages.length,1);
  const msg=tx.messages[0];
  assert.equal(msg.address,target[kind].address);
  assert.equal(msg.amount,'20000000');
  assert.equal(msg.payload,withdrawalBody(query).toBoc().toString('base64'));
  const args={to,value:BigInt(msg.amount),body:Cell.fromBase64(msg.payload)};
  const denied=await other.send(args);
  assert.equal(denied.transactions[1].description.computePhase.exitCode,401);
  const excess=withdrawable(kind,await balance(to)),before=await balance(owner.address);
  const {transactions}=await owner.send(args);
  for(const t of transactions)assert(!t.description.aborted);
  assert(transactions[1].outMessages.get(0).info.dest.equals(owner.address));
  assert.equal(await balance(to),reserve);
  const net=await balance(owner.address)-before;
  assert(net<excess&&net>excess-10000000n);
  assert((await chain.getContract(to)).accountState.state.data.equals(init.data));
  console.log(source,'received',fromNano(net),'remaining',fromNano(reserve));
}
