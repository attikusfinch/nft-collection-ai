// Exercise the actual shipped ESM, with independent decoding and a local chain.
import {readFileSync} from 'node:fs';
import assert from 'node:assert/strict';
import {Address,Cell,loadMessage,loadStateInit,fromNano} from '@ton/core';
import {Blockchain,createShardAccount} from '@ton/sandbox';
import {buildPlan} from '../docs/admin-data/init.mjs';
import * as api from '../docs/admin-data/browser-w5.mjs';

const chain=await Blockchain.create({config:Cell.fromBoc(readFileSync('cfg.boc'))[0]});
chain.now=Math.floor(Date.now()/1000);
const admin=await chain.treasury('web-test');
const account={address:admin.address.toRawString(),chain:'-3'};
const plan=buildPlan(JSON.parse(readFileSync('docs/admin-data/plan.json')),account);
const bytes=readFileSync('docs/admin-data/weights.boc');
const model=api.decodeModel(plan,bytes);
const bad=Buffer.from(bytes);
bad[1234]^=1;
assert.throws(()=>api.decodeModel(plan,bad));
const password='test password for sandbox';
const file=await api.backup(plan,password);
assert.equal(file.length,76);
await assert.rejects(api.unlock(plan,password+'x',file));
await assert.rejects(api.unlock({...plan,network:'-239'},password,file));
await assert.rejects(api.unlock({...plan,owner:'other'},password,file));
const damaged=file.slice();damaged[20]^=1;
await assert.rejects(api.unlock(plan,password,damaged));
let payer=await api.unlock(plan,password,file);
const g=Address.parse(plan.generator.address);
const init=loadStateInit(Cell.fromBase64(plan.generator.stateInit).beginParse());
await chain.setShardAccount(g,createShardAccount({address:g,...init,balance:1000000000n}));
const tx=api.funding(model,payer.wallet,0,{uninitialized:true,balance:0n});
assert.equal(tx.from,account.address);assert.equal(tx.network,'-3');
const m=tx.messages[0],address=Address.parse(m.address);
assert.equal(m.amount,'52000000000');
assert.equal(address.toRawString(),payer.wallet.address.toRawString());
assert.throws(()=>api.funding(model,payer.wallet,457,{balance:0n}));
function check({transactions}){
  for(const {description:d} of transactions){
    assert(!d.aborted&&!d.actionPhase?.skippedActions,'aborted or skipped, compute '+d.computePhase?.exitCode+', action '+d.actionPhase?.resultCode);
  }
}
check(await admin.send({to:address,value:BigInt(m.amount),bounce:false,init:loadStateInit(Cell.fromBase64(m.stateInit).beginParse())}));
let sent=0;
const rpc={
  async wallet(){
    const w=await chain.getContract(address);
    assert.equal(w.accountState.type,'active');
    return {balance:w.balance,seqno:w.accountState.state.data.beginParse().skip(1).loadUint(32)};
  },
  async state(a){return (await chain.getContract(Address.parseRaw(a.toRawString()))).accountState?.type},
  async count(){return (await chain.runGetMethod(g,'get_upload_count')).stackReader.readNumber()},
  async send(boc){
    const msg=loadMessage(Cell.fromBoc(Buffer.from(boc))[0].beginParse());
    assert(msg.info.dest.equals(address));
    const receipt=await chain.sendMessage(msg);
    check(receipt);
    sent++;
    return receipt;
  }
};
const run=async shouldStop=>api.upload({model,...payer,rpc,shouldStop,start:await rpc.count(),
  seqno:(await rpc.wallet()).seqno,delay:async()=>{},log:()=>{},
  progress:({count})=>{if(sent%20===0)console.log('confirmed',count)}});
assert.equal(await run(()=>true),false);
assert.equal(sent,0);
assert.equal(await run(()=>sent>=1),false);
payer.secretKey.fill(0);
payer=await api.unlock(plan,password,file);
const full=process.argv.includes('--full');
assert.equal(await run(()=>!full&&sent>=3),full);
const pages=await rpc.count();
if(full){assert.equal(pages,457);assert.equal(sent,144)}
const state=await rpc.wallet();
const before=(await chain.getContract(admin.address)).balance;
const sweep=await rpc.send(api.sweep(model,payer,state.seqno));
assert.equal(sweep.transactions[0].outMessages.size,1);
assert(sweep.transactions[0].outMessages.get(0).info.dest.equals(admin.address));
assert.equal((await rpc.wallet()).balance,0n);
assert((await chain.getContract(admin.address)).balance-before>state.balance-10000000n);
payer.secretKey.fill(0);
console.log('Confirmed',pages,'pages, W5 before sweep',fromNano(state.balance),'after sweep 0');
