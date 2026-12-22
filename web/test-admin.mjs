import {readFileSync} from 'node:fs';
import {createRequire} from 'node:module';
import assert from 'node:assert/strict';
import {order} from '../docs/mint.mjs';
import {buildPlan} from '../docs/admin-data/init.mjs';
import {request,weights,isOwner} from '../docs/admin.mjs';
import {prepare} from './prepare-admin.cjs';
const require=createRequire(import.meta.url);
const {Cell,Address,loadStateInit,contractAddress,Dictionary,beginCell}=require('@ton/core');
const {Blockchain,createShardAccount}=require('@ton/sandbox');
const chain=await Blockchain.create({config:Cell.fromBoc(readFileSync('cfg.boc'))[0]});
const owner=await chain.treasury('website-owner'),other=await chain.treasury('other');
const full=process.argv.includes('--full');
const account={address:owner.address.toRawString(),chain:'-3'};
const template=JSON.parse(readFileSync('docs/admin-data/plan.json'));
const plan=buildPlan(template,account);
const stranger={...account,address:other.address.toRawString()};
const otherPlan=buildPlan(template,stranger);
assert.notEqual(otherPlan.generator.address,plan.generator.address);
assert.notEqual(otherPlan.collection.address,plan.collection.address);
assert(!isOwner(plan,stranger));
assert(!isOwner(plan,{...account,chain:'-239'}));
assert.throws(()=>request(plan,stranger,'collection',null));
assert.throws(()=>request(plan,account,'generator',457));
assert.throws(()=>request(plan,account,'collection',10000000000));
const fetch=globalThis.fetch;
globalThis.fetch=async url=>new Response(readFileSync(new URL('../docs/'+url,import.meta.url)));
const bytes=await weights(plan);
globalThis.fetch=fetch;
const {g,c}=await prepare(owner.address);
const address=kind=>Address.parse(plan[kind].address);
const getter=async(kind,method)=>(await chain.runGetMethod(address(kind),method)).stackReader;
async function send(msg,init){
  const result=await owner.send({to:Address.parse(msg.address),value:BigInt(msg.amount),init,
    body:msg.payload?Cell.fromBase64(msg.payload):Cell.EMPTY});
  for(const tx of result.transactions)assert(!tx.description.aborted);
}
for(const kind of ['collection','generator']){
  const msg=request(plan,account,kind,null).messages[0];
  const init=loadStateInit(Cell.fromBase64(msg.stateInit).beginParse());
  assert(contractAddress(0,init).equals(address(kind)));
  const target=kind==='collection'?c:g.init;
  assert(init.data.equals(target.data)&&init.code.equals(target.code));
  await send(msg,init);
}
const info=await getter('collection','get_collection_data');
assert.equal(info.readNumber(),0);
const meta=info.readCell().beginParse();
assert.equal(meta.loadUint(8),0);
const fields=meta.loadDict(Dictionary.Keys.BigUint(256),Dictionary.Values.Cell());
assert([...fields.values()].some(v=>v.beginParse().skip(8).loadStringTail()==='Studio Cats'));
assert(info.readAddress().equals(owner.address));
assert.equal((await getter('collection','get_mint_price')).readBigNumber(),10000000000n);
// TEP-66 has both a read-only getter and a query/reply interface for sale contracts.
const royalty=await getter('collection','royalty_params');
assert.equal(royalty.readNumber(),5);
assert.equal(royalty.readNumber(),100);
assert(royalty.readAddress().equals(owner.address));
const query=0xfedcba9876543210n;
const inquiry=await other.send({to:address('collection'),value:50000000n,
  body:beginCell().storeUint(0x693d3950,32).storeUint(query,64).endCell()});
for(const tx of inquiry.transactions)assert(!tx.description.aborted);
const replies=inquiry.transactions[1].outMessages.values();
assert.equal(replies.length,1);
const reply=replies[0];
assert(reply.info.dest.equals(other.address));
assert(reply.info.value.coins>0n && reply.info.value.coins<50000000n);
const report=reply.body.beginParse();
assert.equal(report.loadUint(32),0xa8cb00ad);
assert.equal(report.loadUintBig(64),query);
assert.equal(report.loadUint(16),5);
assert.equal(report.loadUint(16),100);
assert(report.loadAddress().equals(owner.address));
report.endParse();
assert.equal((await getter('collection','get_collection_data')).readNumber(),0);
console.log('TEP-66 getter and response agree on 5/100 to the deploying wallet');
assert((await getter('generator','get_admin')).readAddress().equals(owner.address));
const count=async()=>(await getter('generator','get_upload_count')).readNumber();
assert.equal(await count(),0);
for(let i=0;i<457;i+=4){
  const tx=request(plan,account,'generator',i,bytes,4);
  assert.equal(tx.messages.length,Math.min(4,457-i));
  for(const [j,msg] of tx.messages.entries()){
    assert(Cell.fromBase64(msg.payload).equals(g.uploads[i+j]));
    if(full||i===0)await send(msg);
  }
  if(full&&i%40===0)console.log('Uploaded',await count());
}
assert.equal(await count(),full?457:4);
if(!full)await chain.setShardAccount(g.address,createShardAccount({address:g.address,code:g.init.code,data:g.ready,balance:2000000000n}));
assert.equal(await count(),457);
const buyerTx=await other.send({to:address('collection'),value:10000000000n,
  body:Cell.fromBase64(order(6,2,new Uint8Array(8)))});
for(const tx of buyerTx.transactions)assert(!tx.description.aborted);
const index=[{type:'int',value:0n}];
const nft=(await chain.runGetMethod(address('collection'),'get_nft_address_by_index',index)).stackReader.readAddress();
assert.equal((await chain.runGetMethod(address('collection'),'is_pending',index)).stackReader.readBoolean(),false);
const item=(await chain.runGetMethod(nft,'get_nft_data')).stackReader;
assert.equal(item.readNumber(),-1);
assert.equal(item.readNumber(),0);
assert(item.readAddress().equals(address('collection')));
assert(item.readAddress().equals(other.address));
console.log('Minted NFT #0 for a separate buyer in Sandbox, transactions:',buyerTx.transactions.length);
console.log('Two owners, both deployments, price, all 457 payloads,',full?457:4,'uploads and ready getter OK');
