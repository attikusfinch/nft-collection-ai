import {createRequire} from 'node:module';
import {readFileSync} from 'node:fs';
import assert from 'node:assert/strict';
import {walletFor,loadModel,batches,signed,PAGE} from './w5.mjs';
import {upload,toncenter} from './upload-w5.mjs';
import {buildPlan,manualPair} from '../docs/admin-data/init.mjs';
import {manualCount} from '../docs/admin.mjs';
const require=createRequire(import.meta.url);
const {Cell,toNano,fromNano,loadMessage}=require('@ton/core');
const {Blockchain,createShardAccount}=require('@ton/sandbox');
const {mnemonicNew,mnemonicToPrivateKey}=require('@ton/crypto');
const key=await mnemonicToPrivateKey(await mnemonicNew());
const wallet=walletFor(key.publicKey,'-3');
const owner=walletFor(Buffer.alloc(32,2),'-3');
const model=await loadModel(owner.address,'-3');
const jobs=batches(model,wallet,0);
const template=JSON.parse(readFileSync('docs/admin-data/plan.json'));
const browser=buildPlan(template,{address:wallet.address.toRawString(),chain:'-3'});
const ownModel=await loadModel(wallet.address,'-3');
const ownJobs=batches(ownModel,wallet,0);
for(const [i,job] of ownJobs.entries()){
  if(!job.join)continue;
  assert.equal(manualCount(browser,job.first,4),0);
  const pair=manualPair(browser,ownModel.pages[job.first].body.toBoc().toString('base64'));
  assert.equal(pair[0].address,job.join.toString({testOnly:true}));
  assert.equal(pair[1].payload,ownJobs[i+1].messages[0].body.toBoc().toString('base64'));
}
assert.equal(manualCount(browser,4,4),3);
assert.throws(()=>toncenter('-239','not an api key'));
let requests=0;
const api=toncenter('-3','test-placeholder',async (url,opts)=>{
  assert.equal(url,'https://testnet.toncenter.com/api/v2/sendBoc');
  assert.equal(opts.headers['X-API-Key'],'test-placeholder');
  assert.equal(opts.redirect,'error');
  requests++;
  throw Error('test timeout');
});
await assert.rejects(api.send(Buffer.alloc(8)));
assert.equal(requests,1);
// Resume a half-finished page. Mock the transport and verify every subsequent
// envelope against the wallet address and the confirmed generator index.
const start=jobs.filter(x=>x.join).at(-1).first;
const remaining=batches(model,wallet,start).slice(1);
let count=start,next=1;
const options={wallet,model,secretKey:key.secretKey,start,seqno:1,delay:async()=>{},log:()=>{}};
const rpc={
  state:async address=>{assert(address.equals(remaining[0].finish));return 'active'},
  wallet:async()=>({seqno:next,balance:toNano('100')}),
  count:async()=>count,
  send:async boc=>{
    const msg=loadMessage(Cell.fromBoc(boc)[0].beginParse());
    assert(msg.info.dest.equals(wallet.address));
    assert(boc.length<=65535);
    const job=remaining[next-1];
    assert.equal(count,job.first);
    count=job.end;
    next++;
  }
};
await upload({...options,rpc});
assert.equal(next,remaining.length+1);
assert.equal(count,457);
await assert.rejects(upload({...options,rpc}),/Прогресс/);
assert.equal(next,remaining.length+1);
const limit=process.argv.includes('--full')?457:22;
const chain=await Blockchain.create({config:Cell.fromBoc(readFileSync('cfg.boc'))[0]});
chain.now=Math.floor(Date.now()/1000);
for(const {address,init,balance} of [{address:wallet.address,init:wallet.init,balance:toNano('100')},
    {address:model.to,init:model.init,balance:toNano('1')}]){
  await chain.setShardAccount(address,createShardAccount({address,...init,balance}));
}
let max=0,total=0n,splits=0,seqno=0;
for(const job of jobs){
  const {boc}=signed(wallet,key.secretKey,job,seqno++,chain.now+180);
  max=Math.max(max,boc.length);
  for(const msg of job.messages)total+=msg.info.value.coins;
  if(job.join)splits++;
  if(job.first>=limit)continue;
  const msg=loadMessage(Cell.fromBoc(boc)[0].beginParse());
  const {transactions}=await chain.sendMessage(msg);
  for(const tx of transactions){
    const d=tx.description;
    if(d.aborted||d.actionPhase?.skippedActions)
      throw Error('page '+job.first+' compute '+d.computePhase?.exitCode+' action '+d.actionPhase?.resultCode+' skipped '+d.actionPhase?.skippedActions);
  }
  const count=(await chain.runGetMethod(model.to,'get_upload_count')).stackReader.readNumber();
  assert.equal(count,job.end);
  if(job.join)assert.equal((await chain.getContract(job.join)).accountState?.type,'active');
  if(job.finish)assert.notEqual((await chain.getContract(job.finish)).accountState?.type,'active');
  if(job.finish||job.end===457)console.log('Confirmed',count,'W5 spent',fromNano(toNano('100')-(await chain.getContract(wallet.address)).balance));
}
key.secretKey.fill(0);
assert.equal(total,457n*PAGE);
assert.equal(splits,16);
assert.equal(batches(model,wallet,457).length,0);
assert.equal(batches(model,wallet,20)[0].first,20);
console.log({max,packets:jobs.length,splits,transfers:fromNano(total),testedThrough:limit});
