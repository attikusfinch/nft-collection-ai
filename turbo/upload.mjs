// W5/TVM rehearsal only. Fresh in-memory Sandbox wallets, no provider or RPC.
import {createRequire} from 'node:module';
import {randomBytes} from 'node:crypto';
import assert from 'node:assert/strict';
import {walletFor,batches,signed} from '../web/w5-core.mjs';
const require=createRequire(import.meta.url);
const {keyPairFromSeed}=require('@ton/crypto');
const {Cell,beginCell,loadMessage,toNano,fromNano,internal}=require('@ton/core');
const {createShardAccount}=require('@ton/sandbox');
const {build}=require('./model.cjs');
const {chain}=require('./vm.cjs');
const {mint,setup,check,checkSale}=require('./mint.cjs');

const {pack,decode,PAGE_VALUE,DEPLOY_VALUE}=require('./bundle.cjs');
const {options,save}=require('./options.cjs');

async function run(){
  const opts=options();
  assert(!process.argv.includes('--probe'),'A rehearsal needs all model pages');
  const dry=process.argv.includes('--dry');
  const limit=Number(process.argv.find(a=>a.startsWith('--limit='))?.slice(8)??Infinity);
  const key=keyPairFromSeed(randomBytes(32)),wallet=walletFor(key.publicKey,'-3');
  const owner=(await (await chain()).treasury('owner')).address;
  const g=await build(owner,opts);
  const bundle=opts.studio?pack(g):null;
  const model=bundle?decode(bundle.manifest,bundle.bytes):
    {to:g.address,init:g.init,pages:g.uploads.map(body=>({body,size:body.toBoc().length}))};
  const {pages}=model;
  const jobs=batches(model,wallet,0);
  const value=PAGE_VALUE;
  assert(jobs.every(job=>!job.join&&!job.finish));
  const env=await setup({model:g,live:true});
  const {bc,gen}=env;
  assert(env.owner.address.equals(owner));
  // The temporary W5 signs the StateInit and the page batches. Decode each
  // external envelope again before delivery. No real RPC endpoint is used.
  const balance=async a=>(await bc.getContract(a)).balance;
  const initial=toNano('30');
  await bc.setShardAccount(wallet.address,createShardAccount({address:wallet.address,...wallet.init,balance:initial}));
  const deployRequest={messages:[internal({to:model.to,init:model.init,value:DEPLOY_VALUE,body:Cell.EMPTY})]};
  const envelope=signed(wallet,key.secretKey,deployRequest,0,bc.now+180);
  const deploy=await bc.sendMessage(loadMessage(Cell.fromBoc(envelope.boc)[0].beginParse()));
  check(deploy.transactions);
  assert.equal(deploy.transactions.length,2);
  const start=await balance(wallet.address);
  const deployed=await balance(gen),deployFees=initial-start-deployed;
  assert((await bc.getContract(gen)).accountState.state.data.equals(g.init.data));
  let sent=0,max=0,peak=0,total=0n,perBatch=0n;
  for(const [seq,job] of jobs.entries()){
    // Pay forwarding separately, just as the original W5 uploader does.
    // The generator only needs the cost of committing one dictionary entry.
    for(const m of job.messages)m.info.value.coins=value;
    const {boc}=signed(wallet,key.secretKey,job,seq+1,bc.now+180);
    max=Math.max(max,boc.length);
    if(dry||seq>=limit)continue;
    const p=await balance(wallet.address);
    const msg=loadMessage(Cell.fromBoc(boc)[0].beginParse());
    const {transactions}=await bc.sendMessage(msg);
    check(transactions);
    assert.equal(transactions.length,job.messages.length+1);
    for(const t of transactions.slice(1)){
      assert(t.inMessage.info.dest.equals(gen));
      peak=Math.max(peak,Number(t.description.computePhase.gasUsed));
    }
    sent+=job.messages.length;
    total+=value*BigInt(job.messages.length);
    const delta=p-await balance(wallet.address);
    if(delta>perBatch)perBatch=delta;
    const live=(await bc.getContract(gen)).accountState.state.data.beginParse().loadUint(16);
    assert.equal(live,sent);
    if(seq<2||sent%10===0||sent===pages.length)
      console.log('confirmed',sent,'of',pages.length,'max generator gas',peak,'spent',fromNano(start-await balance(wallet.address)));
  }
  key.secretKey.fill(0);
  const summary={code:g.init.code.hash().toString('hex'),itemCode:g.sale?.refs[0].hash().toString('hex'),
    ready:g.ready.hash().toString('hex'),pages:pages.length,deployEnvelope:envelope.boc.length,
    deploySpent:fromNano(initial-start),
    signed:jobs.length,largestEnvelope:max,largestPage:Math.max(...pages.map(p=>p.size)),size:g.size,
    deployFees:fromNano(deployFees),confirmed:sent,maxGas:peak,perPage:fromNano(value),
    peakW5Outlay:fromNano(perBatch),w5Spent:fromNano(start-await balance(wallet.address)),attached:fromNano(total)};
  console.log(summary);
  if(dry||sent!==pages.length){env.user.dispose();return;}
  const contract=await bc.getContract(gen);
  assert(contract.accountState.state.data.equals(g.ready));
  const {cells,bits}=contract.account.account.storageStats.used;
  assert(cells<65536n);
  const actual=await balance(gen);
  const fees=start-await balance(wallet.address)-(actual-deployed);
  const verified={...summary,uploadFees:fromNano(fees),setupFees:fromNano(deployFees+fees),balance:fromNano(actual),
    totalSpent:fromNano(initial-await balance(wallet.address)),
    state:{cells:Number(cells),bits:Number(bits)}};
  await checkSale(env);
  const issue=await mint(env,20).finally(()=>env.user.dispose());
  verified.mint=issue.result;
  const nft=(await bc.runGetMethod(env.addr,'get_nft_address_by_index',[{type:'int',value:0n}])).stackReader.readAddress();
  const used=(await bc.getContract(nft)).account.account.storageStats.used;
  verified.itemState={cells:Number(used.cells),bits:Number(used.bits)};
  const before=await balance(owner);
  const payout=await env.owner.send({to:gen,value:toNano('0.02'),
    body:beginCell().storeUint(0x57495448,32).storeUint(1,64).endCell()});
  check(payout.transactions);
  assert(payout.transactions[1].outMessages.get(0).info.dest.equals(owner));
  assert.equal(await balance(gen),toNano('1'));
  verified.ownerDelta=fromNano(await balance(owner)-before);
  assert(+verified.ownerDelta>0);
  bc.now+=30*86400;
  const ping=await env.owner.send({to:gen,value:toNano('0.02'),body:Cell.EMPTY});
  check(ping.transactions);
  const rent=ping.transactions[1].description.storagePhase.storageFeesCollected;
  assert(rent>0n);
  verified.rent30=fromNano(rent);
  const itemPing=await env.owner.send({to:nft,value:toNano('0.005'),body:Cell.EMPTY});
  check(itemPing.transactions);
  const itemRent=itemPing.transactions[1].description.storagePhase.storageFeesCollected;
  assert(itemRent>0n);
  verified.itemRent30=fromNano(itemRent);
  verified.itemFundedDays=Number(toNano(issue.result.item)*30n/itemRent);
  verified.collectionFundedDays=Number(toNano('1')*30n/rent);
  console.log(verified);
  save(opts,'upload',verified);
}
run().catch(e=>{console.error(e.stack?.slice(0,1300));process.exitCode=1;});
