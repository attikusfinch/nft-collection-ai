// End-to-end check of the testnet page logic against TON Sandbox. A local
// stand-in answers the TON Center methods the page uses. Nothing is broadcast.
// By default the model is installed after 30 uploads. --full sends all pages
// (about ten minutes). --serve <port> exposes the stand-in for a browser run.
import {createRequire} from 'node:module';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import * as core from './testnet-core.mjs';
const require=createRequire(import.meta.url);
const {Cell,Address,beginCell,loadMessage,storeMessage,loadStateInit,contractAddress,internal,toNano}=require('@ton/core');
const {internal:delivered,createShardAccount}=require('@ton/sandbox');
const {chain}=require('../turbo/vm.cjs');
const {build}=require('../diffusion/contract/build.cjs');
const {catalog}=require('../fusion/words.cjs');
const {infer}=require('../diffusion/tvm/infer.js');
const {encode}=require('../fusion/codec.cjs');
const {WalletContractV5R1,WalletContractV4}=require('@ton/ton');
const modelPath=fileURLToPath(new URL('../diffusion/model/scd3.bin',import.meta.url));
const file=name=>readFileSync(new URL('../docs/diffusion/'+name,import.meta.url));
const template=JSON.parse(file('testnet.json'));
export const buyer=new Address(0,Buffer.alloc(32,0x71));
export const account={address:buyer.toRawString(),chain:'-3'};

async function install(net,address,data){
  const account=await net.bc.getContract(address);
  await net.bc.setShardAccount(address,createShardAccount({address,code:account.accountState.state.code,data,balance:account.balance}));
}
export async function network(){
  const bc=await chain();
  bc.verbosity={print:false,blockchainLogs:false,vmLogs:'none',debugLogs:false};
  const pending=[],log=[];
  // Deliver a few queued messages per request, like blocks passing by.
  async function block(limit){
    for(let i=0;pending.length&&i<limit;i++){
      const r=(await (await bc.sendMessageIter(pending.shift(),{allowParallel:true})).next()).value;
      log.push(r);
      for(const m of r.outMessages.values())if(m.info.type==='internal')pending.push(m);
    }
  }
  async function api(method,p,speed=3){
    if(method==='sendBoc'){
      const bytes=Buffer.from(p.boc,'base64');
      assert(bytes.length<=65535,'external message size '+bytes.length);
      const message=loadMessage(Cell.fromBoc(bytes)[0].beginParse());
      assert.equal(message.info.type,'external-in');
      const r=(await (await bc.sendMessageIter(message,{allowParallel:true})).next()).value;
      log.push(r);
      for(const m of r.outMessages.values())pending.push(m);
      return {};
    }
    await block(speed);
    const at=Address.parse(p.address);
    if(method==='getAddressState')return (await bc.getContract(at)).accountState?.type==='active'?'active':'uninitialized';
    assert.equal(method,'runGetMethod');
    let r;
    try{r=await bc.runGetMethod(at,p.method,p.stack.map(([,v])=>({type:'int',value:BigInt(v)})));}
    catch(e){return {exit_code:e.exitCode??-13,stack:[]};}
    return {exit_code:r.exitCode??0,stack:r.stack.map(i=>i.type==='int'?['num',i.value<0n?'-0x'+(-i.value).toString(16):'0x'+i.value.toString(16)]:
      ['cell',{bytes:i.cell.toBoc().toString('base64')}])};
  }
  async function wallet(tx){
    assert.equal(tx.network,'-3');assert.equal(tx.messages.length,1);
    const m=tx.messages[0],to=Address.parseFriendly(m.address);
    assert(to.isTestOnly);
    const init=m.stateInit?loadStateInit(Cell.fromBase64(m.stateInit).beginParse()):undefined;
    if(init)assert(contractAddress(0,init).equals(to.address)&&!to.isBounceable);
    pending.push(delivered({from:Address.parseRaw(tx.from),to:to.address,value:BigInt(m.amount),bounce:to.isBounceable,stateInit:init,
      body:m.payload?Cell.fromBase64(m.payload):Cell.EMPTY}));
  }
  const http=async(url,{body})=>{
    assert(url.startsWith(core.API));
    try{return Response.json({ok:true,result:await api(url.slice(core.API.length),JSON.parse(body))});}
    catch(e){return Response.json({ok:false,error:e.message},{status:500});}
  };
  return {bc,api,http,wallet,block,pending,log};
}
// The wallet request must leave room for the wallet's own envelope.
function walletSize(tx){
  const m=tx.messages[0],messages=[internal({to:Address.parse(m.address),value:BigInt(m.amount),bounce:false,
    init:m.stateInit?loadStateInit(Cell.fromBase64(m.stateInit).beginParse()):undefined,body:m.payload?Cell.fromBase64(m.payload):undefined})];
  const secretKey=require('@ton/crypto').keyPairFromSeed(Buffer.alloc(32,5));
  return [WalletContractV4,WalletContractV5R1].map(W=>{
    const w=W.create({workchain:0,publicKey:secretKey.publicKey});
    return w.createTransfer({seqno:1,secretKey:secretKey.secretKey,messages,sendMode:3}).toBoc().length;
  });
}
async function test(){
  const b=await build(modelPath,buyer);
  assert.equal(b.cal.sha256,template.model);
  const at=core.collectionFor(template,buyer);
  assert(at.equals(b.address),'the browser derives a different collection');
  assert.deepEqual(core.words,catalog(true).factors);
  const pages=await core.checkPages(template,new Uint8Array(file('testnet-model.boc')));
  await assert.rejects(core.checkPages(template,pages.slice().fill(1,0,9)));
  assert.throws(()=>core.deployment(template,{...account,chain:'-239'}));
  assert.throws(()=>core.parseAddress(at.toString()));
  assert(core.parseAddress(at.toString({testOnly:true})).equals(at));
  const net=await network(),rpc=core.toncenter({http:net.http,gap:0});
  const request=core.deployment(template,account),{address}=core.launcherFor(template,buyer);
  console.log('launch request in a V4 and V5 wallet, bytes',walletSize(request));
  await net.wallet(request);await net.block(9);
  assert.equal(await rpc.state(address),'active');
  // A foreign cell cannot use the launcher.
  const alien=beginCell().store(storeMessage({info:{type:'external-in',dest:address,importFee:0n},
    body:beginCell().storeRef(Cell.EMPTY).endCell()})).endCell().toBoc().toString('base64');
  await assert.rejects(rpc.send(alien));
  await rpc.send(core.launchBoc(template,buyer));
  await net.block(9);
  assert.equal(await rpc.state(at),'active');
  assert.equal(await rpc.state(address),'uninitialized');
  // Sandbox runs a message to a deleted account as a no-op, the network drops it.
  const funds=(await net.bc.getContract(at)).balance;
  await rpc.send(core.launchBoc(template,buyer)).catch(()=>{});
  await net.block(9);
  assert.equal((await net.bc.getContract(at)).balance,funds);
  assert.equal((await net.bc.getContract(address)).balance,0n);
  assert((await rpc.price(at))===BigInt(template.price));
  // Stop after a few pages, lose one answer, then resume.
  let seen=0,lost=false;
  assert.equal(await core.upload({rpc,collection:at,template,pages,wait:0,progress:n=>{seen=n;},stopped:()=>seen>=5}),false);
  b.uploads.forEach((c,i)=>assert(c.toBoc().equals(Buffer.from(pages.subarray(template.offsets[i],template.offsets[i+1])))));
  const full=process.argv.includes('--full');
  const flaky={...rpc,send:async boc=>{await rpc.send(boc);if(seen===20&&!lost){lost=true;throw Error('timeout');}}};
  if(!full){
    assert.equal(await core.upload({rpc:flaky,collection:at,template,pages,wait:0,progress:n=>{seen=n;},stopped:()=>seen>=30}),false);
    await install(net,at,b.ready);
  }
  assert(await core.upload({rpc:flaky,collection:at,template,pages,wait:0,progress:n=>{seen=n;if(n%40===0)console.log('page',n,Math.round(process.uptime())+'s');}}));
  assert(lost&&seen===template.count);
  const state=await net.bc.getContract(at);
  assert(state.accountState.state.data.equals(b.ready));
  const reserve=(await net.api('runGetMethod',{address:at.toString({testOnly:true}),method:'get_reserve',stack:[]})).stack[0][1];
  console.log('left after upload',state.balance,'reserve',BigInt(reserve));
  if(full)assert(state.balance>BigInt(reserve)+toNano('0.1'));
  // Every single trait, a full request and an empty one are understood.
  const choices=[Array(6).fill(-1),[3,11,7,4,7,1]];
  core.words.forEach((list,i)=>list.forEach((_,j)=>choices.push(Array.from({length:6},(_,k)=>k===i?j:-1))));
  // The contract's own parser is compared with this JS one by the prompt suite.
  for(const traits of choices)assert.deepEqual(catalog(true).parse(core.promptFor(traits),true),traits);
  for(const traits of choices.slice(0,3)){
    const cell=beginCell().storeStringTail(core.promptFor(traits)).endCell();
    const got=(await net.bc.runGetMethod(at,'get_prompt',[{type:'cell',cell}])).stackReader.readNumber();
    assert(got>=0,core.promptFor(traits));
  }
  const price=await rpc.price(at);
  const time=label=>console.log(label,Math.round(process.uptime())+'s');
  time('prompts');
  // Two orders at once: a random one and a fully specified one.
  await net.wallet(core.mintRequest(account,at,price,Array(6).fill(-1)));
  await net.wallet(core.mintRequest(account,at,price,[2,1,0,0,2,0]));
  await net.block(2);
  assert.deepEqual(await rpc.supply(at),{minted:0,next:2,cap:3840,active:2});
  const order=await rpc.order(at,1);
  assert(order.buyer.equals(buyer));assert(await rpc.pending(at,1));assert.equal(await rpc.nft(at,1),null);
  while(net.pending.length)await net.block(40);
  assert.deepEqual(await rpc.supply(at),{minted:2,next:2,cap:3840,active:0});
  for(const i of [0,1]){
    const nft=await rpc.nft(at,i);
    assert(nft.owner.equals(buyer)&&!await rpc.pending(at,i));
    const labels=['Coat','Accessory','Setting','View','Neckwear','Style'].map((k,j)=>core.words[j].indexOf(nft.attributes.find(a=>a.trait_type===k).value));
    if(i)assert.deepEqual(labels,[2,1,0,0,2,0]);
    assert(Buffer.from(nft.webp).equals(encode(await infer(b.model,labels,nft.seed))));
  }
  time('two mints');
  // The same traits are refused with a refund and create no order.
  await net.wallet(core.mintRequest(account,at,price,[2,1,0,0,2,0]));
  while(net.pending.length)await net.block(9);
  assert.equal((await rpc.supply(at)).next,2);
  time('refusal');
  // Drop a segment, wait and continue with the retry button's request.
  await net.wallet(core.mintRequest(account,at,price,Array(6).fill(-1)));
  await net.block(9);net.pending.length=0;
  const paused=await rpc.order(at,2);
  net.bc.now+=core.RETRY_AFTER+1;
  await net.wallet(core.retryRequest(account,at,2,paused.seed,await rpc.retryPrice(at,2)));
  while(net.pending.length)await net.block(40);
  assert((await rpc.nft(at,2)).owner.equals(buyer));
  console.log('Launch, upload with resume, two parallel mints, refusal and retry passed');
}
// The proxy used by the browser run: POST /api/v2/<method> and /wallet.
async function serve(port){
  const net=await network();
  const b=await build(modelPath,buyer);
  const {createServer}=await import('node:http');
  let queue=Promise.resolve();
  createServer((req,res)=>{
    const parts=[];
    req.on('data',d=>parts.push(d)).on('end',()=>{queue=queue.then(async()=>{
      let answer;
      try{
        const body=JSON.parse(Buffer.concat(parts));
        if(req.url==='/install')await install(net,b.address,b.ready);
        net.bc.now=Math.floor(Date.now()/1000);
        answer={ok:true,result:req.url==='/install'?{}:req.url==='/wallet'?await net.wallet(body)??{}:await net.api(req.url.split('/').at(-1),body,12)};
      }catch(e){answer={ok:false,error:e.message};}
      res.writeHead(answer.ok?200:500,{'Content-Type':'application/json','Access-Control-Allow-Origin':'*'}).end(JSON.stringify(answer));
    });});
  }).listen(port,'127.0.0.1',()=>console.log('Sandbox stand-in on',port));
}
const at=process.argv.indexOf('--serve');
if(at>0)await serve(Number(process.argv[at+1]));else await test();
