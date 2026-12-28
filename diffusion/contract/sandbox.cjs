'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path');
const {Cell,Address,beginCell,Dictionary,toNano,storeMessage}=require('@ton/core');
const {internal,createShardAccount}=require('@ton/sandbox');
const {chain,config,probe}=require('../../turbo/vm.cjs');
const {stats}=require('../../turbo/model.cjs');
const {key,breeds,initial,build}=require('./build.cjs');
const {snake,imageData}=require('../../fusion/content.cjs');
const {catalog}=require('../../fusion/words.cjs');
const {infer}=require('../tvm/infer.js');
const {encode}=require('../../fusion/codec.cjs');
const ops={MINT:0x4d494e54,RETR:0x52455452,EXPR:0x45585052,RELY:0x52454c59,
  STEP:0x53544550,ACK:0x41434b21,WITH:0x57495448,PROP:0x50524f50,ACCP:0x41434350,
  PRIC:0x50524943,EDIT:0x45444954,ROYAL:0x693d3950,INIT:0x494e4954,UPLD:0x55504c44};
const tag=op=>beginCell().storeUint(ops[op],32).storeUint(17,64);
const mint=(max,prompt='')=>tag('MINT').storeCoins(max).storeRef(beginCell().storeStringTail(prompt)).endCell();
const retry=(index,max,seed)=>beginCell().storeUint(ops.RETR,32).storeUint(seed,64).storeUint(index,12).storeCoins(max).endCell();
const address=i=>new Address(0,Buffer.alloc(32,i));
const buyer=address(1),other=address(2),admin=address(3);
const coin=toNano;
const normal=coin('0.02');
// Raw Sandbox input skips the originating sender's forwarding action.
// Quote the wire DAG outside its root, including the lump price.
async function forwarding(message) {
  const wire=beginCell().store(storeMessage(message)).endCell();
  const size=stats(wire);
  const {run}=await probe('import "@stdlib/gas-payments"\nget fun forward():int{return calculateForwardFee(0,'+
    (size.bits-wire.bits.length)+','+(size.cells-1)+');}\nfun onInternalMessage(){}');
  return (await run('forward',[])).reader.readBigNumber();
}
function tariff(percent) {
  const d=config.beginParse().loadDictDirect(Dictionary.Keys.Int(32),Dictionary.Values.Cell());
  const s=d.get(21).beginParse(),flat=s.loadBits(144),price=s.loadUintBig(64);
  d.set(21,beginCell().storeBits(flat).storeUint(price*BigInt(100+percent)/100n,64).storeSlice(s).endCell());
  return beginCell().storeDictDirect(d).endCell();
}
function check(t) {
  const d=t.description;
  assert(!d.aborted&&d.computePhase.success&&d.computePhase.gasUsed<=1000000n,
    'exit '+d.computePhase.exitCode+' gas '+d.computePhase.gasUsed+' action '+d.actionPhase?.resultCode+' '+t.vmLogs?.slice(-250));
  return t;
}
const out=(t,i=0)=>t.outMessages.get(i);
const gas=t=>Number(t.description.computePhase.gasUsed);
const dump=(name,obj)=>{
  if(!process.argv.includes('--check')&&!require('node:worker_threads').workerData?.checkOnly)
    fs.writeFileSync(path.join(__dirname,name+'.json'),JSON.stringify(obj,(_,v)=>typeof v==='bigint'?String(v):v,2)+'\n');
};
async function context(b,{data=b.ready,funds=coin('20'),deploy=true}={}) {
  const bc=await chain(),to=b.address;
  bc.verbosity={print:false,blockchainLogs:false,vmLogs:'none',debugLogs:false};
  const get=async(method,args=[],at=to)=>(await bc.runGetMethod(at,method,args.map(v=>v instanceof Cell?
    {type:'cell',cell:v}:{type:'int',value:BigInt(v)}))).stackReader;
  const amount=async(method,...args)=>(await get(method,args)).readBigNumber();
  const account=async(at=to)=>bc.getContract(at);
  const balance=async(at=to)=>(await account(at)).balance;
  const state=async(at=to)=>(await account(at)).accountState.state.data;
  const cells=async()=>Number((await account()).account.account.storageStats.used.cells);
  const install=async(data,balance=funds)=>{
    await bc.setShardAccount(to,createShardAccount({address:to,code:b.init.code,data,balance}));
  };
  if(deploy)await install(data);
  const one=async m=>(await (await bc.sendMessageIter(m,{allowParallel:true})).next()).value;
  const send=(body,value=normal,from=buyer,opts={})=>one(internal({from,to,value,bounce:true,body,...opts}));
  const order=async i=>{
    const r=await get('get_order',[i]);
    return {buyer:r.readAddress(),attrs:r.readNumber(),seed:r.readBigNumber(),updated:r.readNumber(),
      progress:r.readNumber(),segment:r.readNumber(),credit:r.readBigNumber(),checkpoint:r.readCell()};
  };
  const supply=async()=>{const r=await get('get_supply');return Array.from({length:4},()=>r.readNumber());};
  return {bc,b,to,get,amount,account,balance,state,cells,install,one,send,order,supply};
}
async function verify(c,i,owner) {
  const addr=(await c.get('get_nft_address_by_index',[i])).readAddress();
  const r=await c.get('get_nft_data',[],addr);
  assert(r.readBoolean()&&r.readNumber()===i&&r.readAddress().equals(c.to)&&r.readAddress().equals(owner));
  const content=r.readCell();
  assert((await c.get('get_nft_content',[i,content])).readCell().equals(content));
  const s=content.beginParse();assert.equal(s.loadUint(8),0);
  const fields=s.loadDict(Dictionary.Keys.BigUint(256),Dictionary.Values.Cell());
  const attrs=JSON.parse(snake(fields.get(key('attributes'))).subarray(1).toString());
  const traits=Object.fromEntries(attrs.map(a=>[a.trait_type,a.value]));
  const labels=['Coat','Accessory','Setting','View','Neckwear','Style'].map((k,j)=>catalog(true).factors[j].indexOf(traits[k]));
  assert(labels.every(v=>v>=0),JSON.stringify(traits));
  const seed=BigInt(traits.Seed);
  assert.equal(Number(seed&4095n),i);
  assert.equal(traits.Breed,breeds[4*labels[0]+Number(seed>>62n)]);
  const actual=imageData(fields.get(key('image_data')),true);
  assert(actual.equals(encode(await infer(c.b.model,labels,seed))),'wrong WebP '+i);
  return {labels,traits,bytes:actual.length,balance:await c.balance(addr)};
}
const fail=e=>{console.error(e.stack.slice(0,1600));process.exitCode=1;};
module.exports={ops,tag,mint,retry,address,buyer,other,admin,coin,normal,tariff,check,out,gas,dump,context,verify,fail,initial,build,forwarding};
