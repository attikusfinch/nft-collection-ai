const fs=require('node:fs'),path=require('node:path');
const {runTolkCompiler}=require('@ton/tolk-js');
const {Blockchain,createShardAccount}=require('@ton/sandbox');
const {Cell,beginCell,Address,contractAddress,toNano}=require('@ton/core');
const config=Cell.fromBoc(fs.readFileSync(path.join(__dirname,'../cfg.boc')))[0];
require('node:assert/strict').equal(config.hash().toString('hex'),require('./fixtures.json').configRoot,
  'The Sandbox tariff snapshot has changed. Measure the price and gas limits again.');
const LOCAL_ADMIN=new Address(0,Buffer.alloc(32,0x38));
async function compileTolk(src,files={}) {
  const r=await runTolkCompiler({entrypointFileName:'main.tolk',fsReadCallback:p=>{
    const s=files[p]??(p==='main.tolk'?src:null);
    if(s==null)throw Error('Unknown import '+p);
    return s;
  }});
  if(r.status==='error')throw Error(r.message);
  return {code:Cell.fromBase64(r.codeBoc64),fift:r.fiftCode};
}
async function chain() {
  const bc=await Blockchain.create({config});
  bc.now=1797639788;
  bc.random=Buffer.alloc(32,11);
  return bc;
}
async function probe(src,files={}) {
  const {code,fift}=await compileTolk(src,files);
  const bc=await chain(), data=Cell.EMPTY;
  const addr=contractAddress(0,{code,data});
  await bc.setShardAccount(addr,createShardAccount({address:addr,code,data,balance:toNano('2')}));
  async function run(method,args,limit=1000000) {
    const stack=args.map(i=>i instanceof Cell?{type:'cell',cell:i}:Array.isArray(i)?
      {type:'tuple',items:i.map(value=>({type:'int',value:BigInt(value)}))}:{type:'int',value:BigInt(i)});
    try{
      const res=await bc.runGetMethod(addr,method,stack,{gasLimit:BigInt(limit)});
      return {gas:Number(res.gasUsed),reader:res.stackReader,stack:res.stack};
    }catch(e){
      console.error(e.message, 'gas',e.gasUsed, e.vmLogs?.slice(-900));
      throw e;
    }
  }
  return {run,fift};
}
module.exports={compileTolk,chain,probe,config,LOCAL_ADMIN};
