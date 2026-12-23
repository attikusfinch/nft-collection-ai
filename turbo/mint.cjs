// End-to-end TON Sandbox test. W5 signatures use throwaway in-memory keys.
// No RPC or real account is used. Transient probes never write release data.
const fs=require('node:fs'),assert=require('node:assert/strict');
const {randomBytes}=require('node:crypto');
const {keyPairFromSeed}=require('@ton/crypto');
const {createShardAccount}=require('@ton/sandbox');
const {beginCell,contractAddress,Cell,Dictionary,toNano,fromNano,internal}=require('@ton/core');
const {build}=require('./model.cjs');
const {collection}=require('./collection.cjs');
const {chain}=require('./vm.cjs');
const {format,expected}=require('./formats.cjs');
const {snake}=require('./test-lanes.cjs');
const {ordinal,queue}=require('./weights.cjs');
const {key}=require('../variety/collection.cjs');
const {options,probeSubset,file,save}=require('./options.cjs');
function check(txs) {
  for(const [i,t] of txs.entries()){
    const d=t.description;
    if(d.aborted||d.computePhase?.type==='skipped'||d.actionPhase?.resultCode||d.actionPhase?.skippedActions)
      throw Error('tx '+i+' exit '+d.computePhase?.exitCode+' gas '+d.computePhase?.gasUsed+
        ' action '+d.actionPhase?.resultCode+' '+(t.vmLogs?.slice(-500)||''));
  }
}
async function payer(bc){
  const {walletFor,signed}=await import('../web/w5-core.mjs');
  const key=keyPairFromSeed(randomBytes(32)),w=walletFor(key.publicKey,'-3');
  await bc.setShardAccount(w.address,createShardAccount({address:w.address,...w.init,balance:toNano('100')}));
  let seqno=0;
  function transfer(messages){
    return signed(w,key.secretKey,{messages:messages.map(internal)},seqno++,bc.now+180).message;
  }
  return {address:w.address,transfer,send:message=>bc.sendMessage(transfer([message])),
    dispose:()=>key.secretKey.fill(0)};
}
async function setup(options={}) {
  const bc=await chain();
  const owner=await bc.treasury('owner');
  const user=options.treasury?await bc.treasury('collector'):await payer(bc);
  const model=options.model||await build(owner.address,options);
  const {address:gen,init,ready}=model;
  const {budget,studio}=model;
  const {price}=budget;
  const col=studio?init:await collection(owner.address,gen,budget);
  const addr=contractAddress(0,col);
  const ctx={bc,owner,user,model,gen,addr,price,budget,col};
  if(!studio)check((await owner.send({to:addr,init:col,value:toNano('0.7'),body:Cell.EMPTY})).transactions);
  if(!options.live){
    await bc.setShardAccount(gen,createShardAccount({address:gen,code:init.code,data:ready,balance:toNano('2')}));
  } else if(studio) return ctx;
  await checkSale(ctx);
  return ctx;
}
async function checkSale({bc,addr,price,owner,model}){
  if(model.studio){
    const floor=(await bc.runGetMethod(addr,'get_cost_bound')).stackReader.readBigNumber();
    assert(price>=floor,'mint counter disabled by fee guard: '+fromNano(floor));
  }
  assert.equal((await bc.runGetMethod(addr,'get_mint_price')).stackReader.readBigNumber(),price);
  const royalties=(await bc.runGetMethod(addr,'royalty_params')).stackReader;
  assert.equal(royalties.readNumber(),5);
  assert.equal(royalties.readNumber(),100);
  assert(royalties.readAddress().equals(owner.address));
}
function mintBody(theme) {
  return beginCell().storeUint(0x4d494e54,32).storeUint(3,64).storeUint(theme,8).endCell();
}
const scenes=['lying','sitting','standing','on the Moon','eating',null,'pirate','chef','DJ',
  'in the library','in a flower basket','in the snow','Crown of Dawn','Star Mage','Orbit Keeper',
  'Sunflowers','Cowboy','Pumpkin Night','Scholar','Rose Garden','Cardboard Castle'];
const coats=['white','black','ginger'];
async function readItem({bc,addr,model},index,buyer){
  const arg=[{type:'int',value:BigInt(index)}];
  const item=(await bc.runGetMethod(addr,'get_nft_address_by_index',arg)).stackReader.readAddress();
  assert.equal((await bc.runGetMethod(addr,'is_pending',arg)).stackReader.readBoolean(),false);
  return readAt({bc,addr,model},index,buyer,item);
}
async function readAt({bc,addr,model},index,buyer,item,skipIdentity=false){
  const arg=[{type:'int',value:BigInt(index)}];
  const getter=await bc.runGetMethod(item,'get_nft_data',[],{gasLimit:1000000n});
  const nft=getter.stackReader;
  assert.equal(nft.readNumber(),-1);
  assert.equal(nft.readNumber(),index);
  assert(nft.readAddress().equals(addr));
  assert(nft.readAddress().equals(buyer));
  const individual=nft.readCell();
  // The full sale verifies the identity collection getter once per block.
  assert(!skipIdentity||!model.onRead);
  const get=skipIdentity?null:await bc.runGetMethod(addr,'get_nft_content',
    [...arg,{type:'cell',cell:individual}],{gasLimit:1000000n});
  const content=get?get.stackReader.readCell():individual;
  if(!model.onRead)assert(content.equals(individual));
  else assert.equal(individual.bits.length,39);
  const meta=content.beginParse();
  assert.equal(meta.loadUint(8),0);
  const values=meta.loadDict(Dictionary.Keys.BigUint(256),Dictionary.Values.Cell());
  const read=name=>{
    const s=values.get(key(name)).beginParse();
    assert.equal(s.loadUint(8),0);
    return s;
  };
  const attrs=JSON.parse(read('attributes').loadStringTail());
  assert.deepEqual(attrs.map(a=>a.trait_type),['Seed','Scene','Coat']);
  const scene=scenes.indexOf(attrs[1].value),coat=coats.indexOf(attrs[2].value);
  assert(scene>=0&&scene!==5&&coat>=0);
  const theme=scene*3+coat,seed=Number(attrs[0].value);
  assert.equal(read('name').loadStringTail(),'Studio Cats #'+index);
  if(!model.freeSeeds)assert(queue[ordinal(theme)].includes(seed));
  const s=read('image_data');
  const png=snake(s.asCell());
  assert.equal(png.compare(expected(model)(theme,seed)),0,'NFT image differs from the scalar model');
  assert(s.asCell().depth()<512);
  return {item,png,theme,seed,itemGetGas:Number(getter.gasUsed),getGas:Number(get?.gasUsed??0),depth:s.asCell().depth(),description:read('description').loadStringTail()};
}
async function mint(ctx,request,index=0) {
  const {bc,user,model,gen,addr,price,budget}=ctx;
  const balance=async a=>(await bc.getContract(a)).balance;
  const pre=await balance(user.address),initial=await balance(addr),held=await balance(gen);
  const {transactions:t}=await user.send({to:addr,value:price,body:mintBody(request)});
  check(t);
  const {item,png,theme,seed,itemGetGas,getGas,depth,description}=await readItem(ctx,index,user.address);
  const q=t[1].outMessages.get(0).body.beginParse();
  if(model.studio){
    const first=q.loadUint(32);
    if(first===0x53544550)assert.equal(q.loadUint(12),index);
    else {assert.equal(first,0x494e4954);assert.equal(q.loadUint(64),index);}
  } else {
    assert.equal(t[1].outMessages.get(0).info.value.coins,budget.forward);
    assert.equal(q.loadUint(32),0x41555241);
    assert.equal(q.loadUint(8),theme);
    assert.equal(q.loadUint(19),seed);
    assert.equal(q.loadUintBig(64),BigInt(index));
  }
  if(request<128)assert.equal(theme,request);
  else if(request!==255)assert.equal(Math.floor(theme/3),request-128);
  const spent=pre-await balance(user.address), kept=await balance(addr)-initial,reserve=await balance(item);
  const fees=spent-kept-reserve;
  const after=(await bc.getContract(gen)).accountState.state.data;
  if(model.studio) {
    assert(after.bits.equals(model.ready.bits));
    assert.equal(after.refs.length,2);
    assert(after.refs[1].equals(model.ready.refs[1]),'model changed');
  } else {
    assert.equal(await balance(gen),held);
    assert(after.equals(model.ready),'job cleanup differs');
  }
  const steps=t.filter(tx=>tx.inMessage?.info.dest?.equals(gen)&&!tx.inMessage.info.src?.equals(item));
  const profile=steps.map(tx=>Number(tx.description.computePhase.gasUsed));
  const supply=(await bc.runGetMethod(addr,'get_supply')).stackReader;
  assert.equal(supply.readNumber(),index+1);
  assert.equal(supply.readNumber(),index+1);
  assert.equal(supply.readNumber(),3840);
  const result={
    full:!model.subset,studio:model.studio,open:model.open,student:model.student,portable:model.portable,onRead:model.onRead,freeSeeds:model.freeSeeds,gif:!!model.gif,webp:!!model.webp,delta:!!model.delta,jpeg:!!model.jpeg,...(model.jpeg32?{jpeg32:true}:{}),checksums:model.checksums,
    bound:model.studio?fromNano((await bc.runGetMethod(addr,'get_cost_bound')).stackReader.readBigNumber()):null,
    wallet:user.transfer?'W5R1':'treasury',theme,seed,description,
    gas:profile.reduce((a,b)=>a+b,0),getGas,itemGetGas,peak:Math.max(...profile),profile,
    transactions:t.length,generatorSteps:profile.length,
    generatorForwardFees:fromNano(steps.reduce((a,b)=>a+(b.description.actionPhase?.totalFwdFees??0n),0n)),
    price:fromNano(price),spent:fromNano(spent),walletFees:fromNano(spent-price),
    collection:fromNano(kept),item:fromNano(reserve),
    fees:fromNano(fees),depth,[format(model).toLowerCase()+'Bytes']:png.length,sha256:require('node:crypto').createHash('sha256').update(png).digest('hex')};
  assert(spent>=price&&spent<price+toNano('0.01'));
  assert(result.peak<1000000&&itemGetGas<1000000&&getGas<1000000);
  if(model.studio){
    assert(result.gas<=budget.gas);
    assert(result.generatorSteps<=budget.steps);
    assert(fees<=toNano(result.bound)-budget.item+toNano('0.005'));
  }
  assert(kept>0n,'net collection balance '+fromNano(kept));
  assert(reserve>budget.item-toNano('0.005'));
  if(price<toNano('1'))assert(spent<=toNano('1'));
  return {result,png};
}
async function main(){
  const argv=process.argv.slice(2);
  const flag=s=>argv.includes('--'+s);
  const theme=+(argv.find(x=>/^\d+$/.test(x))||20);
  const opts={...options(argv),treasury:flag('treasury')};
  if(flag('probe'))probeSubset(opts,theme);
  if(flag('one'))opts.budget={price:toNano('1')};
  const ctx=await setup(opts);
  console.log(opts.subset?'Probe with partial dictionary':'Full model',ctx.model.size);
  const {result,png}=await mint(ctx,theme).finally(()=>ctx.user.dispose?.());
  console.log(result);
  const label='mint-'+theme+'-'+result.price;
  fs.writeFileSync(file(opts,label,format(opts).toLowerCase()),png);
  save(opts,label,result);
}
if(require.main===module)main().catch(e=>{console.error(e.stack.slice(0,1400));process.exitCode=1;});
module.exports={mint,setup,check,checkSale,collection,mintBody,readItem,readAt,payer};
