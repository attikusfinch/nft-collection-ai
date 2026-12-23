// Boundary-state tests without rendering 3,839 earlier images. The last
// orders execute the production decoder, NFT init and acknowledgement.
const {setup,mintBody,readItem,check}=require('./mint.cjs');
const {themeId,repeat,ordinal,queue}=require('./weights.cjs');
const {beginCell,Dictionary,toNano,fromNano}=require('@ton/core');
const {createShardAccount,createEmptyShardAccount}=require('@ton/sandbox');
const assert=require('node:assert/strict');

const THEMES=repeat(60,themeId);
const mask=ids=>ids.reduce((n,id)=>n|(1n<<BigInt(id)),0n);
const arg=i=>[{type:'int',value:BigInt(i)}];
function preload(model,counts) {
  const free=THEMES.filter(i=>counts(i)<64);
  const draws=Dictionary.empty(Dictionary.Keys.Uint(8),Dictionary.Values.BigUint(36));
  let count=0;
  for(const theme of THEMES){
    const n=counts(theme);
    assert(Number.isInteger(n)&&n>=0&&n<=64);
    if(n)draws.set(theme,(BigInt(n)<<16n)|BigInt((1<<(n%4))-1));
    count+=n;
  }
  const sc=model.sale.beginParse(),owner=sc.loadAddress(),unused=sc.loadAddress();
  const sale=beginCell().storeAddress(owner).storeAddress(unused).storeUint(count,64)
    .storeCoins(model.budget.price).storeRef(model.sale.refs[0]).storeRef(model.sale.refs[1])
    .storeUint(count,32).storeBit(0).storeDict(draws).endCell();
  const data=beginCell().storeUint(model.pages.length,16).storeUint(0,256)
    .storeUint(free.length,6).storeUint(mask(free),63).storeRef(sale)
    .storeBit(1).storeRef(model.ready.refs[1]).storeBit(0).endCell();
  return {data,count,sold:mask(THEMES)^mask(free)};
}
async function boundary(opts) {
  const env=await setup({...opts,studio:true}),{bc,user,model,addr,price}=env;
  const state=async()=>(await bc.getContract(addr)).accountState.state.data;
  const balance=async who=>(await bc.getContract(who)).balance;
  const supply=async()=>{
    const r=(await bc.runGetMethod(addr,'get_supply')).stackReader;
    return [r.readNumber(),r.readNumber(),r.readNumber(),r.readBigNumber()];
  };
  async function set(n) {
    const {data,count,sold}=preload(model,n);
    await bc.setShardAccount(addr,createShardAccount({address:addr,code:model.init.code,data,balance:toNano('2')}));
    // Independent snapshots may both issue the last index. Clear its local
    // account too, so a previous item's idempotent INIT cannot mask the draw.
    const next=(await bc.runGetMethod(addr,'get_nft_address_by_index',arg(count))).stackReader.readAddress();
    await bc.setShardAccount(next,createEmptyShardAccount(next));
    assert.deepEqual(await supply(),[count,count,3840,sold]);
    return count;
  }
  const res=[];
  async function send(theme,index,expect,extra=0n) {
    const start=await state(),paid=await balance(user.address),before=await balance(addr);
    const argValue=price+extra;
    const {transactions:t}=await user.send({to:addr,value:argValue,body:mintBody(theme),bounce:true});
    if(typeof expect==='number'){
      assert.equal(t[1].description.computePhase.exitCode,expect);
      assert.equal((await state()).equals(start),true);
      assert(await balance(user.address)>paid-toNano('0.01'));
      return;
    }
    check(t);
    const item=await readItem(env,index,user.address);
    if(expect)expect(item);
    const sold=await supply();
    assert.deepEqual(sold.slice(0,3),[index+1,index+1,3840]);
    const spent=paid-await balance(user.address),kept=await balance(addr)-before;
    const fee=spent-kept-await balance(item.item);
    const peak=Math.max(...t.map(tx=>Number(tx.description.computePhase.gasUsed)));
    assert(spent>=price&&spent<price+toNano('0.005'));
    assert(kept>0n&&peak<1000000);
    if(extra>0n)assert(t[1].outMessages.values().some(m=>m.info.dest.equals(user.address)&&
      m.info.value.coins>extra-toNano('0.001')));
    res.push({request:theme,theme:item.theme,seed:item.seed,index,peak,tx:t.length,fees:fromNano(fee),net:fromNano(kept)});
    console.log(res.at(-1));
  }
  const last=62;
  const lastSeed=queue[ordinal(last)][63];
  await set(i=>i===last?63:64);
  await send(20,3839,406);
  await send(134,3839,406);
  await send(255,3839,item=>{
    assert.equal(item.theme,last);
    assert(model.freeSeeds?(item.seed&3)===3:item.seed===lastSeed);
  },toNano('0.1'));
  assert.deepEqual(await supply(),[3840,3840,3840,mask(THEMES)]);
  await send(255,3840,406);
  await send(last,3840,406);
  for(const requested of [last,148,255]){
    const before=await state(),paid=await balance(user.address);
    const {transactions:t}=await user.send({to:addr,value:price,body:mintBody(requested),bounce:false});
    check(t);
    assert.equal(t.length,3);
    assert(t[2].inMessage.info.dest.equals(user.address));
    assert(t[2].inMessage.body.bits.length===0);
    assert((await state()).equals(before));
    const refundCost=paid-await balance(user.address);
    assert(refundCost>0n&&refundCost<toNano('0.01'));
  }
  if(!opts.subset){
    await set(i=>i===55?63:64);
    await send(146,3839,item=>assert.equal(item.theme,55));
    await set(()=>63);
    await send(255,3780,item=>assert(THEMES.includes(item.theme)));
    await set(i=>i===last?0:64);
    await send(148,3776,item=>assert.equal(item.theme,last));
  }
  const i=await set(k=>k===last?1:64);
  await send(15,i,404);
  await send(133,i,404);
  await send(0,i,402,-1n);
  await send(last,i,item=>assert.equal(item.theme,last));
  assert.equal((await bc.runGetMethod(addr,'get_issued',arg(last))).stackReader.readNumber(),2);
  user.dispose();
  return res;
}
if(require.main===module) {
  const {options,probeSubset,save}=require('./options.cjs');
  const opts=options();
  assert(opts.studio);
  if(process.argv.includes('--probe'))probeSubset(opts,62);
  boundary(opts).then(r=>{
    save(opts,'boundary',r);
    console.log('Verified',r.length,'successful mints and rejection boundaries');
  }).catch(e=>{console.error(e.stack.slice(0,1250));process.exitCode=1;});
}
module.exports={boundary,preload};
