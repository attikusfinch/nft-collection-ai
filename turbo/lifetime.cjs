// Exercise actual storage charging and TEP-62 transfers against cfg.boc.
// Only the clock advances. Neither balances nor NFT state are patched.
const assert=require('node:assert/strict');
const {beginCell,Cell,toNano,fromNano}=require('@ton/core');
const {setup,mint,readItem,check}=require('./mint.cjs');
const {name,options,save}=require('./options.cjs');
const day=86400;
const reserve=toNano('0.01'); // Item.tolk keeps at least this much after a transfer.
const op=(tag,id)=>beginCell().storeUint(tag,32).storeUint(id,64);
async function exercise(opts){
  assert(opts.studio&&!opts.subset);
  const ctx=await setup(opts);
  const {bc,addr,model,owner,user}=ctx;
  try{
    const collector=await bc.treasury('next-owner');
    const balance=async a=>(await bc.getContract(a)).balance;
    const {png,result}=await mint(ctx,20);
    const first=await readItem(ctx,0,user.address);
    const item=first.item;
    const used=(await bc.getContract(item)).account.account.storageStats.used;
    const itemState={cells:Number(used.cells),bits:Number(used.bits)};
    const start=bc.now;
    const advance=d=>{assert(d*day>=bc.now-start);bc.now=start+d*day;};
    const withdrawal=await owner.send({to:addr,value:toNano('0.02'),body:op(0x57495448,0).endCell()});
    check(withdrawal.transactions);
    assert.equal(await balance(addr),toNano('1'));
    const state=async to=>(await bc.getContract(to)).accountState.state.data;
    const initial=await state(addr);
    const funding=[],transfers=[];
    async function fund(d,to,by,amount){
      advance(d);
      const before=await balance(to);
      const {transactions:t}=await by.send({to,value:toNano(amount),body:Cell.EMPTY,bounce:false});
      check(t);
      assert.equal(t.length,2);
      const rent=t[1].description.storagePhase.storageFeesCollected;
      const after=await balance(to);
      assert(rent>0n&&t[1].totalFees.coins>=rent);
      assert.equal(after,before+toNano(amount)-t[1].totalFees.coins);
      assert((await state(addr)).equals(initial));
      funding.push({day:d,dest:to.equals(addr)?'collection':'item',value:amount,
        before:fromNano(before),rent:fromNano(rent),balance:fromNano(after)});
    }
    async function transfer(d,from,to){
      advance(d);
      const before=await balance(item);
      const forward=toNano('0.002'),value=toNano('0.03');
      const payload=beginCell().storeUint(d,32).endCell();
      const body=op(0x5fcc3d14,d).storeAddress(to.address).storeAddress(from.address)
        .storeBit(0).storeCoins(forward).storeBit(1).storeRef(payload).endCell();
      const {transactions:t}=await from.send({to:item,value,body});
      check(t);
      assert.equal(t.length,4);
      const tx=t[1],after=await balance(item);
      const rent=tx.description.storagePhase.storageFeesCollected;
      assert(rent>0n&&before>=rent);
      assert.equal(after,before-rent>reserve?before-rent:reserve);
      const notice=tx.outMessages.get(0),reply=tx.outMessages.get(1);
      assert(notice.info.dest.equals(to.address)&&reply.info.dest.equals(from.address));
      assert.equal(notice.info.value.coins,forward);
      const n=notice.body.beginParse();
      assert.equal(n.loadUint(32),0x05138d91);
      assert.equal(n.loadUint(64),d);
      assert(n.loadAddress().equals(from.address)&&n.loadBit()&&n.loadRef().equals(payload));
      n.endParse();
      const r=reply.body.beginParse();
      assert.equal(r.loadUint(32),0xd53276db);
      assert.equal(r.loadUint(64),d);
      r.endParse();
      const current=await readItem(ctx,0,to.address);
      assert(current.png.equals(png)&&item.equals(current.item));
      assert.equal(current.seed,first.seed);
      const replenished=after-(before-rent);
      const cost=value-forward-reply.info.value.coins-replenished;
      assert(cost>0n&&cost<toNano('0.005'));
      transfers.push({day:d,prior:fromNano(before),rent:fromNano(rent),
        replenished:fromNano(replenished),balance:fromNano(after),itemFees:fromNano(cost),
        excessSent:fromNano(reply.info.value.coins)});
    }
    // A one-TON withdrawal floor alone is not multi-year funding. These
    // deliberate payments keep the collection alive on the same tariff.
    await fund(90,addr,collector,'4');
    await fund(365,addr,owner,'5');
    await transfer(365,user,collector);
    await fund(730,addr,owner,'5');
    await transfer(730,collector,user);
    // An unrelated wallet can prepay storage without obtaining ownership.
    await fund(760,item,collector,'0.03');
    await transfer(1095,user,collector);
    await fund(1095,addr,owner,'4');
    const supply=(await bc.runGetMethod(addr,'get_supply')).stackReader;
    assert.deepEqual([supply.readNumber(),supply.readNumber(),supply.readNumber(),supply.readBigNumber()],[1,1,3840,0n]);
    assert((await state(addr)).equals(initial));
    const totals=rows=>fromNano(rows.reduce((v,r)=>v+toNano(r.rent),0n));
    return {variant:name(opts),code:model.init.code.hash().toString('hex'),
      itemCode:model.sale.refs[0].hash().toString('hex'),startBalance:result.item,
      seed:result.seed,itemState,days:1095,collectionRent:totals(funding.filter(r=>r.dest==='collection')),
      itemRent:totals([...transfers,...funding.filter(r=>r.dest==='item')]),
      transfers,funding,immutableImage:true};
  }finally{user.dispose();}
}
if(require.main===module){
  const opts=options();
  exercise(opts).then(r=>{console.log(r);save(opts,'lifetime',r);})
    .catch(e=>{console.error(e.stack?.slice(0,1600));process.exitCode=1;});
}
module.exports={exercise};
