// Interleave independent signed W5 orders. Do not special-case the collection
// code or run the mint as a getter. Each next() executes one real transaction.
const {setup,mintBody,readItem}=require('./mint.cjs');
const {payer,check}=require('../turbo/mint.cjs');
const {Cell,toNano,fromNano,beginCell}=require('@ton/core');
const {catalog}=require('./words.cjs');
const fs=require('node:fs'),path=require('node:path');
const assert=require('node:assert/strict');

async function burst(src) {
  const ctx=await setup(src);
  const {parse}=catalog(ctx.model.model.wardrobe);
  const {bc,model,price,addr,owner}=ctx;
  const balance=async a=>(await bc.getContract(a)).balance;
  const supply=async()=>{
    const {stackReader:r}=await bc.runGetMethod(addr,'get_supply');
    return [r.readNumber(),r.readNumber(),r.readNumber()];
  };
  const usage=async()=>Number((await bc.getContract(addr)).account.account.storageStats.used.cells);
  const users=[ctx.user];
  const capacity=8;
  const requests=['Серый котик в короне на фоне подсолнухов смотрит влево',
    'чёрный повар в библиотеке вверх','рыжий пират в снегу','silver wizard on the beach',
    'белый кот в наушниках среди тыкв смотрит вправо','black kitten with glasses neon city',
    'orange cowboy in a garden among roses','white kitten in space tilted',
    'white kitten in space tilted'];
  if(model.model.wardrobe)requests.splice(0,4,
    'ginger santa with pearls in a library tilted illustration',
    'чёрный кот в венке с банданой в снегу фото',
    'silver kitten in a top hat with lei on a beach facing left',
    'белый кот в шапке с сердечком в космосе мультик');
  const orders=[];
  const initial=await balance(addr);
  let peakCells=await usage(),peakGas=0;
  for(const [i,theme] of requests.entries()){
    const user=i?await payer(bc):users[0];
    if(i)users.push(user);
    const before=await balance(user.address);
    const msg=user.transfer([{to:addr,value:price,body:mintBody(theme),bounce:i!==capacity}]);
    const it=await bc.sendMessageIter(msg,{allowParallel:true});
    const row={i,theme,before,it,gas:0,tx:0,user};
    orders.push(row);
  }
  async function advance(row){
    const {done,value:t}=await row.it.next();
    if(done){row.done=true;return;}
    try{check([t]);}catch(e){throw Error('order '+row.i+' tx '+row.tx+' '+e.message);}
    row.tx+=1;
    const used=Number(t.description.computePhase.gasUsed);
    peakGas=Math.max(peakGas,used);
    row.gas+=used;
    return t;
  }
  for(const row of orders) {
    await advance(row);
    const t=await advance(row);
    assert(t.inMessage.info.dest.equals(addr));
    const message=t.outMessages.get(0);
    if(row.i<capacity){
      const s=message.body.beginParse();
      {
        assert(message.info.dest.equals(addr));
        assert.equal(s.loadUint(32),0x53544550);
        assert.equal(s.loadUint(12),row.i);
      }
    } else {
      assert(message.info.dest.equals(row.user.address));
      assert(message.body.equals(Cell.EMPTY));
    }
  }
  const pendingCells=await usage();
  peakCells=Math.max(peakCells,pendingCells);
  assert.deepEqual(await supply(),[0,capacity,3840]);
  // Retry of an active job must return the remaining payment to the payer.
  const beforeRetry=await balance(users[0].address);
  const retry=beginCell().storeUint(0x52455452,32).storeUint(2,64).storeUint(0,64).endCell();
  const early=await users[0].send({to:addr,value:price,body:retry});
  check(early.transactions);
  const retryCost=beforeRetry-await balance(users[0].address);
  assert(retryCost>0n&&retryCost<toNano('0.01'));
  assert.deepEqual(await supply(),[0,capacity,3840]);
  const extraFromRetry=await balance(addr)-initial;
  // A withdrawal during generation cannot consume any job's funds.
  const beforeWithdrawal=await balance(addr);
  const withdrawal=await owner.send({to:addr,value:toNano('0.02'),
    body:beginCell().storeUint(0x57495448,32).storeUint(1,64).endCell()});
  check(withdrawal.transactions);
  assert(withdrawal.transactions[1].outMessages.get(0).info.dest.equals(owner.address));
  const afterWithdrawal=await balance(addr);
  assert.equal(afterWithdrawal,toNano('1')+BigInt(capacity)*model.budget.item);
  assert.equal(beforeWithdrawal-initial,extraFromRetry);
  for(let wave=0;orders.some(x=>!x.done);wave++){
    assert(wave<40);
    for(const row of (wave&1?orders:[...orders].reverse()))if(!row.done)await advance(row);
    const cells=await usage();
    if(cells>peakCells)peakCells=cells;
    if(!(wave%4))console.log('round',wave,'cells',cells,'peak gas',peakGas);
  }
  assert.deepEqual(await supply(),[capacity,capacity,3840]);
  const after=(await bc.getContract(addr)).accountState.state.data;
  assert(after.refs.length===(model.model.wardrobe?3:2) && after.refs[0].equals(model.cfg));
  assert(after.refs[1].equals(model.ready.refs[1]));
  let paid=0n,items=0n,excess=0n;
  const seen=new Set(),outputs=[];
  for(const {i,user,before,theme:requested,tx,gas} of orders){
    const spent=before-await balance(user.address)-(i===0?retryCost:0n);
    user.dispose();
    if(i===capacity){
      excess=spent;
      assert(excess>0n&&excess<toNano('0.01'));
      continue;
    }
    const {labels,seed,item}=await readItem(ctx,i,user.address);
    const values=parse(requested,model.model.extra);
    for(let j=0;j<values.length;j++)if(values[j]>=0)assert.equal(labels[j],values[j]);
    assert(!seen.has(seed));seen.add(seed);
    assert(spent>=price&&spent<toNano('1'));
    paid+=spent;items+=await balance(item);
    outputs.push({i,labels,seed:String(seed),tx,gas,spent:fromNano(spent)});
  }
  const kept=await balance(addr)-afterWithdrawal+beforeWithdrawal-initial;
  const fees=paid-items-kept;
  const result={code:model.init.code.hash().toString('hex'),model:model.model.meta.sha256,
    capacity,pendingCells,peakCells,peakGas,paid:fromNano(paid),items:fromNano(items),fees:fromNano(fees),
    collection:fromNano(kept),extraOrderFees:fromNano(excess),earlyRetryFees:fromNano(retryCost),outputs};
  console.log(result);
  assert(kept>0n&&peakCells<65536&&peakGas<1000000);
  return result;
}
if(require.main===module) {
  const src=process.argv[2];
  burst(src).then(report=>{
    const dir=src?path.dirname(src):path.join(__dirname,'tmp');
    fs.mkdirSync(dir,{recursive:true});
    fs.writeFileSync(path.join(dir,'burst.json'),JSON.stringify(report,null,2)+'\n');
  }).catch(e=>{console.error(e.stack.slice(0,1550));process.exitCode=1;});
}
module.exports={burst};
