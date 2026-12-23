// Interleave independent signed W5 orders. Do not special-case the collection
// code or run the mint as a getter. Each next() executes one real transaction.
const {setup,payer,mintBody,check,readItem}=require('./mint.cjs');
const {Cell,toNano,fromNano,beginCell}=require('@ton/core');
const {queue,ordinal}=require('./weights.cjs');
const assert=require('node:assert/strict');

async function burst(opts) {
  const ctx=await setup({...opts,studio:true});
  const {bc,model,price,addr,owner}=ctx;
  const balance=async a=>(await bc.getContract(a)).balance;
  const supply=async()=>{
    const {stackReader:r}=await bc.runGetMethod(addr,'get_supply');
    return [r.readNumber(),r.readNumber(),r.readNumber()];
  };
  const usage=async()=>Number((await bc.getContract(addr)).account.account.storageStats.used.cells);
  const users=[ctx.user];
  const capacity=8;
  const requests=opts.subset?Array(capacity).fill(20):[20,10,18,32,33,45,62,255];
  requests.push(20);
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
      if(model.student&&(model.checksums||model.gif||model.webp||model.jpeg)){
        assert.equal(s.loadUint(32),0x494e4954);
        assert.equal(s.loadUint(64),row.i);
        assert(!message.info.dest.equals(addr));
      } else {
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
  assert(after.bits.equals(model.ready.bits)&&after.refs.length===2);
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
    const {theme,seed,item}=await readItem(ctx,i,user.address);
    if(requested<128)assert.equal(requested,theme);
    const pair=theme+'/'+seed;
    assert(!seen.has(pair));seen.add(pair);
    if(opts.subset&&!model.freeSeeds)assert.equal(queue[ordinal(theme)].indexOf(seed)>>2,i>>2);
    assert(spent>=price&&spent<toNano('1'));
    paid+=spent;items+=await balance(item);
    outputs.push({i,theme,seed,tx,gas,spent:fromNano(spent)});
  }
  const kept=await balance(addr)-afterWithdrawal+beforeWithdrawal-initial;
  const fees=paid-items-kept;
  const result={code:model.init.code.hash().toString('hex'),full:!opts.subset,
    capacity,pendingCells,peakCells,peakGas,paid:fromNano(paid),items:fromNano(items),fees:fromNano(fees),
    collection:fromNano(kept),extraOrderFees:fromNano(excess),earlyRetryFees:fromNano(retryCost),outputs};
  console.log(result);
  assert(kept>0n&&peakCells<65536&&peakGas<1000000);
  return result;
}
if(require.main===module){
  const {options,probeSubset,save}=require('./options.cjs');
  const opts=options();
  assert(opts.studio);
  if(process.argv.includes('--probe'))probeSubset(opts);
  burst(opts).then(report=>save(opts,'burst',report)).catch(e=>{console.error(e.stack.slice(0,1450));process.exitCode=1;});
}
module.exports={burst};
