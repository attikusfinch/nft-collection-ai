// Sequential signed W5 purchases. No direct writes to counters, seeds,
// balances or metadata. Persist a public shard account every 32 sales.
// Rotate throwaway Sandbox wallets at checkpoints and keep no keys on disk.
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const {createHash}=require('node:crypto');
const {beginCell,Cell,contractAddress,storeShardAccount,loadShardAccount,fromNano,toNano}=require('@ton/core');
const {payer,check}=require('../turbo/mint.cjs');
const {setup,mintBody,readItem}=require('./mint.cjs');
const {render,hash}=require('./model.cjs');
const {describe,parse}=require('./words.cjs');
const {line,compare}=require('./line.cjs');
const {config}=require('../turbo/vm.cjs');
const hex=c=>c.hash().toString('hex');
const total=xs=>xs.reduce((a,b)=>a+b,0n);
const delta=tx=>tx.inMessage.info.value.coins-tx.totalFees.coins-
  total(tx.outMessages.values().map(m=>m.info.value.coins+m.info.forwardFee));
const stats=xs=>{
  const v=xs.map(x=>BigInt(x)).sort((a,b)=>Number(a-b));
  return {min:fromNano(v[0]),mean:fromNano(total(v)/BigInt(v.length)),max:fromNano(v.at(-1)),total:fromNano(total(v))};
};
const chunk=32;
function request(i,model) {
  // Multiplication by 103 permutes the 1,280 primary requests. No two
  // consecutive buyers get the same prompt. All views occur equally often.
  const p=(i*103+777)%1280;
  const y=[Math.floor(p/320),Math.floor(p/40)%8,Math.floor(p/5)%8,p%5];
  assert(model.views);
  if(model.extra)y.push((Math.floor(i/1280)+p+Math.floor(p/320))%4,Math.floor(i/1280));
  const text=describe(y,i%2?'ru':'en');
  assert(Buffer.byteLength(text)<=112);
  assert.deepEqual(parse(text,model.extra),y);
  return {text,y};
}
function atomic(file,obj) {
  fs.writeFileSync(file+'.new',JSON.stringify(obj)+'\n');
  fs.renameSync(file+'.new',file);
}
async function purchase(ctx,user,i,floor,full=false,trace=null) {
  const {text,y}=request(i,ctx.model.model);
  const body=mintBody(text);
  const {bc,model,price,addr,budget}=ctx;
  const balance=async a=>(await bc.getContract(a)).balance;
  const before=await balance(user.address);
  const signed=user.transfer([{to:addr,value:price,body}]);
  const t=i===0?await compare({...ctx,user},body,signed):await line(bc,signed);
  if(trace)trace(t);
  assert.equal(t[0].inMessage.info.type,'external-in');
  assert(t[0].inMessage.info.dest.equals(user.address));
  assert(t[1].inMessage.body.equals(body)&&t[1].inMessage.info.value.coins===price);
  check(t);
  assert.equal(t.length,budget.steps+3);
  const item=contractAddress(0,{code:model.item,
    data:beginCell().storeUint(i,64).storeAddress(addr).endCell()});
  const steps=t.slice(1,-2);
  for(const [q,tx] of steps.entries()) {
    assert(tx.inMessage.info.dest.equals(addr));
    assert(tx.inMessage.info.src.equals(q?addr:user.address));
    if(q) {
      const s=tx.inMessage.body.beginParse();
      assert.equal(s.loadUint(32),0x53544550);
      assert.equal(s.loadUint(12),i);
      assert.equal(s.remainingBits,256);
      assert.equal(s.remainingRefs,0);
    }
  }
  assert(t.at(-2).inMessage.info.dest.equals(item));
  assert(t.at(-1).inMessage.info.src.equals(item) && t.at(-1).inMessage.info.dest.equals(addr));
  assert.equal(t.at(-1).outMessages.size,0);
  const nft=await readItem(ctx,i,user.address,full||!i?null:item);
  assert(nft.item.equals(item));
  assert.deepEqual(nft.labels,y);
  const spent=before-await balance(user.address);
  const kept=total(steps.map(delta))+delta(t.at(-1)), reserve=await balance(item);
  const fees=spent-kept-reserve;
  const profile=steps.map(tx=>Number(tx.description.computePhase.gasUsed));
  const gas=profile.reduce((a,b)=>a+b,0),peak=Math.max(...profile);
  assert(gas<=budget.gas&&peak<1000000&&nft.itemRead<1000000);
  assert(spent>=price&&spent<price+toNano('0.001')&&spent<toNano('1'));
  assert(reserve>budget.item-toNano('0.005')&&kept>0n);
  assert(fees>0n&&fees<floor-budget.item+toNano('0.005'));
  return {i,seed:String(nft.seed),y,sha:hash(nft.file).toString('hex'),
    gas,peak,read:nft.itemRead,spent:String(spent),kept:String(kept),reserve:String(reserve),fees:String(fees)};
}
async function refusal(ctx,checkBlock) {
  const {bc,price,addr}=ctx;
  const balance=async a=>(await bc.getContract(a)).balance;
  const user=await payer(bc);
  try {
    const before=await balance(user.address);
    const {transactions:t}=await user.send({to:addr,value:price,body:mintBody('white kitten glasses'),bounce:false});
    check(t);
    assert.equal(t.length,3);
    assert(t[2].inMessage.info.dest.equals(user.address)&&t[2].inMessage.body.equals(Cell.EMPTY));
    await checkBlock();
    const cost=before-await balance(user.address);
    assert(cost>0n&&cost<toNano('0.01'));
    return {requested:3841,transactions:t.length,netCost:fromNano(cost)};
  } finally {user.dispose();}
}
function summarize(ctx,rows,id,floor,shard,refused=null) {
  const {price,budget}=ctx,net=ctx.model.model,limit=rows.length;
  const digest=createHash('sha256');
  const labels=new Set(),primary=new Set(),seen=new Set(),images=new Set();
  for(const [i,r] of rows.entries()) {
    assert.equal(r.i,i);
    assert.equal(Number(BigInt(r.seed)&4095n),i);
    assert.deepEqual(request(i,net).y,r.y);
    labels.add(String(r.y));primary.add(String(r.y.slice(0,4)));
    const file=render(net,r.y,BigInt(r.seed));
    assert.equal(hash(file).toString('hex'),r.sha);
    digest.update(file);
    seen.add(r.seed);images.add(r.sha);
  }
  assert.equal(seen.size,limit);
  assert.equal(images.size,limit);
  assert.equal(primary.size,Math.min(limit,1280));
  if(net.extra)assert.equal(labels.size,limit);
  const result={...id,orders:limit,conditions:labels.size,primary:primary.size,
    seeds:seen.size,files:images.size,sha256:digest.digest('hex'),price:fromNano(price),bound:fromNano(floor),
    transactions:(budget.steps+3)*limit,peakGas:Math.max(...rows.map(r=>r.peak)),
    maxTotalGas:Math.max(...rows.map(r=>r.gas)),minTotalGas:Math.min(...rows.map(r=>r.gas)),
    meanGas:Math.round(rows.reduce((v,r)=>v+r.gas,0)/limit),
    peakItemRead:Math.max(...rows.map(r=>r.read)),stateCells:Number(shard.account.storageStats.used.cells)};
  for(const key of ['spent','fees','kept','reserve']) result[key]=stats(rows.map(r=>r[key]));
  assert.equal(!!refused,limit===3840);
  if(refused) {result.refused=refused;result.transactions+=refused.transactions;}
  return result;
}
function commit(dir,result,rows) {
  const limit=rows.length;
  const filename=limit===3840?'sellout':'sample';
  atomic(path.join(dir,filename+'-orders.json'),rows);
  fs.writeFileSync(path.join(dir,filename+'.json'),JSON.stringify(result,null,2)+'\n');
}
async function sellout(src,limit=3840,resume=false) {
  assert(Number.isInteger(limit)&&limit>0&&limit<=3840);
  const ctx=await setup(src);
  const {bc,model,addr}=ctx;
  const net=model.model;
  const dir=src?path.dirname(src):path.join(__dirname,'tmp');
  fs.mkdirSync(dir,{recursive:true});
  const checkpoint=path.join(dir,limit===3840?'sellout-checkpoint.json':'sample-checkpoint.json');
  const id={tariffs:hex(config),code:hex(model.init.code),ready:hex(model.ready),model:net.meta.sha256};
  const baseline=bc.snapshot();
  const studio=baseline.contracts.find(c=>c.address.equals(addr));
  const balance=async who=>(await bc.getContract(who)).balance;
  const initial=await balance(addr);
  const floor=(await bc.runGetMethod(addr,'get_cost_bound')).stackReader.readBigNumber();
  const rows=[];
  const restore=async (account,lt)=>{
    await bc.loadFrom({...baseline,lt,transactions:[],contracts:[{...studio,account}]});
    assert.equal((await bc.getContract(addr)).lastTransactionLt,account.lastTransactionLt);
  };
  const checkBlock=async()=>{
    const supply=(await bc.runGetMethod(addr,'get_supply')).stackReader;
    assert.deepEqual([supply.readNumber(),supply.readNumber(),supply.readNumber(),supply.readBigNumber()],
      [rows.length,rows.length,3840,0n]);
    const shard=(await bc.getContract(addr)).account;
    const state=shard.account.storage.state.state;
    assert(state.code.equals(model.init.code));
    assert.equal(state.data.refs.length,2);
    assert(state.data.refs[0].equals(model.cfg) && state.data.refs[1].equals(model.ready.refs[1]));
    assert(shard.account.storageStats.used.cells<65536n);
    assert.equal(await balance(addr),initial+total(rows.map(r=>BigInt(r.kept))));
    return shard;
  };
  if(resume && fs.existsSync(checkpoint)) {
    const c=JSON.parse(fs.readFileSync(checkpoint,'utf8'));
    assert.deepEqual(c.id,id);
    assert(c.rows.length%chunk===0 && c.rows.length<=limit);
    const state=Cell.fromBase64(c.state);
    assert.equal(hex(state),c.hash);
    await restore(loadShardAccount(state.beginParse()),BigInt(c.lt));
    rows.push(...c.rows);
    await checkBlock();
    console.log('resuming',rows.length,'valid orders');
  }
  const start=Date.now(),begin=rows.length;
  ctx.user.dispose();
  while(rows.length<limit) {
    const user=await payer(bc);
    try {
      for(let j=0;j<chunk&&rows.length<limit;j++) {
        const i=rows.length;
        rows.push(await purchase(ctx,user,i,floor,j===chunk-1||i===limit-1));
        if(!(rows.length%16)||rows.length===limit)console.log('minted',rows.length,'of',limit,
          'in',Math.round((Date.now()-start)/1000),'seconds');
      }
    } finally {user.dispose();}
    const current=await checkBlock();
    if(rows.length%chunk===0) {
      const state=beginCell().store(storeShardAccount(current)).endCell();
      atomic(checkpoint,{id,rows,lt:String(bc.lt),state:state.toBoc().toString('base64'),hash:hex(state)});
      if(rows.length<limit)await restore(current,bc.lt);
    }
  }
  const shard=await checkBlock();
  const refused=limit===3840?await refusal(ctx,checkBlock):null;
  const result=summarize(ctx,rows,id,floor,shard,refused);
  commit(dir,result,rows);
  console.log('new orders',rows.length-begin,'seconds',(Date.now()-start)/1000);
  return result;
}
if(require.main===module) {
  const src=process.argv.find(t=>t.endsWith('.bin'));
  const limit=Number(process.argv.find(t=>t.startsWith('--limit='))?.slice(8)??3840);
  sellout(src,limit,process.argv.includes('--resume')).then(r=>console.log(r)).catch(e=>{
    console.error(e.stack.slice(0,2000));process.exitCode=1;
  });
}
module.exports={request,sellout,purchase,refusal,summarize,commit,atomic,hex,chunk};
