// A sequential, signed W5 sale. The collection starts at the exact loaded
// state from the compiler. No draw, counter, outstanding order or balance is
// synthesized between mints. Discard historical txs and idle NFTs every 64
// orders to bound Sandbox memory. Persist only a public shard account.
const assert=require('node:assert/strict'),fs=require('node:fs');
const {createHash}=require('node:crypto');
const {Cell,beginCell,contractAddress,loadShardAccount,storeShardAccount,fromNano,toNano}=require('@ton/core');
const {setup,payer,mintBody,check,readAt}=require('./mint.cjs');
const {options,file,save}=require('./options.cjs');
const {themeId,queue}=require('./weights.cjs');
const {expected,imageId}=require('./formats.cjs');
const sha=b=>createHash('sha256').update(b).digest('hex');
const hex=c=>c.hash().toString('hex');
const sum=values=>values.reduce((a,b)=>a+b,0n);
const stats=values=>{
  const v=values.map(x=>BigInt(x)).sort((a,b)=>Number(a-b));
  return {min:fromNano(v[0]),mean:fromNano(sum(v)/BigInt(v.length)),
    max:fromNano(v.at(-1)),total:fromNano(sum(v))};
};
const delta=t=>t.inMessage.info.value.coins-t.totalFees.coins-
  sum(t.outMessages.values().map(m=>m.info.value.coins+m.info.forwardFee));

async function sellout(opts,limit=3840,resume=false) {
  assert(Number.isInteger(limit)&&limit>0&&limit<=3840);
  assert(opts.studio&&opts.student&&(opts.checksums||opts.webp||opts.gif||opts.jpeg)&&!opts.subset&&!opts.onRead);
  const oracle=expected(opts);
  const env=await setup(opts);
  const {addr,bc,model,price}=env;
  const code=hex(model.init.code),ready=hex(model.ready);
  const checkpoint=file(opts,'sellout-checkpoint');
  const baseline=bc.snapshot();
  const balance=async a=>(await bc.getContract(a)).balance;
  const initial=await balance(addr);
  const account=async()=>(await bc.getContract(addr)).account;
  const restore=async(shard,lt)=>{
    const studio=baseline.contracts.find(x=>x.address.equals(addr));
    await bc.loadFrom({...baseline,lt,transactions:[],contracts:[{...studio,account:shard}]});
    assert.equal((await account()).lastTransactionLt,shard.lastTransactionLt);
  };
  const rows=[],refunds=[];
  if(resume&&fs.existsSync(checkpoint)){
    const r=JSON.parse(fs.readFileSync(checkpoint,'utf8'));
    assert.equal(code,r.code);assert.equal(ready,r.ready);
    assert.equal(r.rows.length%64,0);
    assert.equal(r.refunds.length*64,r.rows.length);
    assert(r.rows.length<=limit);
    const c=Cell.fromBase64(r.state);
    assert.equal(hex(c),r.hash);
    await restore(loadShardAccount(c.beginParse()),BigInt(r.lt));
    rows.push(...r.rows);refunds.push(...r.refunds);
  }
  env.user.dispose();
  const floor=(await bc.runGetMethod(addr,'get_cost_bound')).stackReader.readBigNumber();
  const checkBlock=async()=>{
    const completed=rows.length;
    const supply=(await bc.runGetMethod(addr,'get_supply')).stackReader;
    assert.equal(supply.readNumber(),completed);
    assert.equal(supply.readNumber(),completed);
    assert.equal(supply.readNumber(),3840);
    let sold=0n;
    for(let i=0;i<Math.floor(completed/64);i++)sold|=1n<<BigInt(themeId(i));
    assert.equal(supply.readBigNumber(),sold);
    const shard=await account();
    const curr=shard.account.storage.state.state.data;
    assert.equal(curr.refs.length,2);
    assert(curr.refs[1].equals(model.ready.refs[1]));
    assert(shard.account.storageStats.used.cells<65536n);
    assert.equal(await balance(addr),initial+sum(rows.map(r=>BigInt(r.kept)))+sum(refunds.map(r=>BigInt(r.kept))));
    return shard;
  };
  const start=Date.now(),begin=rows.length;
  if(begin)await checkBlock();
  while(rows.length<limit){
    const o=rows.length/64,theme=themeId(o);
    const user=await payer(bc);
    const seen=new Set();
    try {
      for(let j=0;j<64&&rows.length<limit;j++){
        const i=rows.length;
        const before=await balance(user.address);
        const {transactions:t}=await user.send({to:addr,value:price,body:mintBody(theme)});
        check(t);
        assert.equal(t.length,4);
        const message=t[1].outMessages.get(0);
        assert(t[1].inMessage.info.dest.equals(addr)&&t[1].inMessage.info.src.equals(user.address));
        const item=message.info.dest;
        const data=beginCell().storeUint(i,64).storeAddress(addr).endCell();
        const expected=contractAddress(0,{code:model.sale.refs[0],data});
        assert(expected.equals(item));
        assert(t[2].inMessage.info.dest.equals(item));
        assert(t[3].inMessage.info.src.equals(item)&&t[3].inMessage.info.dest.equals(addr));
        assert.equal(t[3].outMessages.size,0);
        const r=await readAt(env,i,user.address,item,j!==63);
        assert.equal(r.theme,theme);
        if(model.freeSeeds){
          assert.equal(r.seed&3,j>>4);
          const start=j&~3;
          assert(queue[o].slice(start,start+4).some(seed=>seed>>>15===r.seed>>>15));
        }else assert.equal(queue[o].indexOf(r.seed)>>2,j>>2);
        assert(!seen.has(r.seed));seen.add(r.seed);
        const spent=before-await balance(user.address);
        const kept=delta(t[1])+delta(t[3]);
        const reserve=await balance(item);
        const fees=spent-kept-reserve;
        const gas=Number(t[1].description.computePhase.gasUsed);
        assert(gas<=model.budget.gas&&gas<1000000&&r.itemGetGas<1000000);
        assert(spent>=price&&spent<price+toNano('0.001')&&spent<toNano('1'));
        assert(reserve>model.budget.item-toNano('0.005')&&kept>0n);
        assert(fees>0n&&fees<floor-model.budget.item+toNano('0.005'));
        rows.push({i,theme,seed:r.seed,sha:sha(r.png),gas,itemGas:r.itemGetGas,
          spent:String(spent),kept:String(kept),reserve:String(reserve),fees:String(fees)});
        if(!(rows.length%16))console.log('minted',rows.length,'of',limit,'seconds',Math.round((Date.now()-start)/1000));
      }
      if(seen.size===64){
        const before=await balance(user.address);
        const requested=rows.length===3840?255:theme;
        const {transactions:t}=await user.send({to:addr,value:price,body:mintBody(requested),bounce:false});
        check(t);
        assert.equal(t.length,3);
        assert(t[2].inMessage.info.dest.equals(user.address)&&t[2].inMessage.body.equals(Cell.EMPTY));
        const cost=before-await balance(user.address);
        assert(cost>0n&&cost<toNano('0.01'));
        refunds.push({requested,cost:String(cost),kept:String(delta(t[1]))});
      }
    } finally {user.dispose();}
    const current=await checkBlock();
    if(rows.length%64===0){
      const snapshot=beginCell().store(storeShardAccount(current)).endCell();
      const state=snapshot.toBoc().toString('base64');
      const data={code,ready,rows,refunds,lt:String(bc.lt),state,hash:hex(snapshot)};
      fs.writeFileSync(checkpoint+'.new',JSON.stringify(data));
      fs.renameSync(checkpoint+'.new',checkpoint);
      if(rows.length<limit)await restore(current,bc.lt);
    }
  }
  const bySeed=new Map(rows.map(r=>[r.theme+'/'+r.seed,r.sha]));
  assert.equal(bySeed.size,limit);
  // Recheck resumed blocks too. Fresh seeds need a digest over the actual
  // draws in mint order. A fixed edition uses the canonical queue order.
  const hash=createHash('sha256');
  if(model.freeSeeds){
    const slots=new Set();
    for(const [index,r] of rows.entries()){
      const o=index>>>6,j=index&63,round=j>>>4,start=j&~3;
      assert.equal(r.i,index);
      assert.equal(r.theme,themeId(o));
      assert.equal(r.seed&3,round);
      assert(queue[o].slice(start,start+4).some(s=>s>>>15===r.seed>>>15));
      slots.add([r.theme,round,r.seed>>>15].join('/'));
      const picture=oracle(r.theme,r.seed);
      assert.equal(sha(picture),r.sha);
      hash.update(picture);
    }
    assert.equal(slots.size,limit);
  }else for(const [o,row] of queue.entries())for(const seed of row){
    const theme=themeId(o),actual=bySeed.get(theme+'/'+seed);
    if(!actual)continue;
    const png=oracle(theme,seed);
    assert.equal(actual,sha(png));
    hash.update(png);
  }
  const result={code,ready,orders:rows.length,unique:new Set(bySeed.values()).size,refused:refunds.length,
    transactions:4*rows.length+3*refunds.length,sha256:hash.digest('hex'),
    price:fromNano(price),bound:fromNano(floor),minGas:Math.min(...rows.map(r=>r.gas)),
    meanGas:Math.round(rows.reduce((v,r)=>v+r.gas,0)/rows.length),peakGas:Math.max(...rows.map(r=>r.gas)),
    peakItemGet:Math.max(...rows.map(r=>r.itemGas)),stateCells:Number((await account()).account.storageStats.used.cells)};
  for(const field of ['spent','fees','kept','reserve'])result[field]=stats(rows.map(r=>r[field]));
  if(refunds.length)result.refundFees=stats(refunds.map(r=>r.cost));
  if(model.freeSeeds){
    result.draws=rows.map(r=>r.seed);
    result.hashOrder='mint';
    result.rounds=Math.floor(rows.length/16);
  }
  if(limit===3840){
    if(!model.freeSeeds)assert.equal(result.sha256,require('./fixtures.json')[imageId(opts)]);
    assert.equal(result.unique,3840);assert.equal(result.refused,60);
    save(opts,'sellout',result);
  }else save(opts,'sellout-sample',result);
  console.log('New orders',rows.length-begin,'seconds',(Date.now()-start)/1000);
  return result;
}
if(require.main===module){
  const limit=Number(process.argv.find(x=>x.startsWith('--limit='))?.split('=')[1]??3840);
  sellout(options(),limit,process.argv.includes('--resume')).then(({draws,...r})=>console.log(r)).catch(e=>{
    console.error(e.stack?.slice(0,1600));process.exitCode=1;});
}
module.exports={sellout};
