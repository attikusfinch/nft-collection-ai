// Exercise contract permissions, refunds, delayed delivery and content getters.
// No privileged edits to the item, fake ACKs from the item or real accounts.
const assert=require('node:assert/strict');
const {beginCell,Cell,Dictionary,toNano,fromNano}=require('@ton/core');
const {createShardAccount,createEmptyShardAccount}=require('@ton/sandbox');
const {setup,readItem,mintBody}=require('./mint.cjs');
const {check,checkSale}=require('../turbo/mint.cjs');
const {config}=require('../turbo/vm.cjs');
const {higherGas}=require('../turbo/test-studio.cjs');
const {initial}=require('./build.cjs');
const {sample}=require('./upload.cjs');
const {catalog}=require('./words.cjs');
const path=require('node:path'),fs=require('node:fs');
const arg=i=>[{type:'int',value:BigInt(i)}];
const tagged=op=>beginCell().storeUint(op,32).storeUint(17,64);
const text=s=>beginCell().storeUint(0,8).storeStringTail(s).endCell();
const retry=i=>tagged(0x52455452).storeUint(i,64).endCell();
const edit=(s,u)=>tagged(0x45444954).storeRef(text(s)).storeRef(text(u)).endCell();
async function permissions(src) {
  const ctx=await setup(src,{live:true});
  const {parse}=catalog(ctx.model.model.wardrobe);
  const {bc,owner,model,user,addr,price}=ctx;
  const other=await bc.treasury('another-collector');
  const amount=toNano('0.02');
  const get=async(method,args=[])=>(await bc.runGetMethod(addr,method,args)).stackReader;
  const balance=async who=>(await bc.getContract(who)).balance;
  const data=async (who=addr)=>(await bc.getContract(who)).accountState.state.data;
  const submit=async(who,body,value=amount,to=addr,bounce=true)=>
    (await who.send({to,value,bounce,body})).transactions;
  const expectCount=async(minted,ordered)=>{
    const r=await get('get_supply');
    assert.deepEqual([r.readNumber(),r.readNumber(),r.readNumber(),r.readBigNumber()],[minted,ordered,3840,0n]);
  };
  let denied=0,refunded=0;
  const unique=model.model.wardrobe;
  // Open traits (-1) may take any value. The others are exact.
  const matches=labels=>parse(sample,model.model.extra).forEach((v,i)=>assert(v===-1||v===labels[i]));
  async function reject(who,body,exit,value=amount,to=addr){
    const state=await data(to);
    const txs=await submit(who,body,value,to);
    const d=txs[1].description;
    assert.equal(d.computePhase.exitCode,exit,'unexpected exit '+d.computePhase.exitCode+' for '+body.bits.toString());
    assert(d.aborted);
    assert((await data(to)).equals(state));
    denied++;
  }
  async function refund(who,body,value=price){
    const state=await data(),initial=await balance(who.address),held=await balance(addr);
    const txs=await submit(who,body,value,addr,false);
    check(txs);
    const reply=txs[1].outMessages.get(0);
    assert(reply.info.dest.equals(who.address)&&reply.body.equals(Cell.EMPTY));
    assert((await data()).equals(state));
    const net=initial-await balance(who.address);
    assert(net>0n&&net<toNano('0.025'),'unexpected cost of refusal '+fromNano(net));
    assert.equal(await balance(addr),held-(txs[1].description.storagePhase?.storageFeesCollected??0n));
    refunded++;
  }
  try {
    check((await owner.send({to:addr,init:model.init,value:toNano('2'),body:Cell.EMPTY})).transactions);
    const original=await get('get_collection_profile');
    assert(original.readCell().equals(text('Studio Cats Fusion')));
    assert(original.readCell().equals(text('')));
    await reject(user,mintBody(sample),409,price);
    await refund(user,mintBody(sample));
    await reject(other,model.uploads[1],403);
    const wrong=beginCell().storeUint(0x55504c44,32).storeUint(1,256).storeRef(Cell.EMPTY).endCell();
    await reject(other,wrong,403);
    // Anyone can pay for the exact next committed page. The sender never
    // gets a right to replace that page or append an extra one.
    check(await submit(other,model.uploads[0]));
    assert.equal((await get('get_upload_count')).readNumber(),1);
    await reject(other,model.uploads[0],403);
    await reject(user,mintBody(sample),409,price);
    await bc.setShardAccount(addr,createShardAccount({address:addr,code:model.init.code,
      data:model.ready,balance:toNano('2')}));
    await checkSale(ctx);
    await reject(other,model.uploads[0],403);
    const withdraw=tagged(0x57495448).endCell();
    const change=edit('Studio test','https://example.org/cat.png');
    const step=beginCell().storeUint(0x53544550,32).storeUint(0,12).storeUint(0,256).endCell();
    const ack=tagged(0x41434b21).storeUint(0,64).endCell();
    await reject(other,withdraw,401);
    await reject(other,change,401);
    await reject(owner,edit('','https://example.org/cat.png'),410);
    await reject(owner,edit('Example','http://example.org/cat.png'),410);
    await reject(user,step,401);
    await reject(owner,ack,401);
    await reject(other,tagged(0x504e4721).endCell(),400);
    await reject(owner,mintBody(sample),402,price-1n);
    await reject(user,retry(0),405,price);
    await reject(user,mintBody('кот с несуществующим предметом'),404,price);
    await refund(user,mintBody(sample),price-1n);
    await refund(user,mintBody('black white kitten'));
    await refund(user,retry(0));
    for (const request of ['unknown','кот без очков','чёрный белый','chef pirate','up left',
        'wizard beach books','кот в шляпе','кот в городе',...(unique?[]:['а',''])]) {
      await reject(other,mintBody(request),404,price);
      await refund(other,mintBody(request));
    }
    await reject(other,retry(4096),405,price);
    await reject(other,tagged(0x4d494e54).storeStringTail('crown').storeRef(Cell.EMPTY).endCell(),404,price);
    const valid=await get('get_prompt',[{type:'cell',cell:beginCell().storeStringTail(sample).endCell()}]);
    assert.equal(valid.readNumber(),unique?0x3f1342:0x1342);
    check(await submit(owner,change));
    const profile=await get('get_collection_profile');
    assert(profile.readCell().equals(text('Studio test')));
    assert(profile.readCell().equals(text('https://example.org/cat.png')));
    assert((await get('get_admin')).readAddress().equals(owner.address));
    const royalty=await submit(other,tagged(0x693d3950).endCell());
    check(royalty);
    const r=royalty[1].outMessages.get(0).body.beginParse();
    assert.deepEqual([r.loadUint(32),r.loadUint(64),r.loadUint(16),r.loadUint(16)],[0xa8cb00ad,17,5,100]);
    assert(r.loadAddress().equals(owner.address));r.endParse();
    await expectCount(0,0);

    // Let the first message leave the collection. Delay its delivery until
    // a retry has finished and the NFT has passed to a different holder.
    const it=await bc.sendMessageIter(user.transfer([{to:addr,body:mintBody(sample),value:price}]),{allowParallel:true});
    check([(await it.next()).value,(await it.next()).value]);
    await expectCount(0,1);
    assert((await get('is_pending',arg(0))).readBoolean());
    await reject(user,ack,401);
    await reject(owner,step,401);
    await refund(other,retry(0));
    check(await submit(owner,withdraw));
    assert.equal(await balance(addr),toNano('1')+model.budget.item);
    bc.now+=1199;
    await refund(other,retry(0));
    bc.now+=1;
    const normal=(await get('get_cost_bound')).readBigNumber();
    bc.setConfig(higherGas());
    const raised=(await get('get_cost_bound')).readBigNumber();
    assert(raised>price&&normal<=price);
    assert.equal((await get('get_retry_price')).readBigNumber(),raised);
    await refund(user,mintBody(sample));
    await refund(other,retry(0));
    await expectCount(0,1);
    const res=await submit(other,retry(0),raised+toNano('0.0011'));
    check(res);
    bc.setConfig(config);
    await expectCount(1,1);
    const nft=await readItem(ctx,0,user.address);
    matches(nft.labels);
    const transfer=tagged(0x5fcc3d14).storeAddress(other.address).storeAddress(user.address)
      .storeBit(0).storeCoins(0).storeBit(0).endCell();
    await reject(other,transfer,401,amount,nft.item);
    check(await submit(user,transfer,amount,nft.item));
    for await(const tx of it)check([tx]);
    await expectCount(1,1);
    const after=await readItem(ctx,0,other.address);
    assert(after.file.equals(nft.file),'image changed on transfer or delayed delivery');
    await refund(user,retry(0));
    assert((await data()).refs[1].equals(model.ready.refs[1]));
    // Prove that the limit is applied before accepting payment for #3840.
    const edge=initial(model.cfg,model.pages,0n,model.pages.length,{next:3839,minted:3839,unique:model.model.wardrobe});
    await bc.setShardAccount(addr,createShardAccount({address:addr,code:model.init.code,
      data:edge,balance:toNano('2')}));
    check(await submit(user,mintBody(sample),price));
    await expectCount(3840,3840);
    const last=await readItem(ctx,3839,user.address);
    matches(last.labels);
    await reject(user,mintBody(sample),406,price);
    await refund(user,mintBody(sample));
    await expectCount(3840,3840);
    {
      const before=await bc.runGetMethod(nft.item,'get_nft_data',[],{gasLimit:1000000n});
      await bc.setShardAccount(addr,createEmptyShardAccount(addr));
      const solo=await bc.runGetMethod(nft.item,'get_nft_data',[],{gasLimit:1000000n});
      assert(solo.stack[4].cell.equals(before.stack[4].cell));
      assert(solo.gasUsed<1000000n);
    }
    return {model:model.model.meta.sha256,code:model.init.code.hash().toString('hex'),
      denied,refunded,normal:fromNano(normal),raised:fromNano(raised),retryAt:1200,
      limit:3840,transfer:true,lateDelivery:true,standalone:true};
  } finally {user.dispose();}
}
if(require.main===module) {
  const src=process.argv[2];
  permissions(src).then(report=>{
    const dir=src?path.dirname(src):path.join(__dirname,'tmp');
    fs.mkdirSync(dir,{recursive:true});
    fs.writeFileSync(path.join(dir,'permissions.json'),JSON.stringify(report,null,2)+'\n');
    console.log(report);
  }).catch(e=>{console.error(e.stack.slice(0,1700));process.exitCode=1;});
}
module.exports={permissions};
