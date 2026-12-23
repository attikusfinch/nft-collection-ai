// Rehearse loading all model pages, issuing an item and paying storage fees.
// Only an in-memory Sandbox chain and ephemeral payer are used.
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const {toNano,fromNano,Cell,beginCell}=require('@ton/core');
const {setup,mint}=require('./mint.cjs');
const {check,checkSale,payer}=require('../turbo/mint.cjs');
const {config}=require('../turbo/vm.cjs');
const DEPLOY_VALUE=toNano('1.2'),PAGE_VALUE=toNano('0.004');
const sample='Серый котёнок в шляпе ковбоя среди роз смотрит влево';
const storage=c=>{
  const {cells,bits}=c.account.account.storageStats.used;
  return {cells:Number(cells),bits:Number(bits)};
};
function batches(pages) {
  const groups=[];
  let size=0;
  for(const [i,c] of pages.entries()) {
    const bytes=c.toBoc().length+160;
    assert(bytes<64000);
    if(!i||size+bytes>64000) {groups.push([]);size=0;}
    groups.at(-1).push(c);
    size+=bytes;
  }
  return groups;
}
const example='Рыжий кот в короне в библиотеке с бабочкой смотрит влево, 3D';
async function upload(src,text) {
  const ctx=await setup(src,{live:true});
  const {model,bc,owner,addr,user}=ctx;
  const signer=await payer(bc);
  const balance=async a=>(await bc.getContract(a)).balance;
  const data=async()=>(await bc.getContract(addr)).accountState.state.data;
  try {
    const start=await balance(signer.address);
    const init=signer.transfer([{to:addr,init:model.init,value:DEPLOY_VALUE,body:Cell.EMPTY}]);
    const deploy=await bc.sendMessage(init);
    check(deploy.transactions);
    assert.equal(deploy.transactions.length,2);
    assert(model.init.data.equals(await data()));
    const spentDeploy=start-await balance(signer.address);
    const setupCost=spentDeploy-await balance(addr);
    const groups=batches(model.uploads);
    let count=0,peak=0,largest=0;
    for (const batch of groups) {
      const m=signer.transfer(batch.map(body=>({body,to:addr,value:PAGE_VALUE})));
      const envelope=beginCell().store(require('@ton/core').storeMessage(m)).endCell();
      largest=Math.max(largest,envelope.toBoc().length);
      const {transactions:t}=await bc.sendMessage(m);
      check(t);
      assert.equal(t.length,batch.length+1);
      for(const tx of t.slice(1)) {
        assert(tx.inMessage.info.dest.equals(addr));
        peak=Math.max(peak,Number(tx.description.computePhase.gasUsed));
      }
      count+=batch.length;
      assert.equal((await bc.runGetMethod(addr,'get_upload_count')).stackReader.readNumber(),count);
    }
    assert((await data()).equals(model.ready));
    const state=storage(await bc.getContract(addr));
    const invested=start-await balance(signer.address), funding=await balance(addr);
    const fees=invested-funding;
    assert.equal(count,model.pages.length);
    assert(largest<=65535 && state.cells<65536 && funding>toNano('1'));
    console.log('uploaded',count,'pages in',groups.length,'batches. Fees',fromNano(fees));
    await checkSale(ctx);
    const result=await mint(ctx,text??(model.model.wardrobe?'Рыжий кот в цилиндре с жемчугом среди роз анфас, рисунок':model.model.extra?example:sample));
    const item=result.nft.item;
    const after=storage(await bc.getContract(addr)), nft=storage(await bc.getContract(item));
    const before=await balance(owner.address);
    const tx=await owner.send({to:addr,value:toNano('0.02'),body:
      beginCell().storeUint(0x57495448,32).storeUint(9,64).endCell()});
    check(tx.transactions);
    assert(tx.transactions[1].outMessages.get(0).info.dest.equals(owner.address));
    assert.equal(await balance(addr),toNano('1'));
    const payout=await balance(owner.address)-before;
    assert(payout>0n);
    bc.now+=30*86400;
    const rent=async target=>{
      const res=await owner.send({to:target,value:toNano('0.001'),body:Cell.EMPTY});
      check(res.transactions);
      return res.transactions[1].description.storagePhase.storageFeesCollected;
    };
    const rent30=await rent(addr),itemRent30=await rent(item);
    const report={tariffs:config.hash().toString('hex'),code:model.init.code.hash().toString('hex'),
      itemCode:model.item.hash().toString('hex'),model:model.model.meta.sha256,
      ready:model.ready.hash().toString('hex'),state,after,nft,
      deployment:{pages:count,signatures:groups.length+1,largest,peak,spent:fromNano(invested),
        deployFees:fromNano(setupCost),uploadFees:fromNano(fees-setupCost),fees:fromNano(fees),funding:fromNano(funding)},
      mint:result.result,storage:{payout:fromNano(payout),rent30:fromNano(rent30),itemRent30:fromNano(itemRent30),
        collectionDays:Number(toNano('1')*30n/rent30),itemDays:Number(toNano(result.result.item)*30n/itemRent30)}};
    return {report,file:result.nft.file};
  } finally {
    signer.dispose();
    user.dispose();
  }
}
if(require.main===module) {
  const src=process.argv[2];
  upload(src).then(({report,file})=>{
    const dir=src?path.dirname(src):path.join(__dirname,'tmp');
    fs.mkdirSync(dir,{recursive:true});
    fs.writeFileSync(path.join(dir,'upload.json'),JSON.stringify(report,null,2)+'\n');
    fs.writeFileSync(path.join(dir,file[0]===255?'mint.jpg':'mint.webp'),file);
    console.log(report);
  }).catch(e=>{console.error(e.stack.slice(0,1800));process.exitCode=1;});
}
module.exports={upload,batches,sample,example,DEPLOY_VALUE,PAGE_VALUE};
