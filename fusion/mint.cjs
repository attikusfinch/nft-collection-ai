// End-to-end local W5 payment with the actual collection and NFT.
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const {beginCell,Dictionary,Cell,toNano,fromNano}=require('@ton/core');
const {build}=require('./build.cjs');
const {stats}=require('../turbo/model.cjs');
const {storeMessage}=require('@ton/core');
const {render,hash}=require('./model.cjs');
const {setup:setupStudio,check}=require('../turbo/mint.cjs');
const {chain}=require('../turbo/vm.cjs');
const {key}=require('../variety/collection.cjs');
const {imageData,layout}=require('./content.cjs');
const {catalog}=require('./words.cjs');
function mintBody(text) {
  assert(Buffer.byteLength(text)<=112);
  return beginCell().storeUint(0x4d494e54,32).storeUint(0,64).storeBuffer(Buffer.from(text)).endCell();
}
const num=i=>({type:'int',value:BigInt(i)});
async function setup(src,options={}) {
  const owner=(await (await chain()).treasury('owner')).address;
  const model=await build(owner,src,options);
  const ctx=await setupStudio({model,live:options.live,treasury:options.treasury});
  assert(ctx.owner.address.equals(owner));
  return ctx;
}
async function readItem(ctx,index,buyer,known=null) {
  const {bc,addr}=ctx;
  const item=known??(await bc.runGetMethod(addr,'get_nft_address_by_index',[num(index)])).stackReader.readAddress();
  const res=await bc.runGetMethod(item,'get_nft_data');
  const data=res.stackReader;
  assert.equal(data.readNumber(),-1);
  assert.equal(data.readNumber(),index);
  assert(data.readAddress().equals(addr));
  assert(data.readAddress().equals(buyer));
  const raw=data.readCell();
  const full=known?null:await bc.runGetMethod(addr,'get_nft_content',[num(index),{type:'cell',cell:raw}]);
  if (full) {
    assert(raw.equals(full.stackReader.readCell()));
    assert(!(await bc.runGetMethod(addr,'is_pending',[num(index)])).stackReader.readBoolean());
  }
  const s=raw.beginParse();
  assert.equal(s.loadUint(8),0);
  const fields=s.loadDict(Dictionary.Keys.BigUint(256),Dictionary.Values.Cell());
  const get=name=>{
    const value=fields.get(key(name)).beginParse();
    assert.equal(value.loadUint(8),0);
    return value;
  };
  assert.equal(get('name').loadStringTail(),'Studio Cats Fusion #'+index);
  const traits=JSON.parse(get('attributes').loadStringTail());
  const names=['Seed','Coat','Accessory','Setting'];
  if(ctx.model.model.views)names.push('View');
  if(ctx.model.model.extra)names.push('Neckwear','Style');
  assert.deepEqual(traits.map(t=>t.trait_type),names);
  const {factors}=catalog(ctx.model.model.wardrobe);
  const labels=factors.slice(0,names.length-1).map((a,i)=>a.indexOf(traits[i+1].value));
  assert(labels.every(j=>j>=0));
  const seed=BigInt(traits[0].value);
  assert.equal(Number(seed&4095n),index);
  const net=ctx.model.model;
  const file=imageData(fields.get(key('image_data')),layout(net));
  const reference=render(ctx.model.model,labels,seed);
  assert(file.equals(reference),'NFT image differs from scalar generator');
  return {item,file,seed,labels,traits,depth:raw.depth(),itemRead:Number(res.gasUsed),collectionRead:full?Number(full.gasUsed):null};
}
async function mint(ctx,text,index=0) {
  const {bc,addr,user,model,price,budget}=ctx;
  const {parse}=catalog(model.model.wardrobe);
  const parsed=parse(text,model.model.extra);
  const body=mintBody(text);
  const balance=async a=>(await bc.getContract(a)).balance;
  const pre=await balance(user.address), prev=await balance(addr);
  const {transactions}=await user.send({to:addr,value:price,body});
  check(transactions);
  assert.equal(transactions.length,budget.steps+3);
  const nft=await readItem(ctx,index,user.address);
  for(const [i,v] of parsed.entries()) if(v!==-1) assert.equal(v,nft.labels[i]);
  const spent=pre-await balance(user.address), retained=await balance(addr)-prev;
  const attached=await balance(nft.item), fees=spent-retained-attached;
  const floor=(await bc.runGetMethod(addr,'get_cost_bound')).stackReader.readBigNumber();
  const supply=(await bc.runGetMethod(addr,'get_supply')).stackReader;
  assert.equal(supply.readNumber(),index+1);
  assert.equal(supply.readNumber(),index+1);
  assert.equal(supply.readNumber(),3840);
  const after=(await bc.getContract(addr)).accountState.state.data;
  // Settings, weights and, from SCF6 on, the ledger of taken combinations.
  assert.equal(after.refs.length,model.model.wardrobe?3:2);
  assert(after.refs[0].equals(model.cfg));
  assert(after.refs[1].equals(model.ready.refs[1]));
  const trace=transactions.slice(1,-2);
  const profile=trace.map(tx=>Number(tx.description.computePhase.gasUsed));
  for(const [j,t] of trace.entries()) {
    assert(t.inMessage.info.dest.equals(addr));
    if (j) {
      assert(t.inMessage.info.src.equals(addr));
      const bits=t.inMessage.body.beginParse();
      assert.equal(bits.loadUint(32),0x53544550);
      assert.equal(bits.loadUint(12),index);
      assert.equal(bits.remainingBits,256);
      assert.equal(bits.remainingRefs,0);
    }
  }
  const message=trace.at(-1).outMessages.get(0);
  const transport=stats(beginCell().store(storeMessage(message)).endCell());
  assert(transport.bits<=budget.messageBits && transport.cells<=budget.messageCells);
  assert.equal(nft.file.length,budget.fileBytes);
  const gas=profile.reduce((a,b)=>a+b,0);
  const result={wallet:user.transfer?'W5R1':'treasury',text,labels:nft.labels,seed:String(nft.seed),
    transactions:transactions.length,generatorSteps:profile.length,gas,peak:Math.max(...profile),profile,
    bound:fromNano(floor),price:fromNano(price),spent:fromNano(spent),walletFees:fromNano(spent-price),
    fees:fromNano(fees),collection:fromNano(retained),item:fromNano(attached),
    imageBytes:nft.file.length,format:model.model.spectrum?'JPEG':'WebP',size:model.model.size,transport,
    sha256:hash(nft.file).toString('hex'),
    depth:nft.depth,itemRead:nft.itemRead,collectionRead:nft.collectionRead};
  assert(gas<=budget.gas && result.peak<1000000 && price>=floor);
  assert(spent<=toNano('1') && spent>price);
  assert(attached>budget.item-toNano('0.005') && retained>0n);
  assert(fees<=floor-budget.item+toNano('0.005'));
  return {result,nft};
}
async function main() {
  const src=process.argv.find(v=>v.endsWith('.bin'));
  const text=process.argv.find(v=>v.startsWith('--text='))?.slice(7)||'Рыжий котёнок в наушниках на пляже';
  const ctx=await setup(src);
  try {
    const got=await mint(ctx,text);
    const folder=path.join(__dirname,'tmp');
    fs.mkdirSync(folder,{recursive:true});
    fs.writeFileSync(path.join(folder,ctx.model.model.spectrum?'last-mint.jpg':'last-mint.webp'),got.nft.file);
    fs.writeFileSync(path.join(folder,'last-mint.json'),JSON.stringify(got.result,null,2)+'\n');
    console.log(got.result);
  } finally {ctx.user.dispose();}
}
if(require.main===module)main().catch(e=>{console.error(e.stack.slice(0,2000));process.exitCode=1;});
module.exports={mint,setup,mintBody,readItem,num};
