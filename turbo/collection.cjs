// Reuse the capped Studio Cats contract, queue and NFT code. The monetary
// constants are compile-time inputs, never fields in a mint request.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {toNano,Address}=require('@ton/core');
const {collection:assemble}=require('../variety/collection.cjs');
const {compileTolk}=require('./vm.cjs');
const queue=require('../prism/queue.json');

// The forward amount is only used by the separate-generator benchmark.
// Studio sends the remaining funds to itself, preserving other orders.
function policy({studio,open,student,checksums,freeSeeds,onRead,portable,gif,webp,delta,jpeg,jpeg32}){
  if(!studio){
    const [price,forward,item]=student?['0.35','0.32','0.1']:
      open?['0.99','0.97','0.05']:['0.75','0.69','0.1'];
    return {price:toNano(price),forward:toNano(forward),item:toNano(item)};
  }
  // Conservative gas and message allowances for cfg.boc. A rate change
  // that breaks the envelope disables new orders before a seed is drawn.
  if(jpeg32){
    const [price,item,gas]=onRead?['0.018','0.014',38000]:portable?['0.037','0.023',56000]:['0.033','0.019',110000];
    return {price:toNano(price),item:toNano(item),gas,steps:1,freeSeeds:true,onRead:!!onRead,portable:!!portable,jpeg:true,jpeg32:true};
  }
  if(jpeg){
    const [price,item,gas]=onRead?['0.020','0.014',56000]:portable?['0.035','0.022',66000]:['0.038','0.019',180000];
    return {price:toNano(price),item:toNano(item),gas,steps:1,freeSeeds:true,onRead:!!onRead,portable:!!portable,jpeg:true};
  }
  const [price,gas,steps]=onRead?['0.029',80000,1]:portable?['0.049',85000,1]:
    delta?['0.062',350000,1]:gif?['0.11',972000,1]:student?(checksums||webp?['0.099',810000,1]:['0.169',1800000,2]):
    open?(checksums||webp?['0.869',12100000,13]:['0.919',13000000,14]):
    ['0.559',7550000,8];
  return {price:toNano(price),item:toNano(onRead?'0.02':'0.03'),gas,steps,freeSeeds:!!freeSeeds,onRead:!!onRead,portable:!!portable,gif:!!gif,webp:!!webp,delta:!!delta};
}
const files={Collection:'turbo/Separate.tolk',Item:'Item.tolk'};
async function collection(owner,generator,budget,metadata){
  assert([owner,generator].every(a=>Address.isAddress(a)&&a.workChain===0&&a.hash.some(Boolean)));
  const {price,forward,item}=budget;
  assert(typeof price==='bigint'&&typeof forward==='bigint'&&typeof item==='bigint');
  assert(price>=forward+toNano('0.01')&&item>=toNano('0.02'));
  const constants=[
    'const THEME_LIMIT = 64',
    'const GENERATOR_VALUE = '+forward,
    'const ITEM_VALUE = '+item
  ].join('\n');
  const compile=async name=>{
    const src=fs.readFileSync(path.join(__dirname,'..',files[name]),'utf8');
    return (await compileTolk(src,{'Edition.tolk':constants,
      'Order.tolk':fs.readFileSync(path.join(__dirname,'Order.tolk'),'utf8'),
      'Orders.tolk':fs.readFileSync(path.join(__dirname,'Orders.tolk'),'utf8')})).code;
  };
  return assemble(owner,generator,price,metadata,{compile,queue});
}
function studioFiles({item,gas,steps,freeSeeds,onRead,portable,gif,webp,delta,jpeg,jpeg32}){
  for(const row of queue)for(let j=0;j<64;j+=16)
    assert.equal(new Set(row.slice(j,j+16).map(seed=>seed>>>15)).size,16);
  const constants={THEME_LIMIT:64,ITEM_VALUE:item,FREE_SEEDS:freeSeeds,ON_READ:onRead,PORTABLE:portable,NO_PNG_SUMS:!!gif||!!webp,JPEG_SALE:!!jpeg,DELTA_SALE:!!delta,GAS_BUDGET:gas,STEPS:steps};
  return {'Edition.tolk':Object.entries(constants).map(([k,v])=>'const '+k+' = '+v).join('\n')+'\n',
    'Order.tolk':fs.readFileSync(path.join(__dirname,jpeg32?'jpeg32/Order.tolk':'Order.tolk'),'utf8'),
    'Orders.tolk':fs.readFileSync(path.join(__dirname,'Orders.tolk'),'utf8')};
}
async function saleData(owner,code,budget,metadata,files) {
  // Keep the shared Collection encoding. The external-generator field is
  // unused by Studio, which has no incoming PNG opcode or remote target.
  const unused=new Address(0,Buffer.alloc(32));
  let src=fs.readFileSync(path.join(__dirname,'../Item.tolk'),'utf8');
  if(budget.portable||budget.jpeg32&&!budget.onRead){
    // Specialise only the content read. Transfers, sender checks and the ACK
    // path are the exact Item.tolk source used by the existing collection.
    const marker='return (-1, i, parent, data.loadAddress(), data.loadRef());';
    assert.equal(src.split(marker).length,2,'Review the Item getter before compiling a portable NFT');
    const render=fs.readFileSync(path.join(__dirname,budget.jpeg32?'jpeg32/item.tolk':budget.jpeg?'jpeg/portable.tolk':'student/portable.tolk'),'utf8');
    src=render+'\n'+src.replace(marker,'return (-1, i, parent, data.loadAddress(), renderItem(i,data.loadRef()));');
  }
  const item=(await compileTolk(src,files)).code;
  const compile=async name=>name==='Item'?item:code;
  return (await assemble(owner,unused,budget.price,metadata,{compile,queue})).data;
}
module.exports={collection,policy,saleData,studioFiles};
