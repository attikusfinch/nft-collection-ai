const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {Address,beginCell,contractAddress,Dictionary,toNano}=require('@ton/core');
const {compileTolk,LOCAL_ADMIN}=require('../turbo/vm.cjs');
const {dictionary,uploadsFor,stats}=require('../turbo/model.cjs');
const {key}=require('../variety/collection.cjs');
const {load}=require('./model.cjs');
const {plan}=require('./strategy.cjs');
const {lexicon}=require('./lexicon.cjs');
const read=file=>fs.readFileSync(path.join(__dirname,file),'utf8');
const {expression,pricing,params}=require('./fees.cjs');
function initial(cfg,pages,expected,n,{next=0,minted=0,unique=false}={}) {
  assert(minted<=next && next<=3840);
  const data=beginCell().storeUint(n,16).storeUint(expected,256)
    .storeUint(next,12).storeUint(minted,12).storeRef(cfg)
    .storeDict(dictionary(pages)).storeBit(0);
  if(unique)data.storeBit(0); // No combination has been taken
  return data.endCell();
}
async function build(owner=LOCAL_ADMIN,src,options={}) {
  assert(Address.isAddress(owner) && owner.workChain===0 && owner.hash.some(Boolean));
  const model=load(src);
  const budget=pricing(model);
  const spec=plan(model,options);
  const files={...spec.files,
    'Metadata.tolk':read('Metadata.tolk'),'Prompt.tolk':read('Prompt.tolk'),
    'Ledger.tolk':read(model.wardrobe?'Unique.tolk':'Open.tolk'),
    'Parameters.tolk':params(budget),
    'Fees.tolk':'import "@stdlib/gas-payments"\nimport "network"\nimport "Parameters"\n'+expression
  };
  const {code}=await compileTolk(read('Fusion.tolk'),files);
  const {code:item}=await compileTolk(read('../Item.tolk'));
  const metadata={name:'Studio Cats Fusion',
    description:'Neural kitten portraits in '+model.size+'x'+model.size+'. The TON Virtual Machine draws the image and stores it on each NFT.'};
  const fields=Dictionary.empty(Dictionary.Keys.BigUint(256),Dictionary.Values.Cell());
  for(const [name,value] of Object.entries(metadata))
    fields.set(key(name),beginCell().storeUint(0,8).storeStringTail(value).endCell());
  const profile=beginCell().storeUint(0,8).storeDict(fields).endCell();
  const cfg=beginCell().storeAddress(owner).storeRef(item).storeRef(profile).storeRef(lexicon(model.wardrobe)).endCell();
  const {pages,steps,stages}=spec;
  const {hash,uploads}=uploadsFor(pages);
  const unique=model.wardrobe;
  const init={code,data:initial(cfg,[],hash,0,{unique})};
  const ready=initial(cfg,pages,0n,pages.length,{unique});
  const address=contractAddress(0,init), size=stats(ready,code);
  assert(size.cells<65536 && size.depth<512 && pages.length<1024);
  assert(uploads.every(u=>u.toBoc().length<=63000 && u.depth()<500));
  return {address,model,cfg,item,pages,uploads,metadata,init,ready,budget:{...budget,steps},
    stages,size,studio:true};
}
if(require.main===module)build(LOCAL_ADMIN,process.argv[2]).then(m=>{
  console.log('Sandbox fixture',m.address.toRawString(),m.size,m.budget,m.stages);
}).catch(e=>{console.error(e.stack.slice(0,2200));process.exitCode=1;});
module.exports={build,initial};
