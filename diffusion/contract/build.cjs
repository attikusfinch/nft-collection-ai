'use strict';
const fs=require('node:fs'),path=require('node:path');
const assert=require('node:assert/strict');
const {Address,beginCell,contractAddress,Dictionary,toNano}=require('@ton/core');
const {compileTolk,LOCAL_ADMIN,probe}=require('../../turbo/vm.cjs');
const {dictionary,uploadsFor,stats}=require('../../turbo/model.cjs');
const {lexicon}=require('../../fusion/lexicon.cjs');
const {load,signature}=require('./calibrate.cjs');
// 16 free bitmaps, 960 receipt groups with three optional child cells.
const archiveCells=(2*16-1)+(2*960-1)+3*960;
const read=file=>fs.readFileSync(path.resolve(__dirname,file),'utf8');
const key=s=>BigInt('0x'+require('node:crypto').createHash('sha256').update(s).digest('hex'));
const breeds=['Snow White','White Patches','White Persian','Siamese',
  'Jet Black','Tuxedo','Black Longhair','Charcoal Tabby',
  'Ginger Tabby','Orange Bicolor','Red Longhair','Apricot Cream',
  'Silver Tabby','British Shorthair','Grey Bicolor','Smoky Silver'];
function metadata() {
  const src=read('../../fusion/Metadata.tolk');
  const at='val a1=attribute("Seed".beginParse(),seed.toDecimalString().beginParse(),a2);';
  assert(src.includes(at));
  return src.replace('Studio Cats Fusion #','Studio Cats #').replace(at,
    'val breeds=array<slice> ['+breeds.map(x=>JSON.stringify(x)+'.beginParse()').join(',')+'];\n'+
    '    val breed=attribute("Breed".beginParse(),breeds.get(((attrs>>6)&3)*4+(seed>>62)),a2);\n'+
    '    '+at.replace(',a2)',',breed)'));
}
function initial(cfg,pages,expected,price,{next=0,minted=next,taken=null}={}) {
  const ledger=beginCell().storeDict(taken).storeBit(0).storeBit(0).endCell();
  return beginCell().storeUint(pages.length,16).storeUint(expected,256).storeUint(next,12)
    .storeUint(minted,12).storeUint(0,4).storeCoins(price).storeCoins(0).storeAddress(null)
    .storeRef(cfg).storeDict(dictionary(pages)).storeBit(0).storeRef(ledger).endCell();
}
function params(cal,cells,bits) {
  let total=0;
  // Per-cut maximum over every expert, then allow for escrow accounting,
  // dictionary operations, a self-message and the last NFT envelope.
  const gas=[...cal.gas,0].map((g,i)=>g?g+(i===cal.gas.length-1?60000:24000):0);
  for(let i=gas.length-1;i>=0;i--)gas[i]=total+=gas[i];
  assert(total<2**32);
  const lookup=[];
  for(let i=0;i<gas.length;i+=8){
    const block=gas.slice(i,i+8).reduceRight((v,g)=>(v<<32n)|BigInt(g),0n);
    lookup.push('if(k<'+(i+8)+'){return ('+block+'>>((k&7)*32))&4294967295;}');
  }
  return `const ITEM_VALUE=50000000
const ARCHIVE_CELLS=${archiveCells}
const STATE_BITS=${bits}
const STATE_CELLS=${cells}
const HAS_WARDROBE=true
const HAS_VIEW=true
const HAS_EXTRA=true
const CHUNKED_IMAGE=true
const FRAME_SIZE=128
fun remainingGas(k:int):int {
    ${lookup.join('\n    ')}
    throw 408;
}`;
}
async function build(src,owner=LOCAL_ADMIN,snapshot) {
  assert(Address.isAddress(owner)&&owner.workChain===0&&owner.hash.some(Boolean));
  const cal=snapshot?.cal??JSON.parse(read('calibration.json'));
  const {model,spec,sha256}=snapshot??load(src);
  assert.equal(sha256,cal.sha256,'calibration belongs to a different export');
  const {pages}=spec;
  assert.equal(signature(spec,cal.cuts),cal.signature,'run calibrate.cjs for this export');
  const files={...spec.schedule(cal.cuts),'Metadata.tolk':metadata(),'Prompt.tolk':read('../../fusion/Prompt.tolk'),
    'Unique.tolk':read('../../fusion/Unique.tolk'),'Fees.tolk':read('Fees.tolk'),'Parameters.tolk':params(cal,65536,65536*1023)};
  const compile=async()=> (await compileTolk(read('Collection.tolk'),files)).code;
  const draft=await compile();
  const {code:item}=await compileTolk(read('../../Item.tolk'));
  const fields=Dictionary.empty(Dictionary.Keys.BigUint(256),Dictionary.Values.Cell());
  for(const [name,value] of Object.entries({name:'Studio Cats',description:'128x128 neural kitten portraits generated and stored on TON.'}))
    fields.set(key(name),beginCell().storeUint(0,8).storeStringTail(value).endCell());
  const profile=beginCell().storeUint(0,8).storeDict(fields).endCell();
  const cfg=beginCell().storeAddress(owner).storeRef(item).storeRef(profile).storeRef(lexicon(true)).endCell();
  const {hash,uploads}=uploadsFor(pages);
  const {run}=await probe('import "Fees"\nget fun amount():int{return costBound();}\nfun onInternalMessage(){}',files);
  const bound=(await run('amount',[])).reader.readBigNumber();
  const price=((bound+9999999n)/10000000n)*10000000n;
  assert(price<=toNano('5'));
  const ready=initial(cfg,pages,0n,price);
  const measured=stats(draft,ready);
  // 255 bitmap nodes, 15 order nodes plus eight full checkpoints and
  // room for profile edits, replacing the sizing literals and root growth.
  const extra=255+15+8*(1+Math.max(cal.job,590))+32;
  const cells=measured.cells+extra,bits=measured.bits+1023*extra;
  files['Parameters.tolk']=params(cal,cells,bits);
  const code=await compile();
  const init={code,data:initial(cfg,[],hash,price)};
  const size=stats(code,ready);
  assert(size.cells+extra-16<=cells && size.bits+1023*(extra-16)<=bits);
  const capacity={fixed:size.cells,cells,archiveCells,withArchive:cells+archiveCells,depth:size.depth,price,bound};
  if(cells+archiveCells>=65536 || size.depth>=512)
    throw Object.assign(Error('Collection state too large with eight jobs and archive: '+capacity.withArchive+' cells, depth '+size.depth),{capacity});
  assert(uploads.every(c=>c.toBoc().length<=63000&&c.depth()<500));
  return {model,cal,pages,cfg,init,item,address:contractAddress(0,init),ready,price,bound,uploads,size,cells,bits,owner,capacity};
}
if(require.main===module)build(process.argv[2]).then(b=>console.log(b.size,b.cells,b.bits,b.bound,b.price,b.pages.length))
  .catch(e=>{console.error(e.stack.slice(0,2000));process.exitCode=1;});
module.exports={build,initial,key,breeds,archiveCells};
