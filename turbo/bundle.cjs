// Offline only. A bundle contains W5-compatible unsigned internal message
// bodies and the StateInit. No seed phrase, provider, network access or key.
const {Address,Cell,beginCell,contractAddress,loadStateInit,storeStateInit,toNano,fromNano}=require('@ton/core');
const {createHash}=require('node:crypto');
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {build,studioState}=require('./model.cjs');
const {options,name}=require('./options.cjs');
const {LOCAL_ADMIN,config}=require('./vm.cjs');
const fixtures=require('./fixtures.json');
const PAGE_VALUE=toNano('0.003'),DEPLOY_VALUE=toNano('1');
const hash=buf=>createHash('sha256').update(buf).digest('hex');
const root=cell=>cell.hash().toString('hex');
const boc=cell=>cell.toBoc().toString('base64');
function pack(model,network='sandbox'){
  assert(model.studio&&!model.subset,'Only complete Studio builds can be exported');
  assert(['sandbox','-3','-239'].includes(network));
  assert.equal(root(config),fixtures.configRoot);
  const {budget,init,ready,address,uploads,pages,metadata}=model;
  assert.equal(uploads.length,pages.length);
  const admin=model.sale.beginParse().loadAddress();
  if(network!=='sandbox')assert(!admin.equals(LOCAL_ADMIN),'Fixture owner cannot be used on a network');
  const offsets=[0],pageBytes=[];
  for(let i=0;i<uploads.length;i++){
    assert(pages[i] instanceof Cell);
    const bytes=uploads[i].toBoc();
    assert(bytes.length<=63000,'Upload page exceeds the standalone W5 limit');
    pageBytes.push(bytes);
    offsets.push(offsets.at(-1)+bytes.length);
  }
  const bytes=Buffer.concat(pageBytes);
  const flags=['student','open','checksums','freeSeeds','onRead','portable','gif','webp','delta'];
  if(model.jpeg)flags.push('jpeg');
  if(model.jpeg32)flags.push('jpeg32');
  const manifest={
    format:'studio-cats-turbo-v1',network,owner:admin.toRawString(),variant:name(model),
    options:Object.fromEntries(flags.map(k=>[k,!!model[k]])),
    price:fromNano(budget.price),itemFunding:fromNano(budget.item),metadata,
    deploy:fromNano(DEPLOY_VALUE),perPage:fromNano(PAGE_VALUE),config:root(config),
    address:address.toRawString(),stateInit:boc(beginCell().store(storeStateInit(init)).endCell()),
    code:root(init.code),itemCode:root(model.sale.refs[0]),ready:root(ready),size:model.size,
    count:uploads.length,offsets,sha256:hash(bytes)
  };
  return {manifest,bytes};
}
function decode(manifest,bytes){
  assert.equal(manifest.format,'studio-cats-turbo-v1');
  assert.equal(manifest.config,fixtures.configRoot);
  assert(['sandbox','-3','-239'].includes(manifest.network));
  assert.equal(manifest.variant,name({...manifest.options,studio:true}));
  assert.equal(manifest.deploy,fromNano(DEPLOY_VALUE));
  assert.equal(manifest.perPage,fromNano(PAGE_VALUE));
  const init=loadStateInit(Cell.fromBase64(manifest.stateInit).beginParse());
  const to=contractAddress(0,init);
  assert.equal(to.toRawString(),manifest.address);
  assert.equal(root(init.code),manifest.code);
  const sale=init.data.refs[0].beginParse();
  assert.equal(sale.loadAddress().toRawString(),manifest.owner);
  sale.loadAddress();
  assert.equal(sale.loadUintBig(64),0n);
  assert.equal(sale.loadCoins(),toNano(manifest.price));
  assert.equal(root(sale.loadRef()),manifest.itemCode);
  const {count,offsets}=manifest;
  assert.equal(count,manifest.options.jpeg?125:manifest.options.student?129:manifest.options.open?213:137);
  assert.equal(offsets.length,count+1);
  assert.equal(offsets[0],0);assert.equal(offsets[count],bytes.length);
  assert.equal(hash(bytes),manifest.sha256,'Upload file digest');
  const s=init.data.beginParse();
  assert.equal(s.loadUint(16),0);
  let expected=s.loadBuffer(32);
  const pages=[],contents=[];
  for(let i=0;i<count;i++){
    const start=offsets[i],end=offsets[i+1];
    assert(Number.isInteger(end)&&end>start&&end-start<=63000);
    const list=Cell.fromBoc(bytes.subarray(start,end));
    assert.equal(list.length,1);
    const body=list[0];
    assert(body.hash().equals(expected),'Wrong upload chain at page '+i);
    const b=body.beginParse();
    assert.equal(b.loadUint(32),0x55504c44);
    expected=b.loadBuffer(32);
    contents.push(b.loadRef());b.endParse();
    pages.push({body,size:end-start});
  }
  assert(expected.equals(Buffer.alloc(32)));
  const ready=studioState(init.data.refs[0],contents,0n,count);
  assert.equal(root(ready),manifest.ready,'Uploaded state does not match the commitment');
  return {to,init,pages};
}
async function verify(dir){
  const manifest=JSON.parse(fs.readFileSync(path.join(dir,'manifest.json'),'utf8'));
  const bytes=fs.readFileSync(path.join(dir,'pages.boc'));
  const {to}=decode(manifest,bytes);
  const model=await build(Address.parseRaw(manifest.owner),{...manifest.options,studio:true,cache:true,
    budget:{price:toNano(manifest.price),item:toNano(manifest.itemFunding)},metadata:manifest.metadata});
  const check=pack(model,manifest.network);
  assert.deepEqual(check.manifest,manifest);
  assert(check.bytes.equals(bytes));
  console.log('Rebuilt and verified',manifest.variant,to.toRawString(),manifest.count,'pages');
  return manifest;
}
async function main(){
  const argv=process.argv.slice(2);
  const arg=k=>argv.find(s=>s.startsWith('--'+k+'='))?.slice(k.length+3);
  if(arg('verify'))return verify(arg('verify'));
  const o=options(argv);
  const allowed=['student','open','edition','portable','on-read','free-seeds','gif','webp','delta','jpeg','jpeg32','checksums','dynamic','cache','sandbox'];
  for(const v of argv)assert(allowed.includes(v.slice(2))||/^--(owner|network|price|reserve|out|name|image)=.+$/.test(v),'Unknown option '+v);
  const fixture=argv.includes('--sandbox');
  const network=fixture?'sandbox':arg('network');
  assert(fixture?!arg('owner')&&!arg('network'):arg('owner')&&['-239','-3'].includes(network),
    'Pass --sandbox or an explicit --owner=... and --network=-3 or --network=-239');
  const owner=fixture?LOCAL_ADMIN:Address.parse(arg('owner'));
  if(!fixture&&network==='-239'&&Address.isFriendly(arg('owner')))
    assert(!Address.parseFriendly(arg('owner')).isTestOnly,'Testnet owner supplied for mainnet');
  const funding=arg('reserve'),price=arg('price');
  for(const v of [funding,price])if(v!==undefined)assert(/^\d+(?:\.\d{1,9})?$/.test(v));
  o.budget={item:funding?toNano(funding):undefined,price:price?toNano(price):undefined};
  o.metadata={};
  for(const field of ['name','image'])if(arg(field))o.metadata[field]=arg(field);
  const model=await build(owner,o);
  const {manifest,bytes}=pack(model,network);
  decode(manifest,bytes);
  const folder=arg('out')||path.join(__dirname,'out',manifest.variant+'-'+network+'-'+model.address.hash.toString('hex').slice(0,12));
  fs.mkdirSync(folder,{recursive:true});
  for(const [file,contents] of [['pages.boc',bytes],['manifest.json',Buffer.from(JSON.stringify(manifest,null,2)+'\n')]]){
    const dest=path.join(folder,file);
    if(fs.existsSync(dest))assert(fs.readFileSync(dest).equals(contents),'Refusing to replace a different artefact: '+dest);
    else fs.writeFileSync(dest,contents,{flag:'wx'});
  }
  console.log({folder,variant:manifest.variant,network,owner:manifest.owner,address:manifest.address,
    price:manifest.price,item:manifest.itemFunding,pages:manifest.count,bytes:bytes.length});
  console.log(fixture?'Synthetic owner. Sandbox fixture only.':'Unsigned offline build. No funds sent.');
}
if(require.main===module)main().catch(e=>{console.error(e.stack?.slice(0,1200));process.exitCode=1;});
module.exports={pack,decode,verify,PAGE_VALUE,DEPLOY_VALUE};
