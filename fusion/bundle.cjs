// Build and independently unpack unsigned W5 pages. No RPC, signing or deploy.
const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path');
const {Address,Cell,beginCell,storeStateInit,loadStateInit,contractAddress,fromNano}=require('@ton/core');
const {LOCAL_ADMIN,config}=require('../turbo/vm.cjs');
const {build,initial}=require('./build.cjs');
const {hash}=require('./model.cjs');
const {batches,DEPLOY_VALUE,PAGE_VALUE}=require('./upload.cjs');
const root=c=>c.hash().toString('hex');
const digest=bytes=>hash(bytes).toString('hex');
const read=file=>fs.readFileSync(file);
const fixture='sandbox';

function pack(compiled,network=fixture) {
  const {init,ready,address,cfg,item,metadata,uploads,pages,size,budget,model}=compiled;
  assert(['-3','-239',fixture].includes(network));
  const owner=cfg.beginParse().loadAddress();
  assert(network===fixture?owner.equals(LOCAL_ADMIN):!owner.equals(LOCAL_ADMIN));
  assert.equal(uploads.length,pages.length);
  assert(uploads.length>0&&uploads.length<1024);
  if(network!==fixture)assert(!model.meta.experimental,'Shape probes are Sandbox-only');
  assert(model.meta.policy && model.meta.calibration,'Calibrate weights first');
  assert.equal(model.meta.calibration.config,root(config));
  const segments=uploads.map(page=>page.toBoc());
  const offsets=[0];
  for(const s of segments) {
    assert(s.length<=63000);
    offsets.push(offsets.at(-1)+s.length);
  }
  const bytes=Buffer.concat(segments);
  const state=beginCell().store(storeStateInit(init)).endCell();
  const manifest={format:'studio-cats-fusion-v1',network,owner:owner.toRawString(),
    address:address.toRawString(),stateInit:state.toBoc().toString('base64'),
    code:root(init.code),itemCode:root(item),ready:root(ready),config:root(config),metadata,
    model:model.meta.sha256,price:fromNano(budget.price),itemFunding:fromNano(budget.item),
    gas:budget.gas,steps:budget.steps,deploy:fromNano(DEPLOY_VALUE),perPage:fromNano(PAGE_VALUE),
    size,unique:!!model.wardrobe,count:segments.length,batches:batches(uploads).map(xs=>xs.length),
    offsets,sha256:digest(bytes)};
  return {manifest,bytes};
}

function decode(manifest,bytes) {
  const {network,stateInit,offsets,count,unique}=manifest;
  assert.equal(manifest.format,'studio-cats-fusion-v1');
  assert(['-3','-239',fixture].includes(network));
  assert.equal(manifest.config,root(config));
  assert.equal(manifest.deploy,fromNano(DEPLOY_VALUE));
  assert.equal(manifest.perPage,fromNano(PAGE_VALUE));
  const init=loadStateInit(Cell.fromBase64(stateInit).beginParse());
  const to=contractAddress(0,init);
  assert.equal(to.toRawString(),manifest.address);
  assert.equal(root(init.code),manifest.code);
  const cfg=init.data.refs[0],owner=cfg.beginParse().loadAddress();
  assert.equal(owner.toRawString(),manifest.owner);
  assert(network===fixture?owner.equals(LOCAL_ADMIN):!owner.equals(LOCAL_ADMIN));
  assert.equal(root(cfg.refs[0]),manifest.itemCode);
  assert(Number.isInteger(count)&&count>0&&count<1024);
  assert.equal(offsets.length,count+1);
  assert.equal(offsets[0],0);
  assert.equal(offsets[count],bytes.length);
  assert.equal(digest(bytes),manifest.sha256,'Upload digest');
  const s=init.data.beginParse();
  assert.equal(s.loadUint(16),0);
  const first=s.loadUintBig(256);
  assert(initial(cfg,[],first,0,{unique}).equals(init.data));
  let expected=first;
  const pages=[],uploads=[];
  for(let i=0;i<count;i++) {
    const a=offsets[i],b=offsets[i+1];
    assert(Number.isInteger(b)&&b>a&&b-a<=63000);
    const single=Cell.fromBoc(bytes.subarray(a,b));
    assert.equal(single.length,1);
    const body=single[0];
    assert.equal(BigInt('0x'+root(body)),expected,'Page commitment '+i);
    const p=body.beginParse();
    assert.equal(p.loadUint(32),0x55504c44);
    expected=p.loadUintBig(256);
    pages.push(p.loadRef());
    p.endParse();
    uploads.push(body);
  }
  assert.equal(expected,0n);
  assert.equal(root(initial(cfg,pages,0n,count,{unique})),manifest.ready);
  const groups=batches(uploads);
  assert.deepEqual(groups.map(group=>group.length),manifest.batches);
  return {to,init,owner,groups};
}

async function verify(dir,src) {
  const manifest=JSON.parse(read(path.join(dir,'manifest.json')));
  const bytes=read(path.join(dir,'pages.boc'));
  const {to,owner}=decode(manifest,bytes);
  const compiled=await build(owner,src);
  const check=pack(compiled,manifest.network);
  assert.deepEqual(check.manifest,manifest);
  assert(check.bytes.equals(bytes));
  console.log('Rebuilt and verified',manifest.count,'pages for',to.toRawString());
  return manifest;
}

function save(folder,packed) {
  const {manifest,bytes}=packed;
  decode(manifest,bytes);
  const pairs=[['manifest.json',Buffer.from(JSON.stringify(manifest,null,2)+'\n')],['pages.boc',bytes]];
  fs.mkdirSync(folder,{recursive:true});
  for(const [file,data] of pairs) {
    const name=path.join(folder,file);
    if(fs.existsSync(name))assert(read(name).equals(data),'Existing artifact differs at '+name);
  }
  for(const [file,data] of pairs) {
    const name=path.join(folder,file);
    if(!fs.existsSync(name))fs.writeFileSync(name,data,{flag:'wx'});
  }
}

async function main(argv) {
  const arg=k=>argv.find(x=>x.startsWith('--'+k+'='))?.slice(k.length+3);
  const src=arg('model');
  for(const k of argv)assert(k==='--sandbox'||/^--(model|verify|network|owner|out)=.+$/.test(k),'Unknown option '+k);
  if(arg('verify'))return verify(arg('verify'),src);
  const local=argv.includes('--sandbox');
  const network=local?fixture:arg('network');
  assert(local?!arg('owner')&&!arg('network'):arg('owner')&&['-3','-239'].includes(network),
    'Pass --sandbox or an explicit --owner=... and --network=-3 or --network=-239');
  if(network==='-239'&&Address.isFriendly(arg('owner')))
    assert(!Address.parseFriendly(arg('owner')).isTestOnly,'Testnet owner for mainnet');
  const owner=local?LOCAL_ADMIN:Address.parse(arg('owner'));
  const packed=pack(await build(owner,src),network);
  const {manifest,bytes}=packed;
  const folder=arg('out')||path.join(__dirname,'out','bundle-'+network+'-'+manifest.code.slice(0,12)+'-'+owner.hash.toString('hex').slice(0,12));
  save(folder,packed);
  console.log({folder,network,owner:manifest.owner,address:manifest.address,price:manifest.price,
    itemFunding:manifest.itemFunding,count:manifest.count,bytes:bytes.length});
  console.log(local?'Sandbox only. Synthetic owner.':'Unsigned offline files. No funds sent.');
}

if(require.main===module)main(process.argv.slice(2)).catch(e=>{console.error(e.stack.slice(0,1600));process.exitCode=1;});
module.exports={pack,decode,save,verify};
