// Assemble a public, reproducible local report. This command never signs
// messages and never touches a network. It refuses partial editions.
const fs=require('node:fs'),path=require('node:path');
const assert=require('node:assert/strict');
const {load,hash,render}=require('./model.cjs');
const {reference,receipts,checkIdentity}=require('./receipts.cjs');
const {quality}=require('./evidence.cjs');
const faces=require('./face-evidence.cjs');
const {verifyOrders}=require('./edition-check.cjs');
const {describe}=require('./words.cjs');
const dir=(...x)=>path.join(__dirname,...x);
const tmp=(...x)=>dir('tmp',...x);
const report=dir('results.json');
const parse=file=>JSON.parse(fs.readFileSync(file,'utf8'));
const hex=file=>hash(file).toString('hex');
const modelFile=dir('model.bin');
const before=dir('benchmarks','preview64.bin');
const orderFile=dir('edition.jsonl');
const exampleDir=dir('examples');
const evalDir=tmp('eval','fusion-model');
const input=name=>parse(tmp(name+'.json'));
function measurements() {
  const keys=['upload','burst','long','permissions','prompts'];
  return Object.fromEntries(keys.map(k=>[k,input(k)]));
}
function describeEvidence(model=load()) {
  const read=name=>parse(path.join(evalDir,name+'.json'));
  const score=read('score');
  return {
    score,replay:read('replay'),audit:read('audit'),geometry:read('geometry'),
    portraits:faces.measurements(model,read),
    gaze:{seen:read('gaze-seen'),held:read('gaze-held')},
    detail:{common:read('fidelity-common-seen'),previous:parse(tmp('eval','benchmarks-preview64','fidelity-common-seen.json')),
      seen:read('fidelity-seen'),held:read('fidelity-held'),
      ...(score.side===256?{nativeSeen:read('fidelity-native-seen'),nativeHeld:read('fidelity-native-held'),
        nativeCommon:read('fidelity-common-native-seen'),nativePrevious:parse(tmp('eval','benchmarks-preview64','fidelity-common-native-seen.json'))}:{})}
  };
}
function screenshots(model) {
  // Fixed-seed panels from Python's decoded-image evaluation. The edition
  // examples below are separately reconstructed original NFT files.
  const sources={};
  for(const k of ['held','held-all','seen','change-seen','change-held',
    'face-seen','face-held','face-seen-stress','face-held-stress','shift-seen',
    'fidelity-seen','fidelity-held','fidelity-common-seen','fidelity-common-seen-center']) {
    sources[k+'.png']=path.join(evalDir,k+'.png');
  }
  if(model.size===256)for(const split of ['seen','held'])for(const area of ['','-center']){
    const k='fidelity-'+split+'-native'+area+'.png';
    sources[k]=path.join(evalDir,k);
  }
  for(const suffix of ['','-center']) {
    sources['preview64'+suffix+'.png']=tmp('eval','benchmarks-preview64','fidelity-common-seen'+suffix+'.png');
  }
  return sources;
}
function examples(model,rows) {
  const indices=[];
  for(let i=0;i<4;i++)for(const start of [0,1280,2560])indices.push(start+i);
  const art=indices.map(i=>{
    const {seed,y,sha}=rows[i];
    return {index:i,seed,labels:y,sha256:sha,ru:describe(y,'ru'),en:describe(y,'en'),
      file:'nft-'+String(i).padStart(4,'0')+(model.spectrum?'.jpg':'.webp')};
  });
  return art;
}
function atomic(dest,bytes){
  fs.writeFileSync(dest+'.new',bytes);
  fs.renameSync(dest+'.new',dest);
}
function checkFiles(model,result,orders,mintFile,writing) {
  const art=examples(model,orders);
  if(writing)fs.mkdirSync(exampleDir,{recursive:true});
  faces.brief(model,result.portraits,exampleDir,writing);
  if(!writing)assert.deepEqual(result.examples,art);
  const checks={};
  function check(name,bytes,source) {
    const dest=path.join(exampleDir,name);
    if(writing) {
      if(source)assert(bytes.equals(fs.readFileSync(source)),name+' differs from the Sandbox receipt');
      atomic(dest,bytes);
    }
    const saved=fs.readFileSync(dest);
    if(bytes)assert(saved.equals(bytes),'Example file mismatch: '+name);
    checks[name]=hex(saved);
  }
  const first='mint'+(model.spectrum?'.jpg':'.webp');
  check(first,mintFile,tmp(first));
  for(const row of art) {
    const file=render(model,row.labels,row.seed);
    assert.equal(hex(file),row.sha256);
    check(row.file,file);
  }
  for(const [name,src] of Object.entries(screenshots(model))) {
    check(name,writing?fs.readFileSync(src):null);
  }
  if(writing)Object.assign(result,{examples:art,artifacts:checks});
  else assert.deepEqual(result.artifacts,checks);
}

async function main({verify=false,quick=false}={}) {
  assert(!quick||verify);
  const ref=await reference();
  const old=load(before);
  const result=verify?parse(report):{
    schema:1,network:'TON Sandbox',...measurements(),...describeEvidence(ref.m),edition:input('sellout'),
    weights:hex(fs.readFileSync(modelFile)),baseline:hex(fs.readFileSync(before))
  };
  assert.equal(result.schema,1);
  assert.equal(result.network,'TON Sandbox');
  assert.equal(result.weights,hex(fs.readFileSync(modelFile)));
  assert.equal(result.baseline,hex(fs.readFileSync(before)));
  const image=receipts(ref,result);
  quality(ref.m,old,result);
  faces.verifyPortraits(ref.m,result.portraits);
  const edition=result.edition;
  checkIdentity(edition,ref.identity,['model','code','ready','tariffs']);
  const rows=verify?fs.readFileSync(orderFile,'utf8').trimEnd().split(/\r?\n/).map(t=>JSON.parse(t)):input('sellout-orders');
  verifyOrders(ref.m,edition,rows,{quick});
  const canonical=rows.map(r=>JSON.stringify(r)+'\n').join('');
  const digest=hex(Buffer.from(canonical));
  if(verify) {
    assert.equal(digest,result.orderDigest);
    if(!quick) {
      const fresh=measurements();
      receipts(ref,fresh);
      assert.deepEqual(fresh.prompts,result.prompts);
      assert.deepEqual(fresh.permissions,result.permissions);
      assert.deepEqual(fresh.upload.mint.labels,result.upload.mint.labels);
      assert.equal(fresh.upload.mint.text,result.upload.mint.text);
      assert.equal(fresh.upload.state.cells,result.upload.state.cells);
    }
  }
  checkFiles(ref.m,result,rows,image,!verify);
  if(!verify) {
    result.orderDigest=digest;
    atomic(orderFile,canonical);
    atomic(report,JSON.stringify(result,null,2)+'\n');
  }
  console.log(verify?'Verified':'Wrote',report,'orders',rows.length,
    'W5 max',edition.spent.max,'mean fees',edition.fees.mean,'integer images',result.replay.unique);
}
if(require.main===module) {
  const flags=process.argv.slice(2);
  assert(flags.every(v=>v==='--verify'||v==='--quick'));
  main({verify:flags.includes('--verify'),quick:flags.includes('--quick')}).catch(e=>{
    console.error(e.stack.slice(0,2000));process.exitCode=1;
  });
}
module.exports={main,measurements,describeEvidence,examples};
