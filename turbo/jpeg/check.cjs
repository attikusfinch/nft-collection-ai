// Check the variable JPEG scans against the complete TVM byte stream,
// then use an independent implementation for the much larger seed space.
const path=require('node:path'),fs=require('node:fs'),assert=require('node:assert/strict');
const {spawnSync}=require('node:child_process'),{createHash}=require('node:crypto');
const fast=process.argv.includes('--jpeg32');
const {model,raw,table,oracle}=require(fast?'../jpeg32/model.cjs':'./model.cjs');
const {encode}=require('./infer.cjs');
const {scan}=require(fast?'../jpeg32/infer.cjs':'./infer.cjs');
const variant=fast?'jpeg32':'jpeg';
const {queue,themeId}=require('../weights.cjs');
const {verifyInputs}=require('../edition.cjs');
const fixtures=require('../fixtures.json');
const dir=path.join(__dirname,'../tmp');
function census(){
  const exe=path.join(dir,variant+'-bounds'+(process.platform==='win32'?'.exe':''));
  const result=spawnSync(process.env.CXX||'g++',['-std=c++17','-O3',...(fast?['-DSC32']:[]),path.join(__dirname,'census.cpp'),'-o',exe],{stdio:'inherit'});
  if(result.error)throw result.error;
  assert.equal(result.status,0);
  const refs=Buffer.alloc(960*7*(384+2));
  let i=0;
  for(const [o,row] of queue.entries())for(let j=0;j<16;j++){
    const base=j<<15;
    for(const seed of [base,base+1,base+32767,...row.filter(s=>s>>>15===j)]){
      const {data}=scan(model,table,themeId(o),seed);
      refs.writeUInt16LE(seed&32767,i);
      refs.set(data.subarray(0,256),i+2);
      refs.set(data.subarray(266,330),i+258);
      refs.set(data.subarray(340),i+322);
      i+=386;
    }
  }
  assert.equal(i,refs.length);
  const size=fast?model.basis.byteLength+model.masks.length+model.base.byteLength:model.weights.length+model.dc.length;
  const head=raw.subarray(0,4+size+model.adjust.length);
  const r=spawnSync(exe,[],{input:Buffer.concat([head,table,refs])});
  if(r.error)throw r.error;
  assert.equal(r.status,0,r.stderr.toString().slice(0,500));
  const [uniqueStreams,min,max,maxWeightL1,maxDC]=r.stdout.toString().trim().split(/\s+/).map(Number);
  assert.equal(uniqueStreams,60*524288);
  assert(min>=-127&&max<=127&&maxWeightL1<=(fast?1015:800)&&maxDC<=1023);
  return {uniqueStreams,checkedAgainstJS:i/386,coordinates:64,coefficients:uniqueStreams*384,
    min,max,maxWeightL1,maxDC};
}
function verify(){
  verifyInputs();
  const codes=new Set();
  for(let i=-127;i<=127;i++)codes.add(encode(i));
  assert.equal(codes.size,255);
  assert(!codes.has(255));
  const files=createHash('sha256'),fingerprints=new Set(),sizes=[];
  for(const [o,row] of queue.entries())for(const seed of row){
    const data=oracle(themeId(o),seed);
    assert.equal(data.readUInt16BE(0),0xffd8);
    assert.equal(data.readUInt16BE(data.length-2),0xffd9);
    const off=model.width??456;
    assert(!data.subarray(off,off+256).includes(255));
    assert(!data.subarray(off+266,off+330).includes(255));
    assert(!data.subarray(off+340,off+404).includes(255));
    fingerprints.add(createHash('sha256').update(data).digest('hex'));
    files.update(data);
    sizes.push(data.length);
  }
  assert.equal(fingerprints.size,3840);
  const sha256=files.digest('hex');
  assert.equal(sha256,fixtures[variant+'Images']);
  const bytes={min:Math.min(...sizes),mean:Math.round(sizes.reduce((a,b)=>a+b)/sizes.length),max:Math.max(...sizes)};
  assert(bytes.max<=(fast?8000:6500));
  return {count:sizes.length,model:fixtures[variant+'Model'],sha256,bytes,
    weights:fast?model.basis.length:model.weights.length,...(fast?{masks:model.masks.length,header:model.width}:{})};
}
if(require.main===module){
  fs.mkdirSync(dir,{recursive:true});
  const full=process.argv.includes('--census');
  const result=verify();
  if(full)result.census=census();
  fs.writeFileSync(path.join(dir,variant+(full?'-quality.json':'-verify.json')),JSON.stringify(result,null,2)+'\n');
  console.log(result);
}
module.exports={verify,census};
