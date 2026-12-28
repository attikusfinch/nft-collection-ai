'use strict';
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const assert=require('node:assert/strict');
const {unfold,readModel,shapes,infer}=require('./infer.js');
const {generate}=require('./flow-random.cjs');

async function legacy(){
  const {plan}=require('./compiler.cjs'),{runner,sizeOf}=require('./runner.cjs');
  const scd1=require('./random.cjs').generate(require('./test.cjs').current.c64d30);
  const scd2=generate({A:64,B:32,density:.30,decoderDensity:.35,place:['UP1'],edge:'repeat'});
  for(const [bytes,report] of [[scd1,require('./report.json').c64d30],[scd2,require('./decoder-report.json').a64d35]]){
    const model=readModel(bytes),p=plan(model),cuts=report.cuts;
    const run=await runner(model,p,cuts);
    const r=await run([3,11,7,4,7,1],(1n<<64n)-1n);
    assert.deepEqual(r.gas,report.gas);
    assert.equal(r.hash,report.hashes?.[0]??report.profiles[0].hash);
    const size=await sizeOf(p,cuts);
    for(const k of Object.keys(size))assert.equal(size[k],report[k],k);
    console.log(model.magic,'matched saved output, gas for every segment and sizes',r.total);
  }
}
async function main(){
  const x=Uint8Array.from({length:64*128},(_,i)=>(i*31+Math.floor(i/128))%251);
  const y=unfold(x);
  for(let site=0;site<64;site++)for(let ch=0;ch<32;ch++)for(let k=0;k<4;k++){
    const r=(site>>3)*2+(k>>1),c=(site%8)*2+k%2;
    assert.equal(y[(r*16+c)*32+ch],x[site*128+4*ch+k]);
  }
  const bytes=generate({C:16,H1:24,H2:24,U:4,V:4,A:12,B:8,fine:2});
  const m=readModel(bytes);
  assert.deepEqual(m.layers.slice(4).map(l=>[l.side,l.input,l.rows,l.growth,l.sites]),
    [[16,4,12,1,1],[16,12,32,2,1],[32,8,48,4,1]]);
  const h=JSON.parse(bytes.subarray(8,8+bytes.readUInt32LE(4)));
  assert.throws(()=>shapes({...h,C:15}),/fine latent/);
  assert.throws(()=>shapes({...h,fine:1}),/fine latent/);
  for(const field of [{place:true},{edge:undefined}])
    assert.throws(()=>shapes({...h,layers:h.layers.map((l,i)=>i===4?{...l,...field}:l)}),/fine decoder/);
  const bad=Buffer.from(bytes);
  bad.write('SCD2');
  assert.throws(()=>readModel(bad),/fine header/);
  const context={TextDecoder,crypto};
  vm.runInNewContext(fs.readFileSync(path.join(__dirname,'infer.js'),'utf8'),context);
  const api=context.SCD3,traits=[1,7,2,3,4,1],seed=0x9abcdef012345678n;
  const rgb=await api.infer(api.readModel(bytes),traits,seed);
  assert.deepEqual(Buffer.from(rgb),Buffer.from(await infer(m,traits,seed)));
  console.log('SCD3 shuffle, headers and classic script matched');
  if(process.argv.includes('--legacy'))await legacy();
}
main().catch(e=>{console.error(e.stack.slice(0,800));process.exitCode=1;});
