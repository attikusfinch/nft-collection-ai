'use strict';
const fs=require('node:fs'),path=require('node:path');
const assert=require('node:assert/strict');
const {readModel}=require('../tvm/infer.js');
const {plan}=require('../tvm/compiler.cjs');
const {calibrate}=require('../tvm/test.cjs');
const {margin}=require('../../fusion/schedule.cjs');
const finalFile=path.resolve(__dirname,'../model/scd3.bin');
const defaultFile=fs.existsSync(finalFile)?finalFile:path.resolve(__dirname,'../model/scd2.bin');
function load(src=defaultFile) {
  const bytes=ArrayBuffer.isView(src)?src:fs.readFileSync(src);
  const sha256=require('node:crypto').createHash('sha256').update(bytes).digest('hex');
  const model=readModel(bytes);
  assert(['SCD2','SCD3'].includes(model.magic),'expected SCD2 or SCD3');
  const spec=plan(model);
  return {model,spec,sha256,bytes};
}
function signature(spec,cuts) {
  // Bind the calibration to the exact pages, cuts and generated program.
  const hash=require('node:crypto').createHash('sha256');
  for(const page of spec.pages)hash.update(page.hash());
  return hash.update(JSON.stringify(spec.schedule(cuts))).digest('hex');
}
async function profile(src,file='calibration.json') {
  const snapshot=load(src);
  const {model,spec,sha256}=snapshot;
  const {cuts,run,first}=await calibrate(model,spec);
  const gas=[...first.gas];
  let job=first.peakCells;
  for(let i=0;i<Math.max(...model.layers.map(l=>l.experts||1));i++) {
    const y=[4,12,8,5,8,2].map(n=>i%n);
    y[0]=(i>>2)%4;
    const r=await run(y,(BigInt(i%4)<<62n)+BigInt(i)*0x123456789abn);
    job=Math.max(job,r.peakCells);
    r.gas.forEach((g,j)=>gas[j]=Math.max(gas[j],g));
  }
  assert(Math.max(...margin(gas))<=930000);
  const result={sha256,signature:signature(spec,cuts),cuts,gas,job};
  if(file)fs.writeFileSync(path.join(__dirname,file),JSON.stringify(result,null,2)+'\n');
  console.log(cuts.length,Math.max(...gas),job,gas.reduce((a,b)=>a+b));
  return {...snapshot,cal:result};
}
if(require.main===module)profile(process.argv[2]).catch(e=>{console.error(e.stack.slice(0,1200));process.exitCode=1;});
module.exports={load,signature,profile};
