'use strict';
// Snapshot the file once so a training export cannot change mid-suite.
// Run the long near-sellout simulation in one separate CPU worker.
const {Worker,isMainThread,workerData}=require('node:worker_threads');
const {profile,load}=require('./calibrate.cjs');
const {build,fail}=require('./sandbox.cjs');
async function series(b) {
  await require('./test-mint.cjs').test(b);
  await require('./test-upload.cjs').upload(b);
  await require('./test-policy.cjs').main(b);
  await require('./test-archive.cjs').archive(b);
  await require('./test-resume.cjs').drift(b);
  await require('./test-resume.cjs').interrupted(b);
}
async function main(src) {
  const checkOnly=process.argv.includes('--check');
  const snapshot=await profile(src,checkOnly?null:'calibration.json');
  const {bytes,cal,sha256}=snapshot;
  const b=await build(undefined,undefined,snapshot);
  console.log(b.model.magic,sha256,'price',b.price,'nanoton');
  const parallel=new Promise((resolve,reject)=>{
    const worker=new Worker(__filename,{workerData:{bytes,cal,checkOnly}});
    worker.on('error',reject);
    worker.on('exit',code=>code?reject(Error('burst exit '+code)):resolve());
  });
  await Promise.all([parallel,series(b)]);
  if(!checkOnly)require('./report.cjs').writeReport(b,src);
  console.log('All collection tests passed for',sha256);
}
if(isMainThread)main(process.argv.slice(2).find(a=>!a.startsWith('--'))).catch(fail);
else build(undefined,undefined,{...load(workerData.bytes),cal:workerData.cal})
  .then(require('./test-burst.cjs').burst).catch(fail);
