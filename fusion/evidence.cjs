// Consistency checks for the release statistics. Recognition rates come
// from classifiers. They are diagnostics and not ground-truth judgements.
const assert=require('node:assert/strict');
const {factors}=require('./words.cjs');
const dimensions=factors.map(v=>v.length);
const names=['coat','accessory','setting','view','neckwear','style'];
const hex=v=>assert.match(v,/^[0-9a-f]{64}$/);
const scores=(record,n,width=6)=>{
  assert.equal(record.n,n);
  assert.equal(record.correct.length,width);
  assert.equal(record.matrices.length,width);
  for(const [i,table] of record.matrices.entries()){
    const k=dimensions[i];
    if(Array.isArray(table[0]))assert(table.length===k&&table.every(r=>r.length===k));
    const row=table.flat();
    assert.equal(row.length,k*k);
    assert(row.every(v=>Number.isSafeInteger(v)&&v>=0));
    assert.equal(row.reduce((a,b)=>a+b,0),n);
    const diagonal=row.reduce((a,b,j)=>a+(j%(k+1)===0?b:0),0);
    assert.equal(diagonal,record.correct[i]);
    assert(diagonal>=record.joint);
  }
  assert(record.triple<=n&&record.joint>=0);
  assert(record.triple>=record.appearance&&record.appearance>=record.joint);
};
function distribution(x) {
  const {min,p05,median,mean,p95,max}=x;
  assert([min,p05,median,mean,p95,max].every(Number.isFinite));
  assert(min<=p05&&p05<=median&&median<=p95&&p95<=max&&min<=mean&&mean<=max);
}
function fidelity(f,id,size,n,cols,display=128) {
  assert.equal(f.evaluationSide??128,display);
  assert.equal(f.model,id);
  assert.equal(f.side,size);
  assert.equal(f.examples,n);
  hex(f.labels);
  for(const value of [f.teacher,f.network]){
    for(const field of ['blur','faceGradient','faceRmsGradient','strongEdge','edgeCoherence','flatResidual','edgeWidth'])
      distribution(value[field]);
    assert(value.edgeImages===n&&value.edgeCount>=n&&value.edgeWidth.min>=.999&&value.edgeWidth.max<=9.001);
    assert(Number.isFinite(value.gridModulation)&&value.gridModulation>=0);
    scores(value.clip.recognition,n,cols);
  }
  distribution(f.network.clip.matchedCosine);
  assert(Number.isFinite(f.network.clip.distributionMMD2));
}
function quality(net,old,result) {
  const id=net.meta.sha256;
  const {score,replay,audit,detail,geometry,gaze}=result;
  for(const record of [score,replay,audit])assert.equal(record.model,id);
  assert.equal(score.trainingDigest,net.meta.sampleDigest);
  assert.equal(audit.trainingDigest,net.meta.sampleDigest);
  assert.equal(net.meta.samples,21504);
  assert.equal(score.repeats,4);
  assert.equal(score.side,net.size);
  assert.equal(score.validationSide,net.size);
  if(net.size===256) {
    hex(net.meta.nativeDigest);
    assert.equal(score.nativeDigest,net.meta.nativeDigest);
    assert.notEqual(score.nativeDigest,score.trainingDigest);
    assert(net.spectrum&&net.meta.training.native);
  }
  assert(score.extra);
  hex(score.validationDigest);
  scores(score.validation,2688);
  scores(score.validationClip,2688);
  scores(score.unseenTeacher,3072);
  scores(score.unseenTeacherClip,3072);
  for(const split of ['seen','held']){
    const seen=split==='seen';
    const expected=seen?13440:1920;
    const panel=score[split];
    assert.equal(panel.combinations,expected);
    assert.equal(panel.samples,expected*score.repeats);
    assert.equal(panel.uniqueRGB,panel.samples);
    assert.equal(replay[split].samples,panel.samples);
    assert.equal(replay[split].firstSeed,seen?427000000:428000000);
    assert.equal(replay[split].rawDigest,panel.rawDigest);
    hex(panel.digest);
    hex(panel.rawDigest);
    if(!net.spectrum)assert.equal(panel.digest,panel.rawDigest);
    scores(panel.judge,panel.samples);
    scores(panel.clip,panel.samples);
    distribution(panel.variation.rgb);
    distribution(panel.variation.coarse);
    assert.equal(panel.nearestSide,net.size);
    distribution(panel.nearestTrainRMSE);
    assert(panel.nearestTrainRMSE.min>0);
    const expectedKeys=seen?names:['accessory','setting'];
    assert.deepEqual(Object.keys(audit[split]),expectedKeys);
    for(const row of Object.values(audit[split])){
      assert.equal(row.change.n,640);
      for(const report of [row.judge,row.clip]){
        assert.equal(report.n,row.change.n);
        assert(report.n>=Math.max(report.first,report.second));
        assert(report.both>=0&&report.both<=Math.min(report.first,report.second));
        assert.equal(report.otherKept.length,5);
        assert.equal(report.otherFirst.length,5);
        for(let i=0;i<5;i++)assert(report.otherKept[i]<=report.otherFirst[i]&&report.otherFirst[i]<=report.n);
      }
    }
  }
  assert.equal(replay.unique,61440);
  for(const row of Object.values(audit.seed)) {
    assert.equal(row.n,13440);
    for(const [key,v] of Object.entries(row))if(key!=='n')distribution(v);
  }
  fidelity(detail.seen,id,net.size,2688,6);
  fidelity(detail.held,id,net.size,1536,6);
  fidelity(detail.common,id,net.size,896,4);
  if(net.size===256) {
    fidelity(detail.nativeCommon,id,net.size,896,4,256);
    fidelity(detail.nativePrevious,old.meta.sha256,64,896,4,256);
    assert.equal(detail.nativeCommon.labels,detail.common.labels);
    assert.equal(detail.nativePrevious.labels,detail.nativeCommon.labels);
    assert.equal(detail.nativeCommon.firstSeed,detail.common.firstSeed);
    assert.equal(detail.nativePrevious.firstSeed,detail.nativeCommon.firstSeed);
    assert.deepEqual(detail.nativePrevious.teacher,detail.nativeCommon.teacher);
    fidelity(detail.nativeSeen,id,net.size,2688,6,256);
    fidelity(detail.nativeHeld,id,net.size,1536,6,256);
    for(const [a,b] of [[detail.seen,detail.nativeSeen],[detail.held,detail.nativeHeld]]){
      assert.equal(a.labels,b.labels);
      assert.equal(a.firstSeed,b.firstSeed);
    }
  }
  assert.equal(geometry.model,id);
  assert.equal(geometry.data,score.trainingDigest);
  assert.equal(geometry.locatorDataset,net.meta.eyeAnnotations);
  for(const item of [geometry.teacher,geometry.network]){
    assert.equal(item.pairs,10752);
    assert(item.accepted>0&&item.accepted<=item.pairs);
    for(const k of ['horizontal','vertical','separation','tiltDegrees','midpoint'])distribution(item[k]);
  }
  for(const [item,n,ref] of [[gaze.seen,2688,detail.seen],[gaze.held,1536,detail.held]]){
    assert.equal(item.model,id);
    assert.equal(item.locatorDataset,geometry.locatorDataset);
    assert.equal(item.side,net.size);
    assert.equal(item.firstSeed,ref.firstSeed);
    for(const q of [item.teacher,item.network]){
      assert.equal(q.count,n);
      assert(q.unstableLocalization>=0&&q.unstableLocalization<=n);
      for(const k of ['weakerEyeGradient','reflectionError','rimContrast','highlightFraction','shadowFraction'])distribution(q[k]);
      for(const key of ['white','black','glasses','bare']){
        const v=q.cohorts[key];
        assert.equal(v.count,n/(key==='white'||key==='black'?4:8));
        for(const [k,t] of Object.entries(v))if(k!=='count')distribution(t);
      }
    }
  }
  fidelity(detail.previous,old.meta.sha256,64,896,4);
  assert.equal(detail.common.labels,detail.previous.labels);
  assert.equal(detail.common.firstSeed,detail.previous.firstSeed);
  assert.deepEqual(detail.common.teacher,detail.previous.teacher);
  assert.equal(detail.common.firstSeed,833000000);
}
module.exports={quality,distribution,scores};
