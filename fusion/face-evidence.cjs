// Frozen prompts for regression testing, as well as a separate run with
// contract-selected seeds. Compare with the source for the *same weights*.
const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path');
const {hash,render}=require('./model.cjs');
const {parse}=require('./words.cjs');
const {distribution}=require('./evidence.cjs');
const {cases}=require('./test-parity.cjs');
const samples=require('./benchmarks/faces.json');
const previous=require('./benchmarks/development.json');
const at=(...dirs)=>path.join(__dirname,...dirs);
const hex=b=>hash(b).toString('hex');
const root=model=>at('tmp','stages',model.meta.sha256);

function inspect(panel,n){
  assert.equal(panel.count,n);
  for(const k of ['eyeAsymmetry','muzzleAsymmetry','contrastBalance','eyeCorrelation',
    'noseOffset','noseHeight','mouthOffset','mouthHeight','lowConfidence','drift'])distribution(panel[k]);
}
function measurements(model,read) {
  return {stages:JSON.parse(fs.readFileSync(path.join(root(model),'replay.json'))),
    seen:read('face-seen'),held:read('face-held')};
}
function verifyStages(model,stages){
  assert.equal(stages.model,model.meta.sha256);
  assert.equal(stages.source,model.meta.sourceSHA256);
  assert.equal(stages.side,model.size);
  const inputs=cases();
  for(const name of ['getter','wallet']){
    const got=stages[name];
    const signed=name==='wallet';
    assert.equal(got.length,signed?16:6);
    for(const [i,row] of got.entries()){
      assert.deepEqual(row.labels,parse(row.text,true));
      if(signed){
        assert.equal(row.text,inputs[i]);
        assert.equal(Number(BigInt(row.seed)&4095n),i);
      } else {
        assert.equal(row.seed,samples.cases[i].seed);
        assert.deepEqual(row.labels,samples.cases[i].labels);
      }
      const prefix=name+'-'+String(i).padStart(2,'0');
      assert.equal(row.tvmFile,prefix+(model.spectrum?'.jpg':'.webp'));
      assert.equal(row.floatFile,prefix+'.png');
      assert(Number.isFinite(row.mae)&&row.mae>=0&&row.mae<=255);
      assert.equal(row.differentPixels,0);
      assert.match(row.floatHash,/^[0-9a-f]{64}$/);
      assert.equal(hex(render(model,row.labels,row.seed)),row.tvmHash);
    }
  }
}
function verifyPortraits(model,{stages,seen,held}){
  verifyStages(model,stages);
  assert.equal(hex(fs.readFileSync(at('generator.pt'))),stages.source);
  assert.equal(hex(fs.readFileSync(at('benchmarks','faces.png'))),samples.pngSHA256);
  assert.equal(previous.length,4);
  for(const [i,v] of previous.entries()){
    assert.equal(v.model,samples.panels[i].sha256);
    assert.equal(v.firstSeed,seen.firstSeed);
    assert.equal(v.detectorData,seen.detectorData);
    inspect(v.front,672);
  }
  for(const [v,n,first] of [[seen,2688,833000000],[held,1536,833100000]]){
    assert.equal(v.model,stages.model);
    assert.equal(v.detectorData,model.meta.faceAnnotations);
    assert.equal(v.firstSeed,first);
    assert.equal(new Set(v.stressIndices).size,16);
    assert(v.stressIndices.every(i=>Number.isInteger(i)&&i>=0&&i<n));
    for(const panel of [v.network,v.teacher,...(v===seen?[v.original]:[])]){
      inspect(panel.all,n);
      for(const name of ['front','profile','tilted','up'])inspect(panel[name],n/4);
    }
  }
  assert.equal(seen.floatSHA256,stages.source);
  assert.equal(seen.signed.count,stages.wallet.length);
  assert.equal(seen.signed.differentPixels,0);
  for(const v of [seen.quantization,seen.signed]){
    for(const item of [v.rgb,v.face,v.maxLandmark])distribution(item);
    assert.equal(v.landmarks.length,4);
    v.landmarks.forEach(distribution);
  }
}
function brief(model,{stages},folder,write) {
  for(const row of [...stages.getter,...stages.wallet]) {
    for(const kind of ['float','tvm']) {
      const name=row[kind+'File'];
      const destination=path.join(folder,name);
      if(write){
        const source=path.join(root(model),name);
        assert.equal(hex(fs.readFileSync(source)),row[kind+'Hash']);
        fs.copyFileSync(source,destination);
      }
      assert.equal(hex(fs.readFileSync(destination)),row[kind+'Hash']);
    }
  }
}
module.exports={measurements,verifyPortraits,verifyStages,brief};
