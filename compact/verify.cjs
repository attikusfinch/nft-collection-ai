// Run after the upload, storage, eight warm tests, two mints and two old-seed replays.
const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const root = __dirname;
const old = path.join(root,"../accelerated");
const out = path.join(root,"sandbox");
const read = name => JSON.parse(fs.readFileSync(name,"utf8"));
const save = (name,data) => fs.writeFileSync(path.join(root,name),JSON.stringify(data,null,2));
const same = (a,b) => assert(fs.readFileSync(a).equals(fs.readFileSync(b)), "Mismatch "+b);
for(const file of ["student.bin","expected.bin","keys.json","cfg.boc","infer.cjs","palette.cjs"]) {
  same(path.join(old,"fast",file),path.join(out,file));
}
const before=read(path.join(old,"results.json"));
const deployment=read(path.join(out,"results.json"));
assert(deployment.dep && deployment.dep.pages===231);
const samples=[];
const branches=new Set();
for(const i of [0,8,240,248,480,488,720,959]){
  const b=before.samples.find(x=>x.i===i);
  const a=read(path.join(out,"warm-"+i+".json")).samples.find(x=>x.i===i);
  assert.equal(a.theme,b.theme);
  assert.equal(a.seed,b.seed);
  assert.equal(a.light,b.light);
  assert(a.peak<1000000 && a.gas<b.gas && +a.cost<+b.cost && a.count===103);
  branches.add(4*(a.seed>>18)+Math.floor((a.theme>=18?a.theme-3:a.theme)/15));
  const png=path.join("samples",i+".png");
  same(path.join(old,"fast",png),path.join(out,png));
  samples.push({...a,oldGas:b.gas,oldCost:b.cost});
}
assert.equal(branches.size,8);
const replays=[];
for(const name of ["mint","mint-135"]){
  const [a]=read(path.join(out,"replay-"+name+".json")).samples;
  const b=read(path.join(old,name+".json"));
  assert.equal(a.seed,b.seed);
  assert.equal(a.theme,b.theme);
  same(path.join(old,name+".png"),path.join(out,"samples",name+".png"));
  replays.push({source:name,...a});
  const fresh=read(path.join(out,name+".json"));
  assert(fresh.peak<1000000 && fresh.generatorSteps===103 && +fresh.spent<10 && +fresh.fees<4.5);
  for(const ext of [".json",".png"])fs.copyFileSync(path.join(out,name+ext),path.join(root,name+ext));
}
const avg=k=>samples.reduce((s,a)=>s+Number(a[k]),0)/samples.length;
const storage=read(path.join(out,"storage.json"));
assert.equal(storage.cells,deployment.cells);
const concurrency=read(path.join(root,"concurrent.json"));
assert(concurrency.restored && concurrency.gasSteps===309 && concurrency.counts.fallback===102);
const [overflow]=read(path.join(out,"overflow.json")).samples;
assert(overflow.i===0 && overflow.seed===samples[0].seed && overflow.count===103 && overflow.peak<1000000);
same(path.join(out,"samples","overflow.png"),path.join(out,"samples","0.png"));
const result={...deployment,storage,samples,replays,overflow,summary:{
  oldGas:avg("oldGas"),gas:avg("gas"),oldCost:avg("oldCost"),cost:avg("cost"),
  gasSavedPct:100*(1-avg("gas")/avg("oldGas")),peak:Math.max(...[...samples,...replays].map(s=>s.peak)),
  pngByteMatches:samples.length+replays.length
}};
save("results.json",result);
console.log(result.summary);