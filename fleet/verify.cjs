// Consolidate only measurements backed by Sandbox output files.
const fs=require("node:fs"),path=require("node:path"),assert=require("node:assert/strict");
const report=require("./sandbox/results.json"),storage=require("./sandbox/storage.json");
const old=require("../spectrum/safe-results.json").storage;
const snapshots=[0,959].map(i=>require("./sandbox/warm-"+i+".json").samples[0]);
assert.equal(report.cells,storage.cells);
assert.equal(report.dep.pages,231);
const data=require("./data.json"), q=require("./queue.json"),other=require("../variety/queue.json");
assert.equal(data.added,480);
assert.equal(q.length,60);
for(const [t,row] of q.entries()){
 assert.equal(row.length,64);
 assert.equal(new Set(row).size,64);
 assert.equal(new Set(row.slice(0,8).map(x=>x>>16)).size,8);
 assert(row.every(x=>Number.isSafeInteger(x)&&x>=0&&x<524288&&(x&32767)>=4));
 for(let s=0;s<16;s++)assert.equal(row.filter(x=>(x>>15)===s).length,4);
}
const stats=require("./scores.json");
assert.equal(stats.all_queue_rgb_unique,7680);
const actual=fs.readFileSync(path.join(__dirname,"sandbox/student.bin"));
const infer=require("./sandbox/infer.cjs"),palette=require("./sandbox/palette.cjs"),png=require("./sandbox/indexed-png.cjs");
for(const s of snapshots){
 const pixels=infer(actual,s.theme,s.seed);
 const sample=fs.readFileSync(path.join(__dirname,"sandbox/samples",s.i+".png"));
 assert(sample.equals(png(pixels,palette(s.theme,s.light))));
 assert(s.peak<1000000);
}
const mints=require("./mints.json");
assert.equal(mints.length,2);
assert.equal(mints[0].collectionAddress,mints[1].collectionAddress);
assert.notEqual(mints[0].generator,mints[1].generator);
assert.notEqual(mints[0].itemAddress,mints[1].itemAddress);
for(const [i,r] of mints.entries()){
 assert.equal(r.index,i);assert.equal(r.theme,19);
 assert.equal(r.attributes.find(x=>x.trait_type==="Generator").value,String(i));
 assert([other,q][i][16].slice(0,4).includes(r.seed));
 assert(r.generatorSteps===103&&r.transactions===108&&r.peak<1e6&&Number(r.spent)<10);
}
const measurements={deployment:report.dep,bytes:report.bytes,storage,combinedGeneratorRent30d:(+old.fees+Number(storage.fees)).toFixed(9),snapshots};
fs.writeFileSync(path.join(__dirname,"results.json"),JSON.stringify(measurements,null,2)+"\n");
require("./demo.cjs");
console.log("Two NFTs verified",measurements.combinedGeneratorRent30d);