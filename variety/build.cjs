// Assemble a separate collection sandbox with the exact Spectrum filtered generator.
const fs=require("node:fs"),path=require("node:path"),assert=require("node:assert/strict");
const source=path.join(__dirname,"../spectrum/filtered"), dest=path.join(__dirname,"sandbox");
fs.mkdirSync(dest,{recursive:true});
const queue=require("./queue.json");
assert.equal(queue.length,60);
const mask=require("../spectrum/guard.json").mask;
for(const [i,row] of queue.entries()){
  const limit=i>=15&&i<18?12:8;
  const bases=row.slice(0,limit).map(s=>(s>>16)*2+((s>>15&1)*mask[i][s>>16]));
  assert.equal(new Set(bases).size,limit,"Early repeated base in theme "+i);
  assert.equal(row.length,64);
  assert.equal(new Set(row).size,64);
  for(const seed of row)assert(Number.isInteger(seed)&&seed>=0&&seed<524288&&(seed&32767)>=4);
  for(let i=0;i<16;i++)assert.equal(row.filter(s=>(s>>15)===i).length,4);
}
for(const file of ["Item.tolk","Generate.tolk","catalog.cjs","cfg.boc","format.cjs","indexed-png.cjs","infer.cjs","kernels.cjs","mint.cjs","model.cjs","palette.cjs","palettes.json","student.bin","test.cjs"])
  fs.copyFileSync(path.join(source,file),path.join(dest,file));
for(const file of ["Collection.tolk","Edition.tolk","collection.cjs","queue.json"])
  fs.copyFileSync(path.join(__dirname,file),path.join(dest,file));
// Make offline draw previews follow the same queue as the deployed collection.
const file=path.join(dest,"catalog.cjs");
const catalog=fs.readFileSync(file,"utf8");
const start=catalog.indexOf("  // Demo uses the same cycle rules");
const end=catalog.indexOf("  return { scenes, coats");
assert(start>0&&end>start);
const deck="  function deck(random=Math.random){return ("+require("./draws.cjs").toString()+")("+JSON.stringify(queue)+",random)}\n";
fs.writeFileSync(file,catalog.slice(0,start)+deck+catalog.slice(end));
console.log("60 queues, 3840 distinct theme/seed pairs");
