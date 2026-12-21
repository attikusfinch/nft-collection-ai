// Verify every saved Sandbox PNG against both integer implementations.
const fs = require("node:fs"),path=require("node:path"),assert=require("node:assert/strict");
const {execFileSync}=require("node:child_process");
for (const dir of ["sandbox","filtered"]) {
  const base=path.join(__dirname,dir),prefix=dir==="sandbox"?"":"safe-";
  const read=file=>fs.readFileSync(path.join(base,file));
  const save=(file,data)=>fs.writeFileSync(path.join(__dirname,prefix+file),data);
  const load=file=>JSON.parse(read(file));
  execFileSync(process.execPath,["check.cjs"],{cwd:base,stdio:"inherit"});
  const ref=read("expected.bin");
  const samples=fs.readdirSync(base).filter(f=>/^(warm|overflow)-\d+\.json$/.test(f)).flatMap(f=>{
    const fallback=f.startsWith("overflow");
    return load(f).samples.map(r=>{
      const png=read("samples/"+(fallback?"overflow-":"")+r.i+".png");
      const wanted=require("./"+dir+"/indexed-png.cjs")(ref.subarray(r.i*16384,(r.i+1)*16384),require("./"+dir+"/palette.cjs")(r.theme,r.light));
      assert(png.equals(wanted));
      assert(r.count===103&&r.peak<1000000&&Number(r.cost)<7.2);
      return {...r,fallback};
    });
  }).sort((a,b)=>a.i-b.i);
  const ordinary=samples.filter(s=>!s.fallback);
  const groups=new Set(ordinary.map(r=>r.bank*8+(r.seed>>18)*4+Math.floor((r.theme>=18?r.theme-3:r.theme)/15)));
  if (!prefix) {
    assert.equal(groups.size,16);
    assert(samples.some(r=>r.fallback));
  } else {
    assert(ordinary.some(r=>r.bank===0&&(r.seed&32768)));
    assert(ordinary.some(r=>r.bank===1));
  }
  const storage=load("storage.json");
  assert(storage.cells<65536);
  const dep=prefix?null:load("results.json");
  if(dep) {
    assert.equal(dep.cells,storage.cells);
    assert.equal(dep.dep.pages,457);
  }
  for(const name of prefix?["mint"]:["mint","mint-135"]){
    const m=load(name+".json");
    assert(m.generatorSteps===103&&m.transactions===108&&m.peak<1000000&&Number(m.spent)<10);
    for(const ext of [".png",".json"])save(name+ext,read(name+ext));
  }
  const report={dep:dep?.dep??null,storage,samples};
  save("results.json",JSON.stringify(report,null,2)+"\n");
  console.log(dir,ordinary.length,Math.max(...samples.map(s=>s.peak)),storage);
}