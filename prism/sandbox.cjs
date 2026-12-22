// Separate deployment measurements from fixtures bootstrapped with the same ready state.
const {execFileSync}=require('node:child_process');
const path=require('node:path'),fs=require('node:fs'),assert=require('node:assert/strict');
const dir=path.join(__dirname,"sandbox");
const run=(file,...args)=>execFileSync(process.execPath,[file,...args],{cwd:dir,stdio:'inherit'});
const read=name=>JSON.parse(fs.readFileSync(path.join(dir,name),'utf8'));
if(!process.argv.includes("--collect")){
  run('test.cjs','--upload');
  const {dep,cells}=read("results.json");
  fs.writeFileSync(path.join(dir,"upload.json"),JSON.stringify({dep,cells},null,2));
  run('storage.cjs');
  for(const i of [248,721]) run('test.cjs','--warm',String(i));
  run('overflow.cjs','--warm','959');
  run('mint.cjs');
  run('mint.cjs','black cat moon');
}
run('check.cjs');
const upload=read("upload.json"),storage=read("storage.json");
const samples=[248,721].map(i=>read("warm-"+i+".json").samples[0]);
const overflow=read("overflow-959.json").samples[0];
assert.equal(upload.dep.pages,457);
assert.equal(upload.cells,storage.cells);
assert.equal(new Set(samples.map(x=>x.bank)).size,2);
assert([...samples,overflow].every(x=>x.peak<1000000 && x.count===103));
const report={...upload,mode:"warm",samples,overflow};
for(const name of ['mint','mint-10']){
  const m=read(name+".json");
  assert(m.generatorSteps===103 && m.peak<1000000);
  assert.equal(m.index,0);
  assert.equal(m.prompt,name==='mint'?'cat pirate':'black cat moon');
}
for(const name of ['mint.png','mint.json','mint-10.png','mint-10.json','storage.json']){
  fs.copyFileSync(path.join(dir,name),path.join(__dirname,name));
}
fs.writeFileSync(path.join(__dirname,"results.json"),JSON.stringify(report,null,2));
run('../demo.cjs');
