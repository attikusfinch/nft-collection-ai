// Keep the previously published contracts and checkpoints untouched.
const {execFileSync}=require("node:child_process");
const path=require("node:path"),fs=require("node:fs"),assert=require("node:assert/strict");
const dir=path.join(__dirname,process.argv.includes('--admin')?'admin-build':'sandbox');
const root=path.dirname(__dirname);
const queue=require("./queue.json");
assert.equal(queue.length,60);
for(const row of queue) {
  assert.equal(row.length,64);
  assert.equal(new Set(row).size,64);
  for(let j=0;j<64;j+=16) assert.equal(new Set(row.slice(j,j+16).map(n=>n>>>15)).size,16);
}
execFileSync(process.execPath,[path.join(root,"spectrum/build.cjs"),"--out",dir,"--first",path.join(__dirname,"a"),"--second",path.join(__dirname,"b")],{stdio:"inherit"});
require("./generator-admin.cjs")(dir);
fs.copyFileSync(path.join(root,"variety","Collection.tolk"),path.join(dir,"Collection.tolk"));
fs.copyFileSync(path.join(root,"variety","collection.cjs"),path.join(dir,"variety.cjs"));
for(const name of ["Edition.tolk","collection.cjs","queue.json","check.cjs"]) fs.copyFileSync(path.join(__dirname,name),path.join(dir,name));
// The Python reference vectors are only used by the inference tests.
const reference=path.join(__dirname,"expected.bin");
if(!process.argv.includes('--admin')) fs.copyFileSync(reference,path.join(dir,"expected.bin"));
// PLTE remains one precomputed header per (theme, light). No color math in TVM.
const tables=require("./palettes.json").map(row=>{
  if(row===null) return null;
  assert.equal(row.length,3072);
  return Array.from({length:4},(_,i)=>Buffer.from(row.slice(768*i,768*i+768)).toString("base64"));
});
const code=`function palette(theme, light=0) {
  const tables=${JSON.stringify(tables)};
  if (!Number.isInteger(theme) || !Number.isInteger(light) || !tables[theme]?.[light]) throw Error("Unknown theme");
  return Uint8Array.from(atob(tables[theme][light]),c=>c.charCodeAt(0));
}
module.exports=palette;\n`;
fs.writeFileSync(path.join(dir,"palette.cjs"),code);
fs.copyFileSync(path.join(__dirname,"palettes.json"),path.join(dir,"palettes.json"));
console.log("Prism assembled",dir);
