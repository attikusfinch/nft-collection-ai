// Assemble two independent generator addresses and the routed collection.
// Run npm run build:variety first. Generator 1 reuses the Compact bytecode.
const fs=require("node:fs"),path=require("node:path"),assert=require("node:assert/strict");
const root=__dirname,dir=path.join(root,"sandbox");
fs.mkdirSync(dir,{recursive:true});
for(const file of ["Collection.tolk","collection.cjs","queue.json"]){
 const src=path.join(root,file);
 if(fs.existsSync(src))fs.copyFileSync(src,path.join(dir,file));
}
const compact=path.join(root,"../compact/sandbox");
for(const file of ["Item.tolk","cfg.boc","catalog.cjs","palette.cjs","indexed-png.cjs","format.cjs","test.cjs","storage.cjs","keys.json","Generate.tolk","kernels.cjs","model.cjs","infer.cjs"])
 fs.copyFileSync(path.join(compact,file),path.join(dir,file));
const student=Buffer.concat(["model.bin","restore.bin"].map(f=>fs.readFileSync(path.join(root,f))));
assert.equal(student.length,3069120);
assert(!student.equals(fs.readFileSync(path.join(compact,"student.bin"))));
fs.writeFileSync(path.join(dir,"student.bin"),student);
console.log("Compact generator assembled with new weights");