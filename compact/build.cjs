// Use the same binary weights and reference outputs as accelerated Focus.
const fs = require("node:fs"), path = require("node:path"), assert = require("node:assert/strict");
const {emit,conv} = require("./unpack.cjs");
const probe=process.argv.includes("--probe");
const dir=path.join(__dirname,probe?"probe":"sandbox");
const src=path.join(__dirname,"../accelerated/fast");
fs.mkdirSync(dir,{recursive:true});
const write=(file,s)=>fs.writeFileSync(path.join(dir,file),s);
const read=file=>fs.readFileSync(path.join(src,file),"utf8").replaceAll("\r","");
const patch=(s,a,b)=>{
  const v=s.replace(a,()=>b);
  assert(v!==s,String(a));
  return v;
};
for(const name of ["catalog.cjs","cfg.boc","check.cjs","Collection.tolk","collection.cjs","expected.bin","format.cjs","indexed-png.cjs","infer.cjs","Item.tolk","keys.json","mint.cjs","palette.cjs","palettes.json","storage.cjs","student.bin","test.cjs"])
  fs.copyFileSync(path.join(src,name),path.join(dir,name));
let model=read("model.cjs");
model=patch(model,"function matrix(n, d, h) {","function matrix(n, d, h, wide=false) {");
model=patch(model,"      for (let row = base + stride - 2;",`
      if(wide) {
        for(let row=base+stride-1;row>=base;--row) {
          const K=d/16;
          for(let j=K-1-(K-1)%4;j>=0;j-=4) {
            const part=beginCell();
            for(let i=j;i<Math.min(j+4,K);i++) {
              let word=0n;
              const pos=w+(group*h+row)*d+(K-1-i)*16;
              for(let p=15;p>=0;--p)word=(word<<16n)+BigInt(data.readInt8(pos+p)+32);
              part.storeUint(word,246);
            }
            pairs=part.storeRef(pairs).endCell();
          }
        }
      } else for (let row = base + stride - 2;`);
model=model.replaceAll("matrix(4,256,128)","matrix(4,256,128,true)").replaceAll("matrix(4,128,64)","matrix(4,128,64,true)");
let kernels=require(path.join(src,"kernels.cjs"));
kernels=patch(kernels,/fun conv16\([\s\S]*?(?=fun pose\()/,[16,8].map(k=>emit(k)+conv(k)).join("\n")+"\n");
let g=read("Generate.tolk");
model=model.replaceAll("matrix(4,64,64)","matrix(4,64,64,true)");
kernels+=require("./pair.cjs");
g=patch(g,/        repeat\(8\) \{\s+var a=lo;[\s\S]*?(?=    \}\n    return \(left.endCell)/,`        (left,right)=pairChunk(x5,x4,x3,x2,x1,x0,lo,hi,left,right,coeff,page);
`);
model=patch(model,"hidden=matrix(1,80,64), correction=matrix(1,64,64)","hidden=matrix(1,80,64,true), correction=matrix(1,64,64,true)");
kernels+=require("./face.cjs");
g=patch(g,"var pix=tile.beginParse();\n    var tail=beginCell().endCell();","var pix=tile.beginParse();\n    var xs:array<int> = [];");
g=patch(g,"tail=beginCell().storeUint(word,246).storeRef(tail).endCell();","xs.push(word);");
g=patch(g,/    tail=beginCell\(\).storeUint\(word,246\)[\s\S]*?return correct\([^;]*;/,"    xs.push(word);\n    return restoreNet(xs,-(sum<<5),first,last,tile.beginParse());");
g=require("./png.cjs")(g);
if(!process.argv.includes("--stateless"))g=require("./cache.cjs")(g,patch);
const clean='assert((await bc.getContract(to)).accountState.state.data.equals(ready), "temporary job left behind");';
const test=patch(read("test.cjs"),"    const cost = fromNano(", "    "+clean+"\n    const cost = fromNano(");
write("test.cjs",test);
write("mint.cjs",patch(read("mint.cjs").replace("generatorSteps: gas.length,",`generatorSteps: gas.length,
      generatorForwardFees: fromNano(t.filter(tx=>tx.inMessage?.info.dest?.equals(gen)).reduce((s,tx)=>s+(tx.description.actionPhase?.totalFwdFees??0n),0n)),`),"    assert.equal(await balance(gen), oldGen);","    assert.equal(await balance(gen), oldGen);\n    "+clean.replace("getContract(to)","getContract(gen)")));
if(probe){
  // Profile one fixed case only, with unrelated model pages removed.
  model=patch(model,"dict.set(i, pages[i]);","dict.set(i, (i<=22 || [165,166,167,227].includes(i)) ? pages[i] : Cell.EMPTY);");
  model=patch(model,"const code = Cell.fromBase64", 'fs.writeFileSync("../compiled.fif",out.fiftCode); const code = Cell.fromBase64');
  write("test.cjs",patch(test,"check(txs);","console.log(gas.join(',')); check(txs);"));
}
write("model.cjs",model);
write("kernels.cjs","module.exports="+JSON.stringify(kernels)+";\n");
write("Generate.tolk",g);