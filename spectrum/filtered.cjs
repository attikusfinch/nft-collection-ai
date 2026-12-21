// Optional offline calibration. Compile the same 480 decisions into JS and Tolk.
const fs=require("node:fs"),path=require("node:path"),assert=require("node:assert/strict");
const {execFileSync}=require("node:child_process");
const dir=path.join(__dirname,"filtered");
const {mask,enabled}=require("./guard.json");
const bits=mask.flat();
assert.equal(bits.length,480);
assert(bits.every(v=>v===0||v===1));
assert.equal(bits.reduce((a,b)=>a+b),enabled);
const word=i=>"0x"+BigInt("0b"+bits.slice(i,i+240).reverse().join("")).toString(16);
execFileSync(process.execPath,[path.join(__dirname,"build.cjs"),"--out",dir],{stdio:"inherit"});
function transform(file,reps){
  const name=path.join(dir,file);
  let s=fs.readFileSync(name,"utf8");
  for(const [old,value] of reps){
    assert(s.includes(old),old);
    s=s.replace(old,()=>value);
  }
  fs.writeFileSync(name,s);
}
transform("Generate.tolk",[
  ["fun light(seed:int)",`fun chooseBank(theme:int, seed:int): int {
    if ((seed & 32768) == 0) { return 0; }
    val pos = 8 * (theme >= 18 ? theme - 3 : theme) + (seed >> 16);
    if (pos < 240) { return (${word(0)} >> pos) & 1; }
    return (${word(240)} >> (pos - 240)) & 1;
}

fun light(seed:int)`],
  ["226*((seed>>15)&1)", "226*chooseBank(theme,seed)"],
  ["226*((j.seed>>15)&1)", "226*chooseBank(j.theme,j.seed)"],
]);
const pick='((seed>>>15)&1)*(Number("'+bits.join('')+'"[8*(theme>=18?theme-3:theme)+(seed>>>16)])||0)';
transform("infer.cjs",[["((seed>>>15)&1)*stride","("+pick+")*stride"]]);
transform("check.cjs",[["assert.equal(changed,480);","assert.equal(changed,"+enabled+");"]]);
for(const file of ["test.cjs","overflow.cjs"])transform(file,[["bank: (seed >> 15) & 1","bank: "+pick]]);
const truth=path.join(__dirname,"safe-expected.bin");
if(fs.existsSync(truth))fs.copyFileSync(truth,path.join(dir,"expected.bin"));
else {
  // Never leave unfiltered labels in a filtered build.
  fs.rmSync(path.join(dir,"expected.bin"),{force:true});
  console.log("Mint-only build. Export the filtered PyTorch fixtures for check.cjs.");
}