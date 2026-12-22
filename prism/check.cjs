const assert=require("node:assert/strict"),fs=require("node:fs");
const {toNano}=require("@ton/core"),{price}=require("./collection.cjs");
assert.equal(price,toNano("10"));
const {reference}=require("./mint.cjs"),{verify}=require("./test.cjs");
const palette=require("./palette.cjs"),png=require("./indexed-png.cjs"),{light}=require("./catalog.cjs")();
const keys=require("./keys.json"),expected=fs.readFileSync("expected.bin");
assert.equal(keys.length,960);
assert.equal(new Set(keys.map(([theme,s])=>theme*16+(s>>>15))).size,960);
assert.equal(expected.length,keys.length*16384);
for(const [i,[theme,s]] of keys.entries()) {
  const raw=reference(theme,s);
  assert(raw.equals(expected.subarray(i*16384,(i+1)*16384)),"PyTorch mismatch "+i);
  const level=light(s);
  assert(verify(Buffer.from(png(raw,palette(theme,level))),theme,"color",level).equals(raw));
}
console.log("Verified all 960 integer fixtures and PNGs");
for(const file of fs.readdirSync(".").filter(f=>/^(mint(-\d+)?|results|warm-\d+|overflow-\d+)\.json$/.test(f))){
 const report=require("./"+file);
 for(const item of report.samples??[report]){
   const prefix=file.startsWith("overflow-") ? "samples/overflow-" : "samples/";
   const image=fs.readFileSync(item.i==null?file.replace(".json",".png"):prefix+item.i+".png");
   const raw=reference(item.theme,item.seed);
   assert(image.equals(png(raw,palette(item.theme,item.light))),file);
   assert(item.peak<1000000);
   assert.equal(item.generatorSteps??item.count,103);
   if (item.i==null) {
     assert.equal(toNano(item.price),price);
     const spent=toNano(item.spent);
     assert(spent>=price && spent<price+toNano("0.01"));
     assert.equal(spent,toNano(item.fees)+toNano(item.item)+toNano(item.collection));
     const q=require("./queue.json")[item.theme-(item.theme>=18?3:0)];
     assert(q.slice(0,4).includes(item.seed),"Mint seed is outside the first quartet");
   } else assert(toNano(item.cost)<toNano("7.20"));
 }
 console.log(file,"OK");
}
