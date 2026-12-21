// Standalone comparison, running the exact same quantized generator as Spectrum.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const cat=require("./sandbox/catalog.cjs"),infer=require("./sandbox/infer.cjs");
const palette=require("./sandbox/palette.cjs"),indexedPng=require("./sandbox/indexed-png.cjs");
const file=n=>path.join(__dirname,n);
const weights=fs.readFileSync(file("sandbox/student.bin"));
const summary=require("./report.json").summary;
const examples=require("./examples.json");
const mask=require("../spectrum/guard.json").mask;
function family(t,s){
  const i=t>=18?t-3:t;
  return i*16+(s>>16)*2+((s>>15&1)*mask[i][s>>16]);
}
for(const [s,pair] of Object.entries(examples)){
  for(const v of pair){
    const keys=v.ids.map(([t,r])=>family(t,r));
    v.first=keys.findIndex((u,i)=>keys.indexOf(u)!==i)+1;
    v.bases=new Set(keys.slice(0,48)).size;
  }
  assert(pair[1].first>=(s==="6"?37:25));
}
const values={
  catalog:cat.toString(),palette:palette.toString(),png:indexedPng.toString(),
  compact:require("../compact/sandbox/infer.cjs").toString().replace("function infer(","function compact("),
  infer:infer.toString(),weights:weights.toString("base64"),
  examples:JSON.stringify(Object.fromEntries(Object.entries(examples).map(([k,pair])=>[k,pair.map(v=>({...v,ids:v.ids.slice(0,48)}))]))),
  summary:JSON.stringify(summary)
};
const html=fs.readFileSync(file("demo.html"),"utf8").replace(/\/\*(\w+)\*\//g,(_,key)=>{
  assert(Object.hasOwn(values,key));return values[key];
});
assert.deepEqual(examples[6][1].ids,require("./contract.json").history.slice(0,192).map(r=>r.slice(0,2)));
for(const [key,pair] of Object.entries(examples)){
  for(const [k,r] of pair[1].ids){
    assert.equal(Math.floor(k/3),Number(key));
    assert(require("./queue.json")[k-(k>=18?3:0)].includes(r));
  }
}
if(fs.existsSync(file("sandbox/mint.json"))){
  const mint=require("./sandbox/mint.json"),{theme,seed}=mint;
  assert.equal(mint.index,0);assert.equal(Math.floor(theme/3),6);
  assert(require("./queue.json")[theme-3].slice(0,4).includes(seed));
  assert(Number(mint.spent)<10);
  const bytes=indexedPng(infer(weights,theme,seed),palette(theme,cat().light(seed)));
  assert(fs.readFileSync(file("sandbox/mint.png")).equals(bytes));
  for(const ext of [".png",".json"])fs.copyFileSync(file("sandbox/mint"+ext),file("mint"+ext));
  console.log("NFT verified",theme,seed,mint.fees);
}
fs.writeFileSync(file("play.html"),html);