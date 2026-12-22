// Offline inference using the same integer code as the PNG parity tests.
const fs=require("node:fs"), path=require("node:path"), assert=require("node:assert/strict");
const load=name=>fs.readFileSync(path.join(__dirname,name));
const weights=load("sandbox/student.bin");
const catalog=require("./sandbox/catalog.cjs");
const palette=require("./sandbox/palette.cjs");
const png=require("./sandbox/indexed-png.cjs");
const infer=require("./sandbox/infer.cjs");
const queue=require("./queue.json");
const {fromNano}=require("@ton/core");
const {price}=require("./sandbox/collection.cjs");
const preview=process.argv.includes("--queue");
const mint=preview ? {theme:18,seed:queue[15][0]} : require("./sandbox/mint.json");
if(!preview) {
  const actual=png(infer(weights,mint.theme,mint.seed),palette(mint.theme,catalog().light(mint.seed)));
  assert(load("sandbox/mint.png").equals(Buffer.from(actual)));
}
const parts={
 price:fromNano(price),
 compact:require("../compact/sandbox/infer.cjs").toString().replace("function infer(","function compact("),
 infer:infer.toString(), catalog:catalog.toString(), palette:palette.toString(), png:png.toString(),
 bytes:weights.toString("base64"),queue:JSON.stringify(queue),
 start:JSON.stringify({theme:mint.theme,seed:mint.seed})
};
const doc=load("demo.html").toString().replace(/\/\*(\w+)\*\//g,(_,k)=>{
 assert(Object.hasOwn(parts,k));
 return parts[k];
});
fs.writeFileSync(path.join(__dirname,"play.html"),doc);
