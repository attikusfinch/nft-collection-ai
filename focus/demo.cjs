// Build and exercise the offline demo against a real sandbox mint.
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const src = __dirname;
const {join} = require("node:path");
const sandbox = join(src, "sandbox");
const extras = fs.readdirSync(sandbox).filter(n => /^mint-\d+\.(json|png)$/.test(n));
for (const file of ["mint.png", "mint.json", "results.json", "storage.json", ...extras]) {
  fs.copyFileSync(join(sandbox,file),join(src,file));
}
const prior=require("../portrait/census.json").by_scene;
const current=require("./census.json").by_scene;
const stats=Object.values(require("./scores.json"));
const nft=require("./mint.json");
const example="mint";
const weights=Buffer.concat(["model.bin","restore.bin"].map(n=>fs.readFileSync(join(src,n))));
assert(weights.equals(fs.readFileSync(join(sandbox,"student.bin"))));
const previous=fs.readFileSync(join(src,"../portrait/model.bin"));
assert(previous.subarray(256).equals(weights.subarray(256,previous.length)));
const detail=fs.readFileSync(join(src,"../detail/model.bin"));
const detailCount=require("../detail/census.json").by_scene;
const values={
  middle:require("../detail/sandbox/infer.cjs").toString().replace("function infer(", "function middle("),
  detailWeights:detail.toString("base64"),
  catalog:require("../catalog.cjs").toString(),
  infer:require("./sandbox/infer.cjs").toString(),
  original:require("./sandbox/portrait.cjs").toString().replace("function infer(", "function original("),
  palette:require("../palette.cjs").toString(),
  png:require("../indexed-png.cjs").toString(),
  weights:weights.toString("base64"),
  old:previous.subarray(0,256).toString("base64"),
  baseLength:previous.length,
  mint:JSON.stringify(nft),
  counts:JSON.stringify(Object.fromEntries(Object.keys(current).map(s=>[s,[prior[s],detailCount[s],current[s]]]))),
  perScene:JSON.stringify(stats.map(s=>s.by_scene)),
  faces:JSON.stringify(stats.map(s=>s.face_hits)),
  contrast:JSON.stringify(stats.map(s=>s.faces.contrast)),
  fees:JSON.stringify([+require("../portrait/mint.json").fees,+require("../detail/mint.json").fees,+nft.fees]),
  correlations:JSON.stringify(stats.map(s=>s.faces.correlation))
};
const html=fs.readFileSync(join(src,"demo.html"),"utf8").replace(/\/\*(\w+)\*\//g,(_,key)=>{
  assert(Object.hasOwn(values,key),key);
  return values[key];
});
class Element {
  children=[];style={};
  add(x){this.children.push(x)}
  append(x){this.children.push(x)}
  replaceChildren(){this.children=[]}
  checkValidity(){return Number.isInteger(+this.value)&&+this.value>=0&&+this.value<=524287}
}
const els = {};
vm.runInNewContext(html.split("<script>")[1].split("</script>")[0],{
  document:{getElementById:id=>(els[id]??=new Element()),createElement:()=>new Element()},
  Option:Element,atob,btoa,
});
const pixels=()=>Buffer.from(els.save.href.split(",")[1],"base64");
const minted=fs.readFileSync(join(src,example+".png"));
assert(+els.seed.value>=262144);
const initial=+els.seed.value;
const theme=3*+els.scene.value + +els.coat.value;
for(let j=0;j<4;j++){
  const id=initial^(j<<16);
  const frame=require("../indexed-png.cjs")(require("./sandbox/portrait.cjs")(previous,theme,id),require("../palette.cjs")(theme,require("../catalog.cjs")().light(id)));
  els.images.children[j].onclick();
  assert.equal(+els.seed.value,id);
  assert(Buffer.from(els.left.src.split(",")[1],"base64").equals(frame));
  const mid=require("../indexed-png.cjs")(require("../detail/sandbox/infer.cjs")(detail,theme,id),require("../palette.cjs")(theme,require("../catalog.cjs")().light(id)));
  assert(Buffer.from(els.center.src.split(",")[1],"base64").equals(mid));
  assert.equal(els.right.src,els.save.href);
  els.toggle.onclick();
  const base=require("../indexed-png.cjs")(require("./sandbox/portrait.cjs")(weights.subarray(0,previous.length),theme,id),require("../palette.cjs")(theme,require("../catalog.cjs")().light(id)));
  assert(Buffer.from(els.right.src.split(",")[1],"base64").equals(base));
  els.toggle.onclick();
  assert.equal(els.right.src,els.save.href);
  assert(els.save.download.endsWith("-"+id+".png"));
}
els.zoom.onclick();
assert.equal(els.compare.className,"compare zoomed");
els.zoom.onclick();
assert.equal(els.compare.className,"compare");
els.swap.onclick();
assert(+els.seed.value<262144);
els.mint.onclick();
assert(minted.equals(pixels()));
for(const name of extras.filter(n=>n.endsWith(".json"))){
  const {seed,theme}=require(join(src,name));
  els.scene.value=Math.floor(theme/3);
  els.coat.value=theme%3;
  els.seed.value=seed;
  els.scene.onchange();
  assert(fs.readFileSync(join(src,name.replace(".json",".png"))).equals(pixels()));
}
assert.equal(els.scene.children.length,20);
assert.equal(els.coat.children.length,3);
els.random.onclick();
assert.equal(els.images.children.length,4);
els.seed.value=524287;
els.scene.value=20;
els.coat.value=2;
els.scene.onchange();
assert(fs.readFileSync(join(sandbox,"samples/959.png")).equals(pixels()));
els.mint.onclick();
assert(minted.equals(pixels()));
const reports=[require("./results.json"),...fs.readdirSync(sandbox).filter(n=>/^warm-\d+\.json$/.test(n)).map(n=>require(join(sandbox,n)))];
const cases=reports.flatMap(r=>r.samples);
const banks=new Set(cases.map(({theme,seed})=>4*(seed>>18)+Math.floor((theme>=18?theme-3:theme)/15)));
assert.equal(banks.size,8);
for(const {theme,seed,i} of cases){
  els.scene.value=Math.floor(theme/3);
  els.coat.value=theme%3;
  els.seed.value=seed;
  els.scene.onchange();
  assert(fs.readFileSync(join(sandbox,"samples/"+i+".png")).equals(pixels()));
}
fs.writeFileSync(join(src,"results.json"),JSON.stringify({...reports[0],samples:cases},null,2));
fs.writeFileSync(join(src,"play.html"),html);
console.log("NFT and upper seed bound match Sandbox PNGs byte for byte");