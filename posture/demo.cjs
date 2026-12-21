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
const {layout:prior,posture:current} = require("./census.json");
const pattern = require("./pattern.json");
const aligned = require("./aligned.json");
const scores = require("./scores.json").models;
const weights=fs.readFileSync(join(src,"model.bin"));
const previous=fs.readFileSync(join(src,"../layout/model.bin"));
assert(previous.equals(weights.subarray(0,previous.length)));
const example=extras.includes("mint-135.json")?"mint-135":"mint";
const nft=require(join(src,example+".json"));
const html = fs.readFileSync(join(src,"demo.html"),"utf8").replace(
  /\/\*(\w+)\*\//g, (_,key) => ({
    catalog: require("../catalog.cjs").toString(),
    infer: require("./infer.cjs").toString(),
    original: require("../layout/infer.cjs").toString().replace("function infer(", "function original("),
    priorLength: previous.length,
    palette: require("../palette.cjs").toString(),
    png: require("../indexed-png.cjs").toString(),
    weights: weights.toString("base64"),
    mint: JSON.stringify(nft),
    counts: JSON.stringify(Object.fromEntries(Object.keys(prior.by_scene).map(s=>[s,[prior.by_scene[s].packing,current.by_scene[s].packing,prior.by_scene[s].blurred,current.by_scene[s].blurred]]))),
    repeat: JSON.stringify([pattern.layout[8].energy*100,pattern.posture[8].energy*100]),
    fees: JSON.stringify([+require("../layout/mint.json").fees,+nft.fees]),
    perScene: JSON.stringify([scores.layout.by_scene,scores.posture.by_scene]),
    aligned: JSON.stringify([aligned.layout.by_scene,aligned.posture.by_scene]),
    faces: JSON.stringify([scores.layout.face_hits,scores.posture.face_hits])
  })[key]
);
class Element {
  children=[];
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
els.swap.onclick();
assert(+els.seed.value<262144);
els.mint.onclick();
assert(minted.equals(pixels()));
assert.equal(els.scene.children.length,20);
assert.equal(els.coat.children.length,3);
els.random.onclick();
assert.equal(els.images.children.length,4);
assert.equal(els.before.children.length,4);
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