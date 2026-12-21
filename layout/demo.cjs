// Build and exercise the offline demo against a real sandbox mint.
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const src = __dirname;
const {join} = require("node:path");
const sandbox = join(src, "sandbox");
for (const file of ["mint.png", "mint.json", "results.json", "storage.json"]) {
  fs.copyFileSync(join(sandbox,file),join(src,file));
}
const {direct:prior,layout:current} = require("./census.json");
const pattern = require("./pattern.json");
const aligned = require("./aligned.json");
const scores = require("./scores.json").models;
const html = fs.readFileSync(join(src,"demo.html"),"utf8").replace(
  /\/\*(\w+)\*\//g, (_,key) => ({
    catalog: require("../catalog.cjs").toString(),
    infer: require("./infer.cjs").toString(),
    original: require("../direct/infer.cjs").toString().replace("function infer(", "function original("),
    previous: fs.readFileSync(join(src,"../direct/model.bin")).toString("base64"),
    palette: require("../palette.cjs").toString(),
    png: require("../indexed-png.cjs").toString(),
    weights: fs.readFileSync(join(src,"model.bin")).toString("base64"),
    mint: JSON.stringify(require("./mint.json")),
    counts: JSON.stringify(Object.fromEntries(Object.keys(prior.by_scene).map(s=>[s,[prior.by_scene[s].packing,current.by_scene[s].packing,prior.by_scene[s].blurred,current.by_scene[s].blurred]]))),
    repeat: JSON.stringify([pattern.direct[8].energy*100,pattern.layout[8].energy*100]),
    fees: JSON.stringify([+require("../direct/mint.json").fees,+require("./mint.json").fees]),
    perScene: JSON.stringify([scores.direct.by_scene,scores.layout.by_scene]),
    aligned: JSON.stringify([aligned.direct.by_scene,aligned.layout.by_scene]),
    faces: JSON.stringify([scores.direct.face_hits,scores.layout.face_hits])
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
const minted=fs.readFileSync(join(src,"mint.png"));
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
fs.writeFileSync(join(src,"play.html"),html);
console.log("NFT and upper seed bound match Sandbox PNGs byte for byte");