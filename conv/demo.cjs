// Build and exercise the offline demo against a real sandbox mint.
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const src = __dirname;
const {join} = require("node:path");
const sandbox = join(src, "sandbox");
for (const file of ["mint.png", "mint.json", "results.json"]) {
  fs.copyFileSync(join(sandbox,file),join(src,file));
}
const base = require("../diversity.json").scenes;
const conv = require("./census.json").scenes;
const scores = require("./scores.json").models;
const html = fs.readFileSync(join(src,"demo.html"),"utf8").replace(
  /\/\*(\w+)\*\//g, (_,key) => ({
    catalog: require("../catalog.cjs").toString(),
    infer: require("./infer.cjs").toString(),
    palette: require("../palette.cjs").toString(),
    png: require("../indexed-png.cjs").toString(),
    weights: fs.readFileSync(join(src,"model.bin")).toString("base64"),
    mint: JSON.stringify(require("./mint.json")),
    counts: JSON.stringify(Object.fromEntries(Object.keys(base).map(s=>[s,[base[s].packing["0.3"],conv[s].packing["0.3"]]]))),
    hits: JSON.stringify([scores.hybrid.joint,scores.diverse.joint])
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
els.seed.value=524287;
els.scene.value=20;
els.coat.value=2;
els.scene.onchange();
assert(fs.readFileSync(join(sandbox,"samples/959.png")).equals(pixels()));
els.mint.onclick();
assert(minted.equals(pixels()));
fs.writeFileSync(join(src,"play.html"),html);
console.log("NFT and upper seed bound match Sandbox PNGs byte for byte");