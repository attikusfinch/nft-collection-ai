const fs=require("node:fs"),path=require("node:path"),assert=require("node:assert/strict"),vm=require("node:vm");
const read=file=>fs.readFileSync(path.join(__dirname,file));
const minted=fs.existsSync(path.join(__dirname,"mints.json"))?require("./mints.json"):[];
const values={
 minted:JSON.stringify(minted.map(({index,theme,seed})=>({index,theme,seed}))),
 catalog:require("./sandbox/catalog.cjs").toString(),
 compact:require("./sandbox/infer.cjs").toString().replace("function infer(","function compact("),
 infer:require("../spectrum/filtered/infer.cjs").toString(),
 palette:require("./sandbox/palette.cjs").toString(),
 png:require("./sandbox/indexed-png.cjs").toString(),
 weights:JSON.stringify(["../spectrum/filtered/student.bin","sandbox/student.bin"].map(f=>read(f).toString("base64"))),
 queues:JSON.stringify([require("../variety/queue.json"),require("./queue.json")]),
 report:JSON.stringify(require("./scores.json"))
};
const html=read("demo.html").toString().replace(/\/\*(\w+)\*\//g,(_,k)=>{assert(Object.hasOwn(values,k));return values[k]});
class El{
 children=[];style={};innerHTML="";
 setAttribute(k,v){this[k]=v} append(...v){this.children.push(...v)} add(c){this.append(c)} replaceChildren(){this.children=[]}
}
const el={},ctx=vm.createContext({atob,btoa,Option:El,document:{getElementById:k=>el[k]??=new El(),createElement:()=>new El()}});
vm.runInContext(html.split("<script>")[1].split("</script>")[0],ctx);
assert.equal(el.a.children.length,4);
assert.equal(el.b.children.length,4);
const first=el.b.children[0].href;
el.next.onclick();assert.notEqual(el.b.children[0].href,first);
el.prev.onclick();assert.equal(el.b.children[0].href,first);
el.scene.value="20";el.coat.value="2";el.scene.onchange();assert.notEqual(el.b.children[0].href,first);
if(fs.existsSync(path.join(__dirname,"mints.json"))){
 const records=require("./mints.json");
 for(const r of records){
    const g=r.index;
    const bytes=vm.runInContext("frame("+g+","+r.theme+","+r.seed+")",ctx);
    assert(Buffer.from(bytes.split(",")[1],"base64").equals(read("mint-"+g+".png")));
    console.log("NFT verified",g,r.seed,r.fees);
 }
}
fs.writeFileSync(path.join(__dirname,"play.html"),html);