const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const path=require("node:path"),dir=__dirname;
const cat=require("./sandbox/catalog.cjs"),pal=require("./sandbox/palette.cjs"),png=require("./sandbox/indexed-png.cjs");
const all=require("./sandbox/infer.cjs"),filtered=require("./filtered/infer.cjs");
const weights=fs.readFileSync(path.join(dir,"sandbox/student.bin"));
const {ids}=require("./draws.json"),sets={};
for(const [k,n] of ids){const s=k/3|0;const list=sets[s]??=[];if(list.length<192)list.push([k,n]);}
const dup=require("./duplicates.json");
const stats=["census","scores"].map((name,i)=>{
 const a=require("./"+name+".json"),b=require("./safe-"+name+".json");
 return [a.compact,a.spectrum,b.spectrum].map(m=>m[i?"face_hits":"packing"]);
});
const dict={
  catalog:cat.toString(),palette:pal.toString(),png:png.toString(),
  compact:require("../compact/sandbox/infer.cjs").toString().replace("function infer(","function compact("),
  infer:all.toString(),filtered:filtered.toString().replace("function infer(","function filtered("),
  sets:JSON.stringify(sets),report:JSON.stringify([dup.spectrum.by_scene,dup.filtered.by_scene]),
  weights:weights.toString("base64"),stats:JSON.stringify(stats)
};
const html=fs.readFileSync(path.join(dir,"demo.html"),"utf8").replace(/\/\*(\w+)\*\//g,(_,s)=>{assert(Object.hasOwn(dict,s));return dict[s]});
class El{
  children=[];style={};innerHTML="";
  setAttribute(k,v){this[k]=v} append(c){this.children.push(c)} add(c){this.append(c)} replaceChildren(){this.children=[]}
}
const el={},ctx=vm.createContext({atob,btoa,Option:El,document:{getElementById:k=>el[k]??=new El(),createElement:()=>new El()}});
vm.runInContext(html.split("<script>")[1].split("</script>")[0],ctx);
const unpack=s=>Buffer.from(s.split(",")[1],"base64");
for(const pruned of [true,false]){
  el.mode.value=Number(pruned);el.mode.onchange();
  for(const n of [0,1,7,22,47]){
    const [k,r]=sets[6][n],idx=(pruned?filtered:all)(weights,k,r);
    assert(unpack(el.grid.children[n].children[0].src).equals(png(idx,pal(k,cat().light(r)))));
  }
  el.grid.children[2].onclick();el.grid.children[3].onclick();
  assert.equal(el.da.href,el.grid.children[2].children[0].src);
  assert.equal(el.db.href,el.grid.children[3].children[0].src);
  el.next.onclick();el.back.onclick();el.nearest.onclick();
  const p=pruned?"filtered":"sandbox";
  for(const f of fs.readdirSync(path.join(dir,p)).filter(f=>/^mint(-\d+)?\.json$/.test(f))){
    const {theme,seed}=require("./"+p+"/"+f);
    const actual=vm.runInContext("uri("+theme+","+seed+","+pruned+")",ctx);
    assert(unpack(actual).equals(fs.readFileSync(path.join(dir,p,f.replace(".json",".png")))));
    console.log("NFT verified",p,f);
  }
}
fs.writeFileSync(path.join(dir,"play.html"),html);
console.log("Offline demo verified");