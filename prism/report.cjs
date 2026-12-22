// Reproducible pairs from the first common random test inputs, before queue selection.
const fs=require("node:fs"),path=require("node:path");
const load=p=>fs.readFileSync(path.join(__dirname,p));
const scores=require("./scores.json");
const joint=require("./joint.json");
for(const [key,v] of Object.entries(scores.random)){
 assertCount(v.n,joint.random[key].n);
 v.joint=joint.random[key].correct;
}
function assertCount(a,b){if(a!==b)throw Error("Mismatched comparison sizes");}
const shared=require("./paired.json");
const {scenes,light}=require("./sandbox/catalog.cjs")();
const original=require("../variety/sandbox/palette.cjs"),palette=require("./sandbox/palette.cjs"),png=require("./sandbox/indexed-png.cjs");
const before=require("../variety/sandbox/infer.cjs"),after=require("./sandbox/infer.cjs");
const a=load("../variety/sandbox/student.bin"),b=load("sandbox/student.bin");
function file(x,p){return Buffer.from(png(x,p)).toString("base64")}
const groups=scenes.flatMap((scene,s)=>{
 if(!scene)return [];
 const candidates=[0,1,2].map(c=>shared.filter(([k])=>k===s*3+c));
 const samples=candidates.map(list=>list.slice(0,2).map(([k,r])=>{
  const colors=palette(k,light(r));
  return [r,file(before(a,k,r),original(k,light(r))),file(after(b,k,r),colors)];
 }));
 return [{title:scene[0],samples}];
});
const template=load("report.html").toString();
fs.writeFileSync(path.join(__dirname,"pairs.html"),template.replace("/*DATA*/[]",JSON.stringify(groups)).replace("/*SCORES*/{}",JSON.stringify(scores.random)));