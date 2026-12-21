const fs=require("node:fs");
const path=require("node:path");
const read=p=>fs.readFileSync(path.join(__dirname,p));
const json=p=>JSON.parse(read(p));
const data=["../accelerated/",""].map(p=>{
  const stats=json(p+"results.json");
  const mints=["mint","mint-135"].map(file=>json(p+file+".json"));
  return {
    gas:stats.summary.gas/1e6,
    storage:+stats.storage.fees,
    upload:+stats.dep.fees,
    mints:mints.map(m=>({fee:+m.fees,balance:+m.collection,seed:m.seed,peak:m.peak}))
  }
});
const html=read("template.html").toString().replace("/*DATA*/",JSON.stringify(data))
  .replace("/*PIRATE*/",read("mint.png").toString("base64"))
  .replace("/*CHEF*/",read("mint-135.png").toString("base64"));
fs.writeFileSync(path.join(__dirname,"report.html"),html);