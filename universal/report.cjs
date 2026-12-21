const fs = require("node:fs");
const path = require("node:path");
const read = file => fs.readFileSync(path.join(__dirname,file));
const json = file => JSON.parse(read(file));
const data = {...json("scores.json"),...json("../accelerated/results.json").summary};
data.fees=["focus","accelerated"].map(folder=>["mint","mint-135"].reduce((s,n)=>s+Number(json("../"+folder+"/"+n+".json").fees)/2,0));
const html=read("report.html").toString().replace("/*DATA*/",JSON.stringify(data)).replace("/*PNG*/",read("compare.png").toString("base64"));
fs.writeFileSync(path.join(__dirname,"compare.html"),html);