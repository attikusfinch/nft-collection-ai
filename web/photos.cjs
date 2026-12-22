// Build a small set of real Prism examples without shipping the network to the browser.
const fs=require('node:fs'),path=require('node:path');
const {join}=path, root=join(__dirname,'..'),sandbox=join(root,'prism/sandbox');
const infer=require(join(sandbox,'infer.cjs')),png=require(join(sandbox,'indexed-png.cjs')),
 palette=require(join(sandbox,'palette.cjs')),{light}=require(join(sandbox,'catalog.cjs'))();
const weights=fs.readFileSync(join(sandbox,'student.bin')),queue=require('../prism/queue.json');
const folder=join(root,'docs/cats');
fs.mkdirSync(folder,{recursive:true});
const seeds={};
for(let theme=0;theme<63;theme++) {
 if(Math.floor(theme/3)===5)continue;
 const row=queue[theme>=18?theme-3:theme].slice(0,4);
 seeds[theme]=row;
 for(let [i,s] of row.entries()){
  const bytes=png(infer(weights,theme,s),palette(theme,light(s)));
  fs.writeFileSync(join(folder,theme+'-'+i+'.png'),bytes);
 }
}
fs.writeFileSync(join(folder,'seeds.json'),JSON.stringify(seeds));