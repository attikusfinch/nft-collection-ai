// Test actual selector bits and check the unchanged branch against Layout.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const {join} = require("node:path");
const prior = require("../layout/infer.cjs");
const infer = require("./infer.cjs");
const {light} = require("../catalog.cjs")();
const original = fs.readFileSync(join(__dirname,"../layout/model.bin"));
const model = fs.readFileSync(join(__dirname,"model.bin"));
assert(model.subarray(0,original.length).equals(original));
let retained=0, changed=0;
for(const [theme,seed] of require("../keys.json")){
  const old=prior(original,theme,seed),current=infer(model,theme,seed);
  if(seed<262144){
    assert.deepEqual(current,old);
    retained++;
  }else if(!Buffer.from(current).equals(Buffer.from(old))) changed++;
}
const tests=[];
for(let theme=0;theme<63;theme++){
  if(theme>=15&&theme<18)continue;
  for(let j=0;j<6;j++){
    const first=262144+((23573*j+theme*1877+4519)&65535);
    const frames=Array.from({length:4},(_,i)=>{
      const seed=first+(i<<16);
      assert.equal(light(seed),light(first));
      return infer(model,theme,seed);
    });
    const unique=new Set(frames.map(f=>Buffer.from(f).toString("base64"))).size;
    const mae=[];
    for(let a=0;a<4;a++)for(let b=0;b<a;b++){
      let delta=0;
      for(let k=0;k<16384;k++)delta+=Math.abs(frames[a][k]-frames[b][k]);
      mae.push(delta/16384);
    }
    tests.push({theme,first,unique,mae});
  }
}
const summary={retained,changed,sets:tests.length,
  fourDistinct:tests.filter(t=>t.unique===4).length,
  meanAbsoluteChange:tests.reduce((sum,v)=>sum+v.mae.reduce((a,b)=>a+b,0),0)/(tests.length*6)};
console.log(summary);
fs.writeFileSync(join(__dirname,"controls.json"),JSON.stringify(summary,null,2));
