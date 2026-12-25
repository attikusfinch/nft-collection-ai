// Render the reserved requests and seeds with one model for compare.py.
const fs=require('node:fs');
const {load,noise}=require('./model.cjs');
const {infer}=require('./infer.cjs');
const [src,input,output]=process.argv.slice(2);
const net=load(src);
fs.writeFileSync(output,Buffer.concat(JSON.parse(fs.readFileSync(input)).map(([y,seed])=>
  Buffer.from(infer(net,y,noise(net,BigInt(seed)))))));
