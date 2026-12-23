// Signed W5 purchases. Preserve the bytes from the getter independently
// of the scalar renderer and the float checkpoint. No ranking or retries.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {setup,mint}=require('./mint.cjs');
const {describe,parse}=require('./words.cjs');
const {hash,render}=require('./model.cjs');

function cases(){
  return Array.from({length:16},(_,i)=>{
    const gear=i%8, world=(gear*3+(i<8?1:5))%8;
    const labels=[(i+Math.floor(i/8))%4,gear,world,i%5,(3*i+Math.floor(i/8))%4,i%3];
    assert.notEqual(world,(3*gear+2)%8);
    const text=describe(labels);
    assert.deepEqual(parse(text,true),labels);
    return text;
  });
}
async function parity(src){
  const ctx=await setup(src);
  try{
    const model=ctx.model.model;
    const folder=path.join(__dirname,'tmp','parity',model.meta.sha256);
    fs.mkdirSync(folder,{recursive:true});
    const rows=[];
    for(const [i,text] of cases().entries()){
      const {result,nft}=await mint(ctx,text,i);
      const bytes=nft.file;
      const local=render(model,result.labels,result.seed);
      assert(bytes.equals(local));
      const name=i+(model.spectrum?'.jpg':'.webp');
      fs.writeFileSync(path.join(folder,name),bytes);
      const row={text,labels:result.labels,seed:result.seed,file:name,
        expected:hash(local).toString('hex'),actual:result.sha256,spent:result.spent};
      console.log(i,text,row.seed,row.actual);
      rows.push(row);
    }
    const out={model:model.meta.sha256,source:model.meta.sourceSHA256,rows};
    fs.writeFileSync(path.join(folder,'orders.json'),JSON.stringify(out,null,2)+'\n');
    console.log(rows.length,'consecutive W5 NFT files matched scalar integer inference',folder);
  } finally {ctx.user.dispose();}
}
if(require.main===module)parity(process.argv[2]).catch(e=>{console.error(e.stack.slice(0,1500));process.exitCode=1;});
module.exports={cases,parity};
