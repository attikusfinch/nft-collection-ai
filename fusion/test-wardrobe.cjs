// Check the released SCF7 model independently of TVM and the prompt UI.
const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path');
const {createHash}=require('node:crypto');
const {load,hash,render,noise}=require('./model.cjs');
const {requests}=require('./check-images.cjs');
const {catalog}=require('./words.cjs');
const {coatCode,worldCode}=require('./infer.cjs');
const {certify}=require('./kernel.cjs');
const {reference}=require('./receipts.cjs');
const src=path.join(__dirname,'wardrobe','model.bin');
const result=path.join(__dirname,'wardrobe','census.json');
const m=load(src);
const {parse,describe,factors}=catalog(true);
assert(m.wardrobe && m.coatCodes===4 && m.worldCodes===4 && m.viewCodes===4);
assert.deepEqual(factors.map(a=>a.length),[4,12,8,5,8,2]);
m.layers.forEach((l,i)=>assert.deepEqual(certify(l),m.meta.certificate[i]));
assert.deepEqual(parse('кот в венке рисунок',true),parse('мультфильм кот в венке',true));
assert.deepEqual(parse('cartoon cat with pearls',true),parse('kitten pearls illustration',true));
// The seed picks breeds and scenes evenly, so no hidden variant is rare.
const breeds=[0,0,0,0],scenes=[0,0,0,0];
for(let i=0;i<4096;i++){
  const z=noise(m,i);
  breeds[coatCode(m,z)]++;
  scenes[worldCode(m,z)]++;
}
assert([...breeds,...scenes].every(n=>n>850&&n<1200),breeds.join()+' '+scenes.join());
function census(){
  const seen=new Set(),digest=createHash('sha256');
  let pairs=0,count=0,longest=0;
  const seed=512n;
  for(const held of [false,true])for(const y of requests(held,true,true)){
    for(const lang of ['ru','en']){
      const text=describe(y,lang);
      longest=Math.max(longest,Buffer.byteLength(text));
      assert.deepEqual(parse(text,true),y);
    }
    const fingerprint=hash(render(m,y,seed));
    digest.update(fingerprint);
    seen.add(fingerprint.toString('hex'));
    count++;
    if(y[1]>=8&&y[4]>=4)pairs++;
  }
  assert.equal(count,30720);
  assert.equal(seen.size,count);
  assert.equal(pairs,5120);
  return {model:m.meta.sha256,seed:String(seed),count,distinctFiles:seen.size,newPairs:pairs,longest,
    digest:digest.digest('hex')};
}
async function main(){
  if(process.argv.includes('--write')||process.argv.includes('--full')){
    const summary=census();
    if(process.argv.includes('--write'))fs.writeFileSync(result,JSON.stringify(summary,null,2)+'\n');
    else assert.deepEqual(JSON.parse(fs.readFileSync(result)),summary);
    console.log(summary);
  }
  const {identity}=await reference(src);
  for(const name of ['upload','burst','permissions','long']){
    const r=require('./wardrobe/'+name+'.json');
    assert.equal(r.model,identity.model);
    assert.equal(r.code,identity.code);
    if(name==='upload'){
      for(const [key,value] of Object.entries(identity))assert.equal(r[key],value);
      const t=r.mint;
      const file=render(m,t.labels,t.seed);
      assert(file.equals(fs.readFileSync(path.join(__dirname,'wardrobe','mint.webp'))));
      assert.equal(hash(file).toString('hex'),t.sha256);
      assert.equal(t.price,m.meta.policy.price);
      assert.equal(t.bound,m.meta.policy.bound);
      assert(Number(t.spent)<1 && t.peak<1000000);
    }
  }
  console.log('Wardrobe verified, breeds per 4096 seeds '+breeds.join(' '));
}
main().catch(e=>{console.error(e.stack.slice(0,1200));process.exitCode=1;});
