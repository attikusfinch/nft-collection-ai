// Check the new embedding layout independently of TVM and the prompt UI.
const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path');
const {createHash}=require('node:crypto');
const {load,hash,render}=require('./model.cjs');
const {requests}=require('./check-images.cjs');
const {catalog}=require('./words.cjs');
const {certify}=require('./kernel.cjs');
const {reference}=require('./receipts.cjs');
const src=path.join(__dirname,'wardrobe','model.bin');
const result=path.join(__dirname,'wardrobe','census.json');
const old=load(),m=load(src);
const {parse,describe,factors}=catalog(true);
assert(m.wardrobe && old.meta.sha256===m.meta.source);
assert.deepEqual(m.lut,old.lut);
assert.deepEqual(factors.map(a=>a.length),[4,12,8,5,8,2]);
for(const [i,l] of m.layers.entries()) {
  const base=old.layers[i];
  assert.deepEqual(l.w,base.w);
  assert.deepEqual(l.k,base.k);
  assert.deepEqual(certify(l),m.meta.certificate[i]);
  if(!l.words) {assert.deepEqual(l.b,base.b);continue;}
  const n=l.rows*l.side*l.side;
  const row=(layer,j)=>layer.b.subarray(j*n,(j+1)*n);
  // Every original photo uses exactly the previous columns and arithmetic.
  for(let j=0;j<44;j++)assert.deepEqual(row(l,j<12?j:j+4),row(base,j));
  assert.deepEqual(row(l,53),row(base,46));
  const illustration=row(l,52);
  for(let j=0;j<n;j++) {
    const u=base.narrow.anchor===5?1:base.narrow.units[Math.floor(j/(l.side*l.side))];
    const mean=(row(base,44)[j]+row(base,45)[j])/2;
    assert(illustration[j]%u===0 && Math.abs(illustration[j]-mean)<=u/2);
  }
}
assert.deepEqual(parse('кот в венке рисунок',true),parse('мультфильм кот в венке',true));
assert.deepEqual(parse('cartoon cat with pearls',true),parse('kitten pearls illustration',true));
for(let j=0;j<80;j++){
  const a=[j%4,j%8,(j*3)%8,j%5,(j>>2)%4,2];
  assert(render(old,a,j).equals(render(m,[...a.slice(0,5),1],j)));
}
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
  console.log('Wardrobe verified, original photo columns and decoder preserved');
}
main().catch(e=>{console.error(e.stack.slice(0,1200));process.exitCode=1;});
