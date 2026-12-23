// Independent replay of Python's integer-image census. No training data,
// Python runtime or Sandbox account is needed to verify a released score.
const assert=require('node:assert/strict');
const {createHash}=require('node:crypto');
const fs=require('node:fs'),path=require('node:path');
const {load,hash,noise}=require('./model.cjs');
const {infer}=require('./infer.cjs');
const {catalog}=require('./words.cjs');
function* requests(held,extra,wardrobe=false) {
  const {factors}=catalog(wardrobe);
  function* visit(y) {
    if(y.length===3 && (y[2]===(3*y[1]+2)%8)!==held)return;
    if(y.length===(extra?6:4)){yield y;return;}
    for(let j=0;j<factors[y.length].length;j++)yield* visit(y.concat(j));
  }
  yield* visit([]);
}
function replay(net,score,{quiet=false}={}) {
  assert.equal(score.model,net.meta.sha256);
  assert.equal(score.side,net.size);
  assert.equal(score.extra,net.extra);
  assert(net.views);
  const all=new Set(),out={};
  for(const name of ['seen','held']) {
    const held=name==='held',src=score[name];
    assert(src&&src.rawDigest);
    const digest=createHash('sha256');
    const first=held?428000000:427000000;
    let n=0;
    for(const y of requests(held,net.extra,net.wardrobe)) {
      for(let j=0;j<score.repeats;j++) {
        const raw=infer(net,y,noise(net,first+n));
        all.add(hash(raw).toString('hex'));
        digest.update(raw);
        n++;
        if(!quiet&&n%4096===0)console.log('checked',name,n);
      }
    }
    const root=digest.digest('hex');
    assert.equal(n,src.samples);
    assert.equal(n,src.uniqueRGB);
    assert.equal(root,src.rawDigest);
    if(!net.spectrum)assert.equal(root,src.digest);
    out[name]={samples:n,firstSeed:first,rawDigest:root};
    if(!quiet)console.log(name,n,root);
  }
  assert.equal(all.size,score.seen.samples+score.held.samples);
  return {...out,model:net.meta.sha256,unique:all.size};
}
if(require.main===module) {
  const report=process.argv.includes('--local');
  const net=load();
  const folder=path.join(__dirname,'tmp','eval','fusion-model');
  const score=report?JSON.parse(fs.readFileSync(path.join(folder,'score.json'))):require('./benchmarks/base.json').score;
  const result=replay(net,score);
  if(report)fs.writeFileSync(path.join(folder,'replay.json'),JSON.stringify(result,null,2)+'\n');
  else assert.deepEqual(result,require('./benchmarks/base.json').replay);
  console.log(result.unique,'distinct images, all raw hashes reproduced');
}
module.exports={requests,replay};
