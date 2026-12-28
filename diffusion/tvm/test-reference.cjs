'use strict';
const fs=require('node:fs'),path=require('node:path');
const assert=require('node:assert/strict');
const vm=require('node:vm');
const {createHash}=require('node:crypto');
const {generate}=require('./random.cjs');
const {infer,noise,readModel,tags,certify,shapes,runLayer}=require('./infer.js');

async function main() {
  const seed=0x0123456789abcdefn,y=[0,5,4,0,2,1];
  const bytes=generate({T:3,a:[1,63]});
  const m=readModel(bytes);
  const x=await noise(m.C,seed,2);
  const digest=createHash('sha256').update(Buffer.from('0123456789abcdef020307','hex')).digest('hex');
  for(let i=0;i<16;i++) {
    const n=[...digest.slice(i*4,i*4+4)].reduce((a,c)=>a+parseInt(c,16),2);
    assert.equal(x[(63-16*(i>>2)-2*(i%4))*m.C+7],n);
  }
  assert.throws(()=>readModel(bytes.subarray(0,-1)),/short/);
  assert.throws(()=>readModel(Buffer.concat([bytes,Buffer.from([0])])),/trailing/);
  assert.throws(()=>tags(y,1n<<64n),/seed/);
  assert.throws(()=>tags([...y,4],seed),/request/);
  const layer=m.layers[0],word=layer.word.slice();
  word[0]=32767;
  word[layer.rows*layer.sites]=-32768;
  assert.throws(()=>certify({...layer,word},m.T),/lane bound/);
  const context={TextDecoder,crypto};
  vm.runInNewContext(fs.readFileSync(path.join(__dirname,'infer.js'),'utf8'),context);
  const ref=await infer(m,y,seed),api=context.SCD1;
  const local=await api.infer(api.readModel(bytes),y,seed);
  assert.deepEqual(Uint8Array.from(local),ref);
  assert.deepEqual(await infer(m,[...y,0],seed),ref);
  assert.notDeepEqual(await infer(m,[...y,1],seed),ref);
  assert.notDeepEqual(await infer(m,y,seed+1n),ref);
  for(const [i,name] of [[4,'UP1'],[5,'UP2']]) {
    const data=generate({place:[name]});
    const model=readModel(data),l=model.layers[i];
    assert.equal(l.sites,i===4?64:256);
    assert.equal(model.layers[9-i].sites,1);
    assert.equal(model.layers[6].sites,1);
    const b=l.b.slice(),w=new Int8Array(l.w.length);
    b.fill(0); b[b.length-1]=31<<l.k.at(-1);
    const output=runLayer({...l,w,b},new Uint8Array(l.input*l.sites));
    assert.equal(output.at(-1),31);
    assert.equal(output.filter(Boolean).length,1);
    w[w.length-1]=1; b[b.length-1]=32767;
    assert.throws(()=>certify({...l,b,w},model.T),/lane bound/);
    assert.deepEqual(Uint8Array.from(await api.infer(api.readModel(data),y,seed)),await infer(model,y,seed));
  }
  for(const [i,place] of [[6,true],[3,true],[4,1],[5,null]]) {
    const layers=m.layers.map((l,j)=>j===i?{...l,place}:l);
    assert.throws(()=>shapes({...m,layers}),/place/);
  }
  console.log('SCD1 reference, classic script, noise order, breed, seed and rejection checks passed');
}
main().catch(e=>{console.error(e.stack.slice(0,1200));process.exitCode=1;});
