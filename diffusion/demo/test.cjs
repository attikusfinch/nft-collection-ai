'use strict';
// Exercise the hosted worker and file-picker bootstrap in separate JS
// contexts. Both use the local snapshot only, with no network or signer.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const assert=require('node:assert/strict');
const {webcrypto}=require('node:crypto');
const {Worker,isMainThread,parentPort,workerData}=require('node:worker_threads');
const {readModel,infer,decode}=require('../tvm/infer.js');
const read=name=>fs.readFileSync(path.resolve(__dirname,name),'utf8');
const lang=require('../../fusion/demo/lang.cjs');
function workerTest(){
  const {bytes,local}=workerData;
  const source=read('worker.js'),oracle=read('../tvm/infer.js');
  const scope=vm.createContext({crypto:webcrypto,TextDecoder,Uint8Array,Int8Array,DataView,ArrayBuffer,
    postMessage:(msg,transfer)=>parentPort.postMessage(msg,transfer),
    fetch:async url=>{
      assert(!local);
      assert.equal(url,'../model/scd3.bin');
      return {ok:true,arrayBuffer:async()=>bytes.buffer};
    }});
  scope.self=scope;
  if(local){
    const outer=vm.createContext({TextDecoder});
    vm.runInContext(oracle+'\n'+source,outer);
    vm.runInContext(outer.SCD3.workerSource()+'\n('+outer.startStudio.toString()+')();',scope);
  }else{
    scope.importScripts=url=>{
      assert.equal(url,'../tvm/infer.js');
      vm.runInContext(oracle,scope);
    };
    vm.runInContext(source,scope);
  }
  parentPort.on('message',data=>scope.onmessage({data}));
  scope.onmessage({data:{type:'load',bytes:local?bytes.buffer:undefined}});
}
async function frames(bytes,local,traits,seed) {
  const w=new Worker(__filename,{workerData:{bytes,local}});
  const frames=[];
  try {
    await new Promise((resolve,reject)=>{
      w.on('error',reject);
      w.on('message',msg=>{
        if(msg.type==='error')return reject(Error(msg.message));
        if(msg.type==='ready')return w.postMessage({type:'draw',traits,seed:String(seed)});
        frames.push(msg);
        if(msg.index===4)resolve();
      });
    });
  }finally{await w.terminate();}
  const m=readModel(bytes);
  const expected=[];
  const rgb=await infer(m,traits,seed,(name,x,t)=>{
    if(name==='noise')expected[0]=x;
    if(name==='L3')expected[t+1]=decode(m.layers.slice(4),x);
  });
  assert.equal(frames.length,5);
  assert.deepEqual(rgb,expected[4]);
  for(const [i,{pixels,size,index}] of frames.entries()) {
    assert.equal(i,index);assert.equal(pixels.length,size*size*4);
    if(i===0&&m.magic==='SCD3'){
      const {noise,planes}=frames[i];
      assert.equal(planes,m.C/4);
      assert.equal(size,16);
      assert.equal(noise.length,256*planes);
      for(let p=0;p<256;p++){
        const row=p>>4,col=p%16;
        const base=((row>>1)*8+(col>>1))*m.C+2*(row&1)+(col&1);
        for(let c=0;c<planes;c++)assert.equal(noise[p*planes+c],expected[0][base+4*c]);
        const v=Math.round(expected[0][base]*255/63);
        assert.deepEqual([...pixels.subarray(4*p,4*p+4)],[v,v,v,255]);
      }
    }else if(i===0){
      assert.equal(size,64);
      for(const [j,v] of expected[0].entries()){
        const p=j>>6,c=j%64,off=((8*(c>>3)+(p>>3))*size+8*(c%8)+p%8)*4;
        assert.equal(pixels[off],Math.round(v*255/63));
      }
    }else{
      assert.equal(size,128);
      for(let j=0;j<expected[i].length;j++)assert.equal(pixels[j+Math.floor(j/3)],expected[i][j]);
    }
  }
  return frames;
}
async function test(src=path.join(__dirname,'../model/scd3.bin')){
  const bytes=Uint8Array.from(fs.readFileSync(src));
  const names=JSON.parse(read('traits.js').split('const vocab=')[1].split(';')[0]);
  for(const l of ['ru','en']){
    assert.deepEqual(names[l].labels,lang[l].labels);
    assert.deepEqual(names[l].names,lang[l].names);
  }
  const example=await frames(bytes,false,[2,1,0,0,2,0],512n);
  await frames(bytes,true,[3,11,7,4,7,1],(1n<<64n)-1n);
  if(readModel(bytes).magic==='SCD3')
    await frames(Uint8Array.from(fs.readFileSync(path.join(__dirname,'../model/scd2.bin'))),true,[1,5,7,4,1,1],0n);
  console.log('Both worker bootstraps match, noise and all 4 decoded frames, both vocabularies');
  return example;
}
if(!isMainThread&&workerData?.bytes&&'local' in workerData)workerTest();
else if(require.main===module)test(process.argv[2]).catch(e=>{console.error(e.stack.slice(0,1200));process.exitCode=1;});
module.exports={frames,test};
