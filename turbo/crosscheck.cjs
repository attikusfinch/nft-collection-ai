// Batch verification of the real TVM kernels. The harness is a temporary get
// method with a higher limit so we can exercise one whole image per call.
// Gas and transaction counts for publication come only from mint.cjs.
const {options:parse,file,name}=require('./options.cjs');
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {createHash}=require('node:crypto');
const {isMainThread,Worker,parentPort,workerData}=require('node:worker_threads');
const {beginCell}=require('@ton/core');
const {build,dictionary}=require('./model.cjs');
const {probe,LOCAL_ADMIN}=require('./vm.cjs');
const {snake}=require('./test-lanes.cjs');
const {queue,select,themeId}=require('./weights.cjs');
const {light}=require('./edition.cjs');
const {imageId,expected}=require('./formats.cjs');
const harness=`import "shared"
import "strategy"
fun spent():int asm "GASCONSUMED"
get fun sample(data:cell,theme:int,seed:int):(cell,int,int,int) {
    val pages=createMapFromLowLevelDict<uint10,cell>(data.beginParse().loadDict());
    var s=beginCell().storeUint(theme,8).storeUint(seed,19).storeUint(0,64).endCell().beginParse();
    var j=start(mutate s,contract.getAddress(),pages);
    var steps=0;
    var peak=0;
    var done=false;
    val dynamic=j.dynamic;
    while(!done){
        val last=spent();
        done=advance(mutate j,pages);
        peak=max(peak,spent()-last);
        steps+=1;
        assert(steps<=40) throw 100;
    }
    val p=(seed^(seed>>7)^(seed>>14))&3;
    return (prefix(j.image,pages.mustGet(HEADERS+p),ordinal(theme)),steps,peak,dynamic ? 1 : 0);
}
fun onInternalMessage() {}
`;
// Materialize just the already-committed pages touched by this call.
function cellsFor(model,theme,seed) {
  const {o,g,k,mode}=select(theme,seed), group=8*k+4*mode+g;
  if(model.jpeg32){
    const {pages}=require('./getters.cjs').inputs(model,theme,seed,0);
    return beginCell().storeDict(dictionary(pages)).endCell();
  }
  if(model.jpeg){
    const pages=[];
    for(const n of [require('./jpeg/model.cjs').page(o,seed),120,121+light(seed)])pages[n]=model.pages[n];
    return beginCell().storeDict(dictionary(pages)).endCell();
  }
  const pos=model.delta?require('./delta/model.cjs').page(o,seed):2*o+mode;
  const ids=model.student?
    [pos,120+2*k+mode,124,125+light(seed)]:model.open?
    [o,60,...Array.from({length:9},(_,i)=>61+group*9+i),205+2*k,206+2*k,209+light(seed)]:
    [2*o+(seed>>>18),120+(group>>>1),128+(group>>>2),132,133+light(seed)];
  const pages=[];
  for(const n of ids)pages[n]=model.pages[n];
  return beginCell().storeDict(dictionary(pages)).endCell();
}
async function tester(model){
  const {run}=await probe(harness,model.files);
  const reference=expected(model);
  return async function test(theme,seed) {
    const bytes=reference(theme,seed);
    const {reader,gas}=await run('sample',[cellsFor(model,theme,seed),theme,seed],30000000);
    const png=snake(reader.readCell());
    assert.equal(png.compare(bytes),0,'TVM mismatch for '+theme+'/'+seed);
    return {png,gas,steps:reader.readNumber(),peak:reader.readNumber(),dynamic:reader.readNumber()};
  };
}
// An interrupted verification can resume on a theme boundary. Bind the
// cache to compiled code and state, method, configuration and harness. Keep
// the actual output bytes, so the final digest always spans the whole run.
function checkpoints(options,model){
  if(!options.checkpoint||Number.isFinite(options.limit))return null;
  const token=createHash('sha256');
  for(const c of [model.init.code,model.ready,require('./vm.cjs').config])token.update(c.hash());
  for(const script of ['crosscheck.cjs','getters.cjs','mint.cjs','formats.cjs'])
    token.update(fs.readFileSync(path.join(__dirname,script)));
  const id=name(options)+(options.extra?'-extra':'');
  const dir=path.join(__dirname,'tmp','checkpoints',id+'-'+token.digest('hex').slice(0,20));
  fs.mkdirSync(dir,{recursive:true});
  const file=t=>path.join(dir,t+'.bin');
  const digest=b=>createHash('sha256').update(b).digest();
  return {
    load(theme,seeds){
      const dest=file(theme);
      if(!fs.existsSync(dest))return;
      try{
        const data=fs.readFileSync(dest),r=data.subarray(32);
        assert(data.subarray(0,32).equals(digest(r)));
        const n=r.readUInt32BE();
        const saved=JSON.parse(r.subarray(4,n+4).toString());
        const bytes=r.subarray(n+4);
        assert.deepEqual(saved.timings.map(row=>row.slice(0,2)),seeds.map(s=>[theme,s]));
        assert.equal(saved.length,bytes.length);
        assert(saved.timings.every(row=>row[3]>0&&row[3]<950000));
        return {...saved,bytes};
      }catch(e){console.warn('Rechecking incomplete theme',theme,e.message.slice(0,120));}
    },
    save(theme,timings,dynamic,chunks){
      const bytes=Buffer.concat(chunks);
      const h=Buffer.from(JSON.stringify({timings,dynamic,length:bytes.length}));
      const l=Buffer.alloc(4);l.writeUInt32BE(h.length);
      const r=Buffer.concat([l,h,bytes]),dest=file(theme),pending=dest+'.new';
      fs.writeFileSync(pending,Buffer.concat([digest(r),r]));
      fs.renameSync(pending,dest);
    }
  };
}
async function segment(options) {
  const model=await build(LOCAL_ADMIN,options);
  const fn=model.portable||model.onRead?await require('./getters.cjs').getterTester(model):await tester(model);
  const data=[],timings=[],cache=checkpoints(options,model);
  const start=Date.now();
  let peak=0,dynamic=0;
  for(let o=options.first;o<options.end;o++){
    const theme=themeId(o);
    const seeds=options.extra?[...new Set([0,1,32767,32768,65535,262144,524287,...queue[o].slice(0,2)])]:queue[o];
    const saved=cache?.load(theme,seeds);
    if(saved){
      timings.push(...saved.timings);data.push(saved.bytes);
      peak=Math.max(peak,...saved.timings.map(row=>row[3]));
      dynamic+=saved.dynamic;
      continue;
    }
    const first=data.length,begin=timings.length,prior=dynamic;
    for(const seed of seeds){
      const r=await fn(theme,seed);
      assert(r.peak<950000,'A single kernel uses '+r.peak+' gas at '+theme+'/'+seed);
      data.push(r.png);
      peak=Math.max(peak,r.peak);
      dynamic+=r.dynamic;
      timings.push([theme,seed,r.steps,r.peak,r.gas]);
      if(timings.length>=options.limit)break;
    }
    if(timings.length>=options.limit)break;
    cache?.save(theme,timings.slice(begin),dynamic-prior,data.slice(first));
    if((o-options.first)%4===3||o===options.end-1)
      console.log('themes',options.first+'..'+o,'outputs',timings.length,'peak kernel',peak,'seconds',Math.round((Date.now()-start)/100)/10);
  }
  return {code:model.init.code.hash().toString('hex'),state:model.ready.hash().toString('hex'),
    bytes:Buffer.concat(data),timings,peak,dynamic};
}
function worker(opts) {
  return new Promise((resolve,reject)=>{
    const w=new Worker(__filename,{workerData:opts});
    let chunk;
    w.on('message',v=>{chunk=v;});
    w.on('error',reject);
    w.on('exit',status=>status||!chunk?reject(Error('Crosscheck worker exited '+status)):resolve(chunk));
  });
}
async function verify(options) {
  const first=options.first??0,end=options.end??60,out=options.output;
  const workers=options.workers||1;
  assert(Number.isInteger(first)&&Number.isInteger(end)&&first>=0&&first<end&&end<=60);
  assert(Number.isInteger(workers)&&workers>=1&&workers<=Math.min(end-first,16));
  assert((options.limit??Infinity)>0&&(!Number.isFinite(options.limit)||workers===1));
  assert(!options.extra||((options.open||options.student)&&(!options.studio||!options.checksums)),'Use --dynamic for seeds outside the queue');
  assert(!options.subset);
  if(workers>1&&!options.student&&options.checksums){
    require('./edition.cjs').grids(options.cache);
    options={...options,cache:true};
  }
  const bound=i=>first+Math.floor(i*(end-first)/workers);
  const chunks=workers===1?[await segment({...options,first,end})]:await Promise.all(
    Array.from({length:workers},(_,i)=>worker({...options,verification:true,first:bound(i),end:bound(i+1)})));
  const timings=[],hash=createHash('sha256');
  const {code,state}=chunks[0];
  let peak=0,dynamic=0;
  for(const chunk of chunks){
    assert.equal(chunk.code,code);
    assert.equal(chunk.state,state);
    hash.update(chunk.bytes);
    peak=Math.max(peak,chunk.peak);
    dynamic+=chunk.dynamic;
    timings.push(...chunk.timings);
  }
  const count=timings.length;
  const method=options.portable?'get_nft_data':options.onRead?'get_nft_content':'sample';
  const result={count,first,end,peak,dynamic,method,steps:[Math.min(...timings.map(t=>t[2])),Math.max(...timings.map(t=>t[2]))],sha256:hash.digest('hex'),code,state};
  if(!options.extra && count===3840){
    const fixtures=require('./fixtures.json');
    assert.equal(result.sha256,fixtures[imageId(options)]);
    assert.equal(dynamic,options.checksums||options.gif||options.webp||options.jpeg?0:3840);
  }
  if(out)fs.writeFileSync(out,JSON.stringify({result,timings})+'\n');
  return result;
}
if(!isMainThread&&workerData?.verification){
  segment(workerData).then(r=>parentPort.postMessage(r,[r.bytes.buffer]));
} else if(require.main===module) {
  const arg=key=>process.argv.find(v=>v.startsWith('--'+key+'='))?.split('=')[1];
  const flag=key=>process.argv.includes('--'+key);
  const opts={...parse(),checkpoint:flag('resume')||flag('checkpoint'),extra:flag('extra'),
    workers:Number(arg('workers')||1),limit:Number(arg('limit')||Infinity),first:Number(arg('first')||0),end:Number(arg('end')||60),
    output:arg('out')};
  if(!opts.output)opts.output=file(opts,opts.extra?'extra':opts.limit<Infinity||opts.first||opts.end!==60?'sample':'crosscheck');
  verify(opts).then(console.log).catch(e=>{console.error(e.stack.slice(0,1300));process.exitCode=1;});
}
module.exports={tester,verify,cellsFor};
