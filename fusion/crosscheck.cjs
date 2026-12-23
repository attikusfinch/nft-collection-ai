// Optional dual execution of the full edition. A sequential libemulator
// pass supplies candidate checkpoints only. Every single purchase is then
// executed by @ton/sandbox, with signatures enabled. Never stitch together
// blocks unless the complete shard hash, logical time and all transaction
// hashes match, beginning at the actual initial state of this collection.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {createHash}=require('node:crypto');
const {spawn}=require('node:child_process');
const {createInterface}=require('node:readline');
const {Worker,isMainThread,parentPort,workerData}=require('node:worker_threads');
const {once}=require('node:events');
const {beginCell,Cell,loadTransaction,loadShardAccount,storeMessage,storeShardAccount,toNano}=require('@ton/core');
const {createShardAccount}=require('@ton/sandbox');
const {payer,check}=require('../turbo/mint.cjs');
const {setup,mintBody}=require('./mint.cjs');
const {config}=require('../turbo/vm.cjs');
const {chunk,atomic,hex,request,purchase,refusal,summarize,commit}=require('./sellout.cjs');
const account=a=>beginCell().store(storeShardAccount(a)).endCell();
const message=m=>beginCell().store(storeMessage(m)).endCell();
const boc=c=>c.toBoc().toString('base64');
const read=file=>JSON.parse(fs.readFileSync(file,'utf8'));
const digest=v=>createHash('sha256').update(JSON.stringify(v)).digest('hex');
const names=(root,i)=>({
  state:path.join(root,i+'.boc'),job:path.join(root,i+'.json'),done:path.join(root,i+'.verified.json')
});
const nativeVersion='0488cdb7cd63d23a7b06df1d0ff009195c5f335d';

function saveState(root,i,c) {
  const file=names(root,i).state;
  fs.writeFileSync(file+'.new',c.toBoc());
  fs.renameSync(file+'.new',file);
}
function loadState(root,i,expected) {
  const [cell]=Cell.fromBoc(fs.readFileSync(names(root,i).state));
  assert.equal(hex(cell),expected);
  return cell;
}
function identity(ctx) {
  const {model}=ctx;
  return {tariffs:hex(config),code:hex(model.init.code),ready:hex(model.ready),model:model.model.meta.sha256};
}

async function engine(lib,bc,initial) {
  const helper=spawn(process.env.PYTHON||'python',['-u',path.join(__dirname,'native_replay.py'),lib],
    {windowsHide:true,stdio:['pipe','pipe','inherit']});
  const lines=createInterface({input:helper.stdout,crlfDelay:Infinity})[Symbol.asyncIterator]();
  const exit=once(helper,'exit');
  helper.stdin.on('error',()=>helper.kill());
  const ask=async args=>{
    helper.stdin.write(JSON.stringify(args)+'\n');
    const {value,done}=await lines.next();
    assert(!done,'native preflight closed unexpectedly');
    return value;
  };
  try {
    const {revision}=JSON.parse(await ask({config:bc.configBase64,random:bc.random.toString('hex'),
      now:bc.now,shard:boc(initial)}));
    assert.equal(revision,nativeVersion);
  } catch(e){helper.kill();throw e;}
  return {
    async receive(m) {
      const tx=await ask({message:boc(message(m)),lt:String(bc.lt)});
      return loadTransaction(Cell.fromBase64(tx).beginParse());
    },
    async state(){return Cell.fromBase64(await ask({state:true}));},
    async close() {
      helper.stdin.end();
      const [code]=await exit;
      assert.equal(code,0,'libemulator helper failed');
    }
  };
}

// Only the collection is large enough to benefit from a second emulator.
// W5 and the NFT are ordinary Sandbox accounts in both passes.
async function preflight(ctx,vm,signed) {
  const {bc,addr,budget}=ctx;
  const hashes=[];
  let m=signed;
  while(m) {
    assert(hashes.length<budget.steps+3&&m.info.type!=='external-out');
    const dest=m.info.dest;
    assert.equal(dest.workChain,0);
    bc.increaseLt();
    const tx=dest.equals(addr)?await vm.receive(m):await (await bc.getContract(dest)).receiveMessage(m);
    check([tx]);
    assert(tx.outMessages.size<=1);
    hashes.push(hex(tx.raw));
    m=tx.outMessages.get(0);
  }
  assert.equal(hashes.length,budget.steps+3);
  return hashes;
}
async function produce(ctx,root,vm,start,count,first) {
  const {bc,addr,price}=ctx;
  const sent=[],hashes=[];
  const user=await payer(bc);
  try {
    const wallet=boc(account((await bc.getContract(user.address)).account));
    for(let i=start;i<start+count;i++) {
      const body=mintBody(request(i,ctx.model.model).text);
      const signed=user.transfer([{to:addr,value:price,body}]);
      sent.push(boc(message(signed)));
      hashes.push(...await preflight(ctx,vm,signed));
    }
    const end=start+count;
    const after=await vm.state();
    const last={i:end,lt:String(bc.lt),hash:hex(after)};
    saveState(root,end,after);
    const job={id:identity(ctx),first,last,wallet,sent,transactions:digest(hashes)};
    atomic(names(root,start).job,job);
    return job;
  } finally {user.dispose();}
}

async function restoreWallet(bc,serialized) {
  const {walletFor}=await import('../web/w5-core.mjs');
  const cell=Cell.fromBase64(serialized);
  const initial=loadShardAccount(cell.beginParse());
  const data=initial.account.storage.state.state.data;
  const w=walletFor(data.beginParse().skip(65).loadBuffer(32),'-3');
  const expected=createShardAccount({address:w.address,...w.init,balance:toNano('100')});
  assert(account(expected).equals(cell),'unexpected W5 state');
  await bc.setShardAccount(w.address,expected);
  return w.address;
}

async function verifier(src,root) {
  const ctx=await setup(src);
  ctx.user.dispose();
  const {bc,addr,model}=ctx;
  const floor=(await bc.runGetMethod(addr,'get_cost_bound')).stackReader.readBigNumber();
  const base=bc.snapshot();
  const contract=base.contracts.find(c=>c.address.equals(addr));
  return async start=>{
    const files=names(root,start);
    const job=read(files.job);
    assert.deepEqual(job.id,identity(ctx));
    const {first,last,sent}=job;
    assert.equal(first.i,start);
    assert.equal(last.i,start+sent.length);
    const initial=loadState(root,start,first.hash);
    const prior=loadShardAccount(initial.beginParse());
    await bc.loadFrom({...base,lt:BigInt(first.lt),transactions:[],contracts:[{...contract,account:prior}]});
    assert(account((await bc.getContract(addr)).account).equals(initial));
    const address=await restoreWallet(bc,job.wallet);
    let next=0;
    const user={address,transfer:()=>Cell.fromBase64(sent[next++])};
    const rows=[],hashes=[];
    const capture=txs=>hashes.push(...txs.map(tx=>hex(tx.raw)));
    for(let j=0;j<sent.length;j++)
      rows.push(await purchase(ctx,user,start+j,floor,j+1===sent.length,capture));
    assert.equal(next,sent.length);
    assert.equal(digest(hashes),job.transactions,'transaction mismatch in block '+start);
    assert.equal(String(bc.lt),last.lt);
    const checkEnd=async()=>{
      const data=(await bc.runGetMethod(addr,'get_supply')).stackReader;
      assert.deepEqual([data.readNumber(),data.readNumber(),data.readNumber(),data.readBigNumber()],
        [last.i,last.i,3840,0n]);
      const final=(await bc.getContract(addr)).account;
      const state=final.account.storage.state.state;
      assert(state.code.equals(model.init.code)&&state.data.refs.length===2);
      assert(state.data.refs[0].equals(model.cfg)&&state.data.refs[1].equals(model.ready.refs[1]));
      assert(final.account.storageStats.used.cells<65536n);
      const kept=rows.reduce((a,r)=>a+BigInt(r.kept),0n);
      assert.equal(final.account.storage.balance.coins,prior.account.storage.balance.coins+kept);
      return final;
    };
    const final=await checkEnd();
    assert.equal(hex(account(final)),last.hash,'final shard mismatch at '+last.i);
    const refused=last.i===3840?await refusal(ctx,checkEnd):null;
    const result={job:digest(job),first,last,rows,transactions:digest(hashes),refused};
    atomic(files.done,result);
    return last.i;
  };
}

function pool(options,max) {
  const workers=new Set(),pending=new Map(),idle=[],queue=[];
  let failure=null,stopping=false;
  function create() {
    const w=new Worker(__filename,{workerData:options,
      resourceLimits:{maxOldGenerationSizeMb:1280,maxYoungGenerationSizeMb:32}});
    workers.add(w);
    const fail=e=>{
      if(stopping)return;
      failure??=e;
      pending.get(w)?.reject(e);
    };
    w.on('error',fail);
    w.on('exit',code=>fail(Error('Sandbox worker exited early with code '+code)));
    w.on('message',result=>{
      const job=pending.get(w);
      if(!job||job.start!==result.start)return fail(Error('Unexpected Sandbox block'));
      job.resolve(result.end);
    });
    return w;
  }
  const pump=()=>{
    while(pending.size<max&&queue.length&&!failure&&!stopping){
      const start=queue.shift(),w=idle.pop()||create();
      const {promise,resolve,reject}=Promise.withResolvers();
      const done=promise.then(end=>{
        console.log('Sandbox verified',start,'to',end-1);
        idle.push(w);
      }).catch(e=>{failure??=e;}).finally(()=>{
        pending.delete(w);
        pump();
      });
      pending.set(w,{start,resolve,reject,done});
      w.postMessage(start);
    }
  };
  return {
    queue(start){if(failure)throw failure;queue.push(start);pump();},
    async finish(){
      while(pending.size)await Promise.all([...pending.values()].map(job=>job.done));
      if(failure)throw failure;
      assert.equal(queue.length,0);
    },
    async stop(){
      stopping=true;
      queue.length=0;
      for(const job of pending.values())job.reject(Error('Sandbox replay stopped'));
      await Promise.all([...workers].map(w=>w.terminate()));
    }
  };
}

async function crosscheck({src,limit=3840,resume=false,lib,workers=4,size=chunk}) {
  assert(Number.isSafeInteger(limit)&&limit>0&&limit<=3840);
  assert(Number.isSafeInteger(size)&&size>0&&size<=64);
  assert(Number.isSafeInteger(workers)&&workers>0&&workers<=8);
  const dir=src?path.dirname(src):path.join(__dirname,'tmp');
  const root=path.join(dir,'cross-'+limit+'-'+size);
  fs.mkdirSync(root,{recursive:true});
  const ctx=await setup(src);
  const {bc,addr}=ctx;
  ctx.user.dispose();
  const id=identity(ctx);
  const collection=await bc.getContract(addr);
  const initial=account(collection.account),balance=collection.balance;
  const first={i:0,lt:String(bc.lt),hash:hex(initial)};
  const floor=(await bc.runGetMethod(addr,'get_cost_bound')).stackReader.readBigNumber();
  const base=bc.snapshot(),started=Date.now();
  const checks=pool({src,root},workers);
  let vm=null,point=first;
  try {
    saveState(root,0,initial);
    while(point.i<limit) {
      const start=point.i,count=Math.min(size,limit-start),files=names(root,start);
      let job;
      if(resume&&!vm&&fs.existsSync(files.job)){
        job=read(files.job);
        assert.deepEqual(job.id,id);
        assert.deepEqual(job.first,point);
        assert.equal(job.last.i,start+count);
      } else {
        await bc.loadFrom({...base,lt:BigInt(point.lt),transactions:[],contracts:[]});
        if(!vm) {
          assert(lib,'Pass --lib=<path> to the pinned v2026.12 library for new checkpoints');
          vm=await engine(lib,bc,loadState(root,start,point.hash));
        }
        job=await produce(ctx,root,vm,start,count,point);
      }
      point=job.last;
      if(!(resume&&fs.existsSync(files.done)&&read(files.done).job===digest(job)))checks.queue(start);
      console.log('Sequential preflight',point.i,'of',limit,Math.round((Date.now()-started)/1000),'seconds');
    }
    await checks.finish();
  } finally {
    await checks.stop();
    if(vm)await vm.close();
  }
  const rows=[],links=[];
  let refused=null;
  point=first;
  for(let start=0;start<limit;start+=size) {
    const files=names(root,start),job=read(files.job),q=read(files.done);
    assert.equal(q.job,digest(job));
    assert.deepEqual(job.id,id);
    assert.equal(q.transactions,job.transactions);
    assert.deepEqual(q.first,point);
    assert.deepEqual(q.first,job.first);
    assert.deepEqual(q.last,job.last);
    assert.equal(q.rows.length,Math.min(size,limit-start));
    assert.equal(q.last.i,start+q.rows.length);
    assert.equal(!!q.refused,q.last.i===3840);
    links.push([point,q.transactions,q.last]);
    point=q.last;
    rows.push(...q.rows);
    refused=q.refused;
  }
  assert.equal(rows.length,limit);
  const final=loadShardAccount(loadState(root,limit,point.hash).beginParse());
  const kept=rows.reduce((s,r)=>s+BigInt(r.kept),0n);
  assert.equal(final.account.storage.balance.coins,balance+kept);
  const result=summarize(ctx,rows,id,floor,final,refused);
  result.crosscheck={nativeVersion,batches:links.length,chunk:size,transactions:limit*(ctx.budget.steps+3),
    collectionTransactions:limit*(ctx.budget.steps+1),first,last:point,digest:digest(links)};
  commit(dir,result,rows);
  console.log('Verified',limit,'W5 purchases in both passes in',Math.round((Date.now()-started)/1000),'seconds');
  return result;
}
if(!isMainThread){
  const run=verifier(workerData.src,workerData.root);
  parentPort.on('message',async start=>{
    const end=await (await run)(start);
    parentPort.postMessage({start,end});
  });
} else if(require.main===module) {
  const args=process.argv.slice(2);
  const get=k=>args.find(v=>v.startsWith(k+'='))?.slice(k.length+1);
  crosscheck({src:args.find(s=>s.endsWith('.bin')),lib:get('--lib'),limit:Number(get('--limit')||3840),
    workers:Number(get('--workers')||4),size:Number(get('--chunk')||chunk),resume:args.includes('--resume')})
    .then(result=>console.log(result)).catch(e=>{console.error(e.stack.slice(0,2300));process.exitCode=1;});
}
module.exports={crosscheck,nativeVersion};
