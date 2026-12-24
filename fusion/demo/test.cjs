// Run the embedded browser implementation under Node with Web APIs only.
// Check exported bytes, word choices, both endpoints of the seed space,
// integrity failures and reproducibility of the saved Sandbox mint.
const {buildSync}=require('esbuild');
const assert=require('node:assert/strict'),vm=require('node:vm'),path=require('node:path');
const fs=require('node:fs');
const {load,render,hash}=require('../model.cjs');
const {output,page}=require('../demo.cjs');
const {webcrypto}=require('node:crypto');
const globals={crypto:webcrypto,TextEncoder,TextDecoder,atob,DecompressionStream,Blob,Response,
  Uint8Array,Int8Array,Uint16Array,DataView};
function browser(entry,context) {
  const js=buildSync({entryPoints:[path.join(__dirname,entry)],bundle:true,platform:'browser',
    target:'es2021',write:false,format:'iife',globalName:'Fusion'}).outputFiles[0].text;
  return vm.runInNewContext(js+';Fusion',context);
}
async function check(src,full=false) {
  const m=load(src||path.join(__dirname,'../wardrobe/model.bin'));
  const standalone=page(src);
  if(!src) assert.equal(standalone,fs.readFileSync(output,'utf8'),'rebuild using npm run demo:fusion');
  assert(!standalone.includes('/*SCRIPT*/')&&!standalone.includes('/*WEIGHTS*/'));
  assert(!/(?:src|href)\s*=\s*["'](?:https?:)?\/\//i.test(standalone));
  const packed=JSON.parse(standalone.split('id="data">')[1].split('</script>')[0]);
  const core=browser('core.cjs',globals);
  const {seedNumber,held}=core;
  const app=await core.open(packed);
  const factors=app.factors.slice(0,app.n);
  const any=factors.map(()=>-1);
  const last=factors.map(group=>group.length-1);
  let calls=0;
  const rng={getRandomValues(a){
    if(a.length===2)return a.fill(0xffffffff);
    a[0]=last[calls++];
    return a;
  }};
  assert.deepEqual(core.draw(factors,any,rng).y,last);
  assert.equal(calls,app.n);
  assert.equal(core.draw(factors,last,rng).seed,core.MAX);
  assert.equal(calls,app.n);
  for(let i=0;i<app.n;i++){
    const choice=any.slice();
    choice[i]=last[i];
    const result=core.draw(factors,choice,{getRandomValues:a=>a.fill(0)});
    assert.equal(result.seed,0n);
    assert.deepEqual(result.y,choice.map(v=>Math.max(0,v)));
  }
  assert.throws(()=>core.draw(factors,[]));
  assert.throws(()=>core.draw(factors,last.map(v=>v+1)));
  assert(!standalone.includes('id="request"')&&!standalone.includes('id="seed"'));
  assert(standalone.includes('id="settings" hidden')&&standalone.includes('id="picture" alt="" hidden'));
  const {parse,describe,options}=app;
  await assert.rejects(core.open({...packed,sha256:'0'.repeat(64)}),/model checksum/);
  await assert.rejects(core.open({...packed,receipt:{...packed.receipt,sha256:'not-matching'}}),/receipt/);
  for(const input of ['-1','+1','00','1.2','1e3',' 2','９','18446744073709551616',''])assert.throws(()=>seedNumber(input));
  for(const n of [0n,1n,512n,(1n<<64n)-1n]){
    const base={y:packed.receipt.labels,seed:n};
    const out=await app.run(base.y,n);
    const exact=render(m,base.y,n);
    assert(exact.equals(out.file));
    assert.equal(hash(exact).toString('hex'),out.sha256);
    const sweep=options(-1,base);
    assert.equal(sweep.length,6);
    assert.equal(new Set(sweep.map(s=>s.seed)).size,6);
    for(const {seed,y} of sweep){assert(seed>=0n && seed<=core.MAX);assert.deepEqual(y,base.y);}
    for(let j=0;j<app.n;j++)for(const {y,seed} of options(j,base)) {
      assert.equal(seed,n);
      assert(y.every((v,i)=>i===j||v===base.y[i]));
    }
  }
  let count=0,test=0,renders=0;
  async function visit(ids) {
    if(ids.length===app.n) {
      for(const lang of ['ru','en']) {
        const t=describe(ids,lang);
        assert(Buffer.byteLength(t)<=112);
        assert.deepEqual(Array.from(parse(t,m.extra)),ids);
      }
      test+=Number(held(ids));
      if(full || (count%131===0 && !held(ids))) {
        const n=8000000n+BigInt(count);
        const img=await app.run(ids,n);
        assert(render(m,ids,n).equals(img.file));
        renders++;
      }
      count++;
      return;
    }
    for(let i=0;i<app.factors[ids.length].length;i++)await visit(ids.concat(i));
  }
  await visit([]);
  assert.equal(count,m.wardrobe?30720:m.extra?15360:1280);
  assert.equal(test*8,count);
  console.log('offline',packed.receipt.format,'combinations',count,'languages',2,'held',test,
    'byte comparisons',renders+4,'receipt',packed.receipt.sha256);
}
if(require.main===module)check(process.argv.find(s=>s.endsWith('.bin')),process.argv.includes('--full')).catch(e=>{
  console.error(e.stack.slice(0,1900));process.exitCode=1;
});
module.exports={check};
