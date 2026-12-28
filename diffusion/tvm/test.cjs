'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs');
const {pathFor,margin}=require('../../fusion/schedule.cjs');
const {readModel}=require('./infer.js');
const {small,large,generate}=require('./random.cjs');
const {plan}=require('./compiler.cjs');
const {runner,sizeOf}=require('./runner.cjs');
const cases=[
  [[3,11,7,4,7,1],0xffffffffffffffffn],
  [[0,0,0,0,0,0],0n],
  [[1,6,3,2,5,0,2],0x41fedc9876543210n]
];
const all=['L1','MID','L2','L3'];
const fixtures={small,smallAll:{...small,words:all},large,largeAll:{...large,words:all},
  hybrid:{...large,H1:96,H2:96,U:24,V:24,density:.30}};
const current={};
for(const density of [.30,.35])for(const place of [false,true]) {
  const name='c64d'+Math.round(100*density)+(place?'Place':'');
  current[name]={...fixtures.hybrid,C:64,density,place};
}
const presets={...fixtures,...current,hybrid35:{...fixtures.hybrid,density:.35},large3:{...large,T:3}};

// The grouped schedule is verified again after compilation. A repeated
// matrix in one segment can reuse already loaded continuation cells.
async function calibrate(model,p,limit=930000) {
  const raw=await (await runner(model,p,p.trace.map((_,i)=>i+1)))(...cases[0]);
  const barriers=new Set();
  const discount=raw.gas.map(()=>0);
  const stage=x=>x.name.split('+')[0];
  for(let i=1;i<p.trace.length;i++) {
    const prev=p.trace[i-1],next=p.trace[i];
    if(!p.merge&&next.name!==prev.name)barriers.add(i);
    // Both halves in one transaction keep the subtotal on the stack.
    // Discount only the omitted 3-lane stores. Recheck the grouped run.
    if(p.transient&&prev.part===0&&next.part===1)
      discount[i-1]=Math.floor(model.layers.find(l=>l.name===prev.name).rows/3)*500;
    if(p.merge&&stage(prev)===stage(next))
      discount[i-1]=70*(p.programs[stage(prev)]??[]).reduce((s,v)=>s+v.cells,0);
    // At UP1 completion the decoder releases the old D grid. Keep
    // that transition out of a D probe, even for very small fixtures.
    if(next.name==='UP1'&&!next.phase)barriers.add(i);
  }
  // Calibrate against the largest code cost in each bank. We still run
  // route coverage after grouping, since code costs are estimates.
  const cost=raw.gas.map((v,i)=>{
    const {name,t}=p.trace[i],bank=p.routes[name];
    if(!bank)return v;
    const start=t*bank.experts;
    const es=bank.matrices.slice(start,start+bank.experts).map(x=>(x.slices?.[p.trace[i].part]??x).estimate);
    return v+Math.max(...es)-es.at(-1)+1500;
  });
  const forbid=new Set();
  for(let pass=0;pass<8;pass++) {
    const path=pathFor(cost,discount,limit,forbid,barriers);
    assert(path,'phase too large for safe schedule');
    const {cuts}=path;
    const run=await runner(model,p,cuts);
    const first=await run(...cases[0]);
    assert.equal(first.hash,raw.hash);
    if(first.padded<=limit)return {cuts,run,first,raw};
    margin(first.gas).forEach((v,i)=>{if(v>limit)forbid.add((cuts[i-1]??0)+'-'+cuts[i]);});
  }
  throw Error('cannot find safe cuts');
}
async function test(model,{full=false,quick=false,...options}={}) {
  const p=plan(model,options),{cuts,run,first,raw}=await calibrate(model,p);
  const size=await sizeOf(p,cuts);
  if(full)assert.deepEqual(await (await runner(model,p,cuts,{full:true}))(...cases[0]),first);
  const runs=[first];
  if(!quick)for(const args of cases.slice(1))runs.push(await run(...args));
  const hashes=runs.map(x=>x.hash);
  const peak=Math.max(...runs.map(x=>x.peak)),padded=Math.max(...runs.map(x=>x.padded));
  const jobCells=Math.max(...runs.map(x=>x.peakCells));
  const cells8=size.fixedCells+8*jobCells;
  assert(padded<=930000,'gas reserve');
  assert(cells8+(model.magic==='SCD2'?4000:0)<65536,'state cell budget exceeded: '+cells8);
  const {parts,total}=first;
  return {parts,total,segments:cuts.length,peak,padded,...size,jobCells,cells8,
    cuts,hashes,totals:runs.map(x=>x.total),gas:first.gas,unmerged:raw.parts};
}
async function main(args) {
  const full=args.includes('--full'),quick=args.includes('--quick');
  const measure=args.includes('--report'),legacy=args.includes('--legacy');
  const targets=measure?Object.keys(legacy?fixtures:current):args.filter(s=>!s.startsWith('--'));
  if(!targets.length)targets.push('small');
  const path=require('node:path').join(__dirname,'report.json');
  const report=measure&&fs.existsSync(path)?JSON.parse(fs.readFileSync(path,'utf8')):{};
  for(const name of targets) {
    const bytes=Object.hasOwn(presets,name)?generate(presets[name]):fs.readFileSync(name);
    const model=readModel(bytes);
    const compare=measure&&!legacy||args.includes('--compare');
    const baseline=compare?await test(model,{quick:true,baseline:true}):null;
    const result=await test(model,{full,quick,baseline:legacy});
    if(baseline)assert.equal(result.hashes[0],baseline.hashes[0]);
    report[name]=compare?{...result,baseline}:result;
    const {gas,cuts,hashes,...summary}=result;
    console.log(name,summary,'before',baseline?.total);
  }
  if(measure&&!quick)fs.writeFileSync(path,JSON.stringify(report,null,2)+'\n');
}
if(require.main===module)main(process.argv.slice(2)).catch(e=>{console.error(e.stack.slice(0,2000));process.exitCode=1;});
module.exports={fixtures,current,calibrate,test};
