'use strict';
const fs=require('node:fs'),path=require('node:path');
const assert=require('node:assert/strict');
const {stats}=require('../../turbo/model.cjs');
const {readModel}=require('./infer.js');
const {generate}=require('./flow-random.cjs');
const {plan}=require('./compiler.cjs');
const {calibrate}=require('./test.cjs');
const {sizeOf,runner}=require('./runner.cjs');
const presets={d20:{density:.20},d25:{density:.25},d30:{density:.30},d35:{density:.35},
  h128:{density:.30,H1:128,H2:128,U:32,V:32}};
const sum=xs=>xs.reduce((a,b)=>a+b,0);
function coverage(model) {
  const count=Math.max(3,...model.layers.map(l=>l.experts||1));
  return Array.from({length:count},(_,i)=>{
    const y=[4,12,8,5,8,2].map(n=>i%n);
    y[0]=(i>>2)%4;
    const seed=i===0?0n:(BigInt(i%4)<<62n)+BigInt(i)*0x123456789abn;
    return {y,seed};
  });
}
async function measure(model,{quick=false,full=false,compact=true,shareRGB=true,options={}}={}) {
  const p=plan(model,{compact,shareRGB,...options});
  const {cuts,run,first}=await calibrate(model,p);
  const size=await sizeOf(p,cuts);
  if(full)assert.deepEqual(await (await runner(model,p,cuts,{full:true}))([3,11,7,4,7,1],(1n<<64n)-1n),first);
  const banks={};
  for(const [name,bank] of Object.entries(p.routes)) {
    const cells=ids=>stats(...Array.from(ids,id=>p.pages[id])).cells;
    banks[name]={matrices:bank.matrices.length,matrixCells:cells(bank.matrices.flatMap(x=>(x.slices??[x]).map(v=>v.id))),
      commonCells:cells(bank.common),tableCells:cells(bank.phases.flatMap(set=>[...set]))};
  }
  const tests=[{y:[3,11,7,4,7,1],seed:(1n<<64n)-1n},...coverage(model)];
  const profiles=[];
  const maxima=[...first.gas];
  let peak=0,padded=0,jobCells=0;
  for(const [i,{y,seed}] of tests.entries()) {
    if(quick&&i>=3)break;
    const r=i===0?first:await run(y,seed);
    assert.equal(r.total,sum(Object.values(r.parts)));
    peak=Math.max(peak,r.peak);padded=Math.max(padded,r.padded);jobCells=Math.max(jobCells,r.peakCells);
    assert(padded<=930000,'insufficient margin '+padded);
    profiles.push({y,seed:String(seed),hash:r.hash,total:r.total,peak:r.peak});
    r.gas.forEach((v,j)=>maxima[j]=Math.max(v,maxima[j]));
  }
  const cells8=size.fixedCells+8*jobCells;
  if(model.magic!=='SCD3')assert(cells8+4000<65536,'insufficient account space '+cells8);
  return {parts:first.parts,total:first.total,segments:cuts.length,peak,padded,...size,
    jobCells,cells8,free:65536-cells8,banks,cuts,gas:first.gas,profiles,...(model.magic==='SCD3'?{maxima,memory:first.memory}:{})};
}
async function main(args) {
  const quick=args.includes('--quick'),full=args.includes('--full'),compact=!args.includes('--inline');
  const targets=args.filter(a=>!a.startsWith('--'));
  if(!targets.length)targets.push(...Object.keys(presets));
  const file=path.join(__dirname,'flow-report.json');
  const report=fs.existsSync(file)?JSON.parse(fs.readFileSync(file,'utf8')):{};
  for(const name of targets) {
    const fixture=Object.hasOwn(presets,name);
    const model=readModel(fixture?generate(presets[name]):fs.readFileSync(name));
    assert(['SCD2','SCD3'].includes(model.magic));
    const result=await measure(model,{quick,full,compact,shareRGB:!args.includes('--unshared')});
    const {cuts,gas,profiles,...summary}=result;
    console.log(name,profiles.length,'matched',summary);
    if(fixture&&compact&&!quick) {
      report[name]=result;
      fs.writeFileSync(file,JSON.stringify(report,null,2)+'\n');
    }
  }
}
if(require.main===module)main(process.argv.slice(2)).catch(e=>{console.error(e.stack.slice(0,2000));process.exitCode=1;});
module.exports={measure,presets};
