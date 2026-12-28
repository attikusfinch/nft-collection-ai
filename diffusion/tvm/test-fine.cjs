'use strict';
const fs=require('node:fs'),path=require('node:path');
const {Worker,isMainThread,parentPort,workerData}=require('node:worker_threads');
const shapes=Object.fromEntries([160,192,224].flatMap(h=>[20,30].map(d=>['h'+h+'d'+d,{H1:h,H2:h,U:h/4,V:h/4,density:d/100}])));
const alternatives={
  h192d30r8:{...shapes.h192d30,routes:[5,3,2,2]},
  h224d20r8:{...shapes.h224d20,routes:[5,3,2,2]},
  h224d30r2:{...shapes.h224d30,routes:[5,3,5,2]},
  h192d20s16:{...shapes.h192d20,shift:16},
  h192d20a80:{...shapes.h192d20,A:80,B:40}
};
// Nanoton, using the requested gas tariff and the local snapshot's
// two forwarding allowances. Round only the final quote to a centiton.
function quote({maxima,segments:n}){
  const gas=maxima.reduce((a,b)=>a+b)+24000*n+36000;
  const fee=50000000+32000003+148268*(n+3)+66.7*(1.05*(gas+100*n)+385000);
  return Math.ceil(fee/1e7)/100;
}
function table(report){
  const keys=['noise','L1','MID','L2','L3','Euler','unfold','UP1','UP2','RGB+WebP'];
  const millions=x=>(x/1e6).toFixed(2);
  const rows=Object.entries(report).sort().map(([name,r])=>{
    const h=Number(name.slice(1,4));
    return [''+h+'/'+h/4,'.'+name.slice(5),...keys.map(k=>millions(r.parts[k])),
      millions(r.total),r.segments,r.peak,r.padded,r.fixedCells,r.jobCells,r.cells8,65536-r.cells8,quote(r).toFixed(2)];
  });
  const head=['H/U','D',...keys,'Total','Seg','Peak','Padded','Fixed','Job','Eight','Free','TON est.'];
  return [head,head.map(()=>'---:'),...rows].map(row=>'| '+row.join(' | ')+' |').join('\n');
}
function fixture(shape){
  return require('./infer.js').readModel(require('./flow-random.cjs').generate({
    C:128,A:96,B:48,T:4,fine:2,decoderDensity:{UP1:.40,UP2:.38,RGB:.50},...shape}));
}
async function bench({key,shape,options,quick,full}){
  const r=await require('./test-flow.cjs').measure(fixture(shape),{quick,full,options});
  parentPort.postMessage({key,r});
}
async function main(args){
  const quick=args.includes('--quick'),full=args.includes('--full'),legacy=args.includes('--legacy-kernels');
  const base=legacy||args.includes('--baseline'),alt=args.includes('--alternatives');
  const keys=args.filter(a=>!a.startsWith('--'));
  const cases=alt?alternatives:shapes;
  if(!keys.length)keys.push(...Object.keys(cases));
  const options={fineBaseline:base,baseline:legacy};
  const file=path.join(__dirname,'fine-'+(alt?'alternatives':legacy?'baseline':base?'initial':'report')+(quick?'-quick':'')+'.json');
  const out=fs.existsSync(file)?JSON.parse(fs.readFileSync(file,'utf8')):{};
  if(args.includes('--table')){console.log(table(out));return;}
  const control=path.join(__dirname,'fine-initial.json');
  const before=base||alt||!fs.existsSync(control)?{}:JSON.parse(fs.readFileSync(control,'utf8'));
  async function next(){
    while(keys.length){
      const key=keys.shift(),shape=cases[key];
      if(!shape)throw Error(key);
      const worker=new Worker(__filename,{workerData:{key,shape,options,quick,full}});
      worker.on('message',({key,r})=>{
        console.log(key,r.profiles.length,r.total,r.segments,r.padded,r.cells8,quote(r));
        const old=before[key]?.profiles;
        if(old)require('node:assert/strict').deepEqual(r.profiles.map(p=>p.hash),old.slice(0,r.profiles.length).map(p=>p.hash));
        out[key]=r;
        fs.writeFileSync(file,JSON.stringify(Object.fromEntries(Object.entries(out).sort()),null,2)+'\n');
      });
      worker.on('error',e=>{console.error(key,e.stack.slice(0,900));process.exitCode=1;});
      const code=await new Promise(resolve=>worker.once('exit',resolve));
      if(code)process.exitCode=1;
    }
  }
  const jobs=Number(process.env.SCD_JOBS??6);
  if(!Number.isInteger(jobs)||jobs<1)throw Error('invalid SCD_JOBS');
  await Promise.all(Array.from({length:Math.min(keys.length,jobs,6,Math.max(1,Math.floor(require('node:os').availableParallelism()/2)))},next));
}
if(require.main===module){
  const task=isMainThread?main(process.argv.slice(2)):bench(workerData);
  task.catch(e=>{console.error(workerData?.key??'fine',e.stack.slice(0,900));process.exitCode=1;});
}
module.exports={fixture,shapes,alternatives,quote,table};
