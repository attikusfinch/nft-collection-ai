// Pick a sequence of transaction boundaries for fixed weights. Each edge
// in the scheduling graph processes a contiguous slice of the same model.
// Costs are measured in TVM and only used OFFLINE. The deployed code has
// constant cut positions, independent of the buyer and seed.
const assert=require('node:assert/strict');
const {load}=require('./model.cjs');
const {envelope}=require('./test-run.cjs');
const {compile}=require('./kernel.cjs');

function pathFor(trace,discount,limit,forbid=new Set(),separate=new Set()) {
  const best=[{peak:0,cuts:[]}];
  const compare=(a,b)=>a.cuts.length-b.cuts.length||a.peak-b.peak;
  for(let i=1;i<=trace.length;i++) {
    const opts=[];
    let cost=i===trace.length?52000:19000;
    for(let j=i-1;j>=0;j--) {
      if(j<i-1&&separate.has(j+1))break;
      cost+=trace[j]-(j<i-1?discount[j]:0);
      if(j===0)cost+=280000;
      if(cost>limit)break;
      if(best[j]&&!forbid.has(j+'-'+i))
        opts.push({peak:Math.max(cost,best[j].peak),cuts:[...best[j].cuts,i]});
    }
    best.push(opts.sort(compare)[0]);
  }
  return best.at(-1);
}
function margin(trace) {
  return trace.map((v,i)=>v+(i===0?299000:i===trace.length-1?52000:19000));
}
async function optimize(model,{limit=957000,firstSlices=2,combine=0,inlineGrid=false,adjacent=false,registers=false,anchorCode=false,deltaCode=false,quiet=false}={}) {
  const base={batch:[1,1,1],bands:1,firstSlices,combine,stackBias:true,inPlace:true,cuts:null,quiet:true};
  if(inlineGrid)base.inlineGrid=true;
  if(adjacent)base.adjacent=true;
  if(registers)base.registers=true;
  if(anchorCode)base.anchorCode=true;
  if(deltaCode)base.deltaCode=true;
  if(model.spectrum) {
    const k=model.layers.at(-1).rows;
    base.scanBatch=Math.ceil(k/2);
    if(model.size===256) {
      base.scanBatch=Math.min(base.scanBatch,k<=42?14:16);
      base.splitScans=true;
    }
  }
  const programs=new Map();
  const raw=await envelope(model,{...base,programs});
  // No transaction may span two different routing attributes. Thus
  // the per-step maximum below covers all simultaneous route choices
  // without having to rely on the average cost of a generated image.
  const separate=new Set();
  if(model.layers.some(l=>l.bank)) {
    for(const st of raw.stages)
      if(st.name==='grid8'||st.name==='grid16')separate.add(st.begin);
  }
  const discount=raw.trace.map(()=>0);
  const log=quiet?()=>{}:console.log;
  log('single passes',raw.trace);
  for(const st of raw.stages) {
    if(st.name==='coefficients') {
      const saved=compile(model.layers.at(-1),base).cells*72;
      for(let i=0;i<st.count-1;i++)discount[st.begin+i]=saved;
      continue;
    }
    if(!st.name.startsWith('grid') && st.name!=='rgb')continue;
    const side=st.name==='rgb'?32:Number(st.name.slice(4));
    const l=model.layers.find(l=>l.side===side);
    // VM pays 25 instead of 100 on a repeated cell read. One layer
    // program, many spatial phases. A small discount for repeated reads
    // is validated again by executing each proposed grouped program.
    const saved=(programs.get([l.name,0,l.rows].join('/'))??compile(l)).cells*72;
    for(let i=0;i<st.count-1;i++)discount[st.begin+i]=saved;
  }
  const forbid=new Set();
  for(let pass=0;pass<12;pass++) {
    const best=pathFor(raw.trace,discount,limit,forbid,separate);
    assert(best,'No safe partition at this size. Split the first convolution or reduce the layer width.');
    const options={...base,cuts:best.cuts};
    delete options.quiet;
    const grouped=await envelope(model,{...options,quiet:true,programs});
    const limits=margin(grouped.trace),peak=Math.max(...limits);
    log('attempt',pass+1,'messages',limits.length,'gas',grouped.total,'padded peak',peak);
    if(peak<=limit) {
      return {options,steps:limits.length,total:grouped.total,peak,trace:grouped.trace,
        unfused:raw.total,unfusedSteps:raw.parts,profiles:grouped.profiles};
    }
    for(const [i,v] of limits.entries())if(v>limit)
      forbid.add((best.cuts[i-1]||0)+'-'+best.cuts[i]);
  }
  throw Error('Try less aggressive grouping.');
}
if(require.main===module){
  const params=process.argv.slice(2);
  const opt=k=>params.find(s=>s.startsWith(k+'='))?.split('=')[1];
  optimize(load(params.find(s=>s.endsWith('.bin'))),{
    inlineGrid:params.includes('--inline-grid'),adjacent:params.includes('--adjacent'),
    registers:params.includes('--registers'),anchorCode:params.includes('--anchor-code'),deltaCode:params.includes('--delta-code'),
    limit:Number(opt('--limit')||957000),combine:JSON.parse(opt('--combine')||'0'),firstSlices:Number(opt('--slices')||2)
  }).then(result=>console.log(JSON.stringify(result))).catch(e=>{
    console.error(e.stack.slice(0,1300));process.exitCode=1;
  });
}
module.exports={optimize,pathFor,margin};
