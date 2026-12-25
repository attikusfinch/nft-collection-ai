const assert=require('node:assert/strict');
const {beginCell,Cell}=require('@ton/core');
const {probe}=require('../turbo/vm.cjs');
const {dictionary,stats}=require('../turbo/model.cjs');
const {load,render,noise,hash}=require('./model.cjs');
const {coatCode,viewCode,worldCode}=require('./infer.cjs');
const {plan}=require('./strategy.cjs');
const {snake,imageData,layout}=require('./content.cjs');
const src=`import "network"
get fun simulate(data:cell,state:cell,t:int,seed:int):(cell,bool) {
    val pages=createMapFromLowLevelDict<uint10,cell>(data.beginParse().loadDict());
    var j=state.beginParse().isEmpty()?initInference(t,seed):Inference.fromCell(state);
    val file=advance(mutate j,pages);
    if(file!=null){return (file,true);}
    return (j.toCell(),false);
}
get fun referenceNoise(seed:int):array<int>{return latent(seed);}
fun onInternalMessage() {}
`;

function preferred(model){
  return model.wardrobe?[3,11,6,2,7,1]:model.extra?[3,1,6,2,1,2]:model.views?[3,1,6,2]:[3,1,6];
}
// One full generator evaluation per route covers each matrix at least
// once. Choose only training accessory/background combinations.
function coverage(model) {
  const route=new Set(model.layers.filter(l=>l.bank).map(l=>l.route));
  // A split view has 20 embeddings, addressed through three pages.
  // Each page uses the same two reference reads for all eight slots.
  if(model.viewCodes===4) {
    assert.equal(route.size,0);
    return [0,2,4].map(view=>{
      const y=preferred(model);
      y[3]=view;
      return y;
    });
  }
  if(!route.size)return [preferred(model)];
  const sizes=[4,8,8,5,4,3];
  const n=Math.max(...[...route].map(i=>sizes[i]));
  const labels=Array.from({length:n},(_,j)=>{
    const y=preferred(model);
    for(const i of route)y[i]=j%sizes[i];
    if(route.has(1))y[2]=(y[1]*3+3)%8;
    else if(route.has(2))y[1]=(y[2]*3+1)%8;
    assert(y[2]!==((y[1]*3+2)%8));
    return y;
  });
  for(const i of route)assert.equal(new Set(labels.map(y=>y[i])).size,sizes[i]);
  return labels;
}

// Only the calibration getter may use the small input dictionary.
// Replacing unused values by distinct sentinels keeps every key and
// branching position. Real signed orders always use the complete state.
function payloads(p,compact) {
  const data=pages=>beginCell().storeDict(dictionary(pages)).endCell();
  if(!compact)return Array(p.steps).fill(data(p.pages));
  const markers=p.pages.map((_,i)=>beginCell().storeUint(0x554e5553,32).storeUint(i,10).endCell());
  return p.cuts.map((end,i)=>{
    const active=new Set(p.inputs.slice(i?p.cuts[i-1]:0,end).flat());
    return data(p.pages.map((v,j)=>active.has(j)?v:markers[j]));
  });
}
async function runner(model,options={}) {
  const p=plan(model,options);
  const log=options.quiet?()=>{}:console.log;
  log('pages',p.pages.length,stats(...p.pages),'steps',p.steps);
  const inputs=payloads(p,options.compact);
  const {run}=await probe(src,p.files);
  return async(y=preferred(model),seed=0x98fe734567cd0876n)=>{
    if(model.views && y.length===3)y=[...y,2];
    if(model.extra && y.length===4)y=[...y,1,model.wardrobe?1:2];
    const attrs=64*y[0]+8*(y[1]&7)+((y[1]&8)<<12)+y[2]+(y[3]??0)*256+
      (y[4]??0)*2048+(y[5]??0)*(model.wardrobe?16384:8192);
    const z=(await run('referenceNoise',[seed])).reader.readTuple();
    for(const v of noise(model,seed)) assert.equal(z.readNumber(),v);
    let state=Cell.EMPTY,total=0,peak=0;
    const trace=[];
    for(let step=0;step<p.steps;step++) {
      const {reader,gas}=await run('simulate',[inputs[step],state,attrs,seed],2500000);
      state=reader.readCell();
      const done=reader.readBoolean();
      assert.equal(done,step===p.steps-1);
      trace.push(gas);
      peak=Math.max(gas,peak);
      total+=gas;
      const begin=step?p.cuts[step-1]:0;
      const name=p.stages.filter(s=>s.begin<p.cuts[step] && begin<s.begin+s.count).map(s=>s.name).join('+');
      log(step,name,gas,'gas, state',stats(state).cells);
    }
    const actual=layout(model)?imageData(state,layout(model)):snake(state);
    const expected=render(model,y,seed);
    if(!actual.equals(expected)) {
      const at=actual.findIndex((v,i)=>v!==expected[i]);
      throw Error('File mismatch at '+at+' got '+actual[at]+' expected '+expected[at]);
    }
    if(options.onImage)options.onImage(actual);
    log('identical',hash(actual).toString('hex'),total,'gas, peak',peak);
    return {trace,peak,total,parts:p.parts,stages:p.stages,cuts:p.cuts};
  };
}
async function simulate(model,options={},y,seed) {
  return (await runner(model,options))(y,seed);
}
async function verifyViews(model) {
  assert.equal(model.viewCodes,4);
  const run=await runner(model,{quiet:true,compact:true});
  const seeds=new Map();
  // Use the actual noise table. Include both sides of the zero threshold
  // and keep the same seeds across the five public view indices.
  for(let i=0n;i<4096n&&seeds.size<4;i++) {
    const z=noise(model,i);
    const k=Number(z[0]>=32)+2*Number(z[1]>=32);
    assert.equal(viewCode(model,z),k);
    if(z[0]===31+(k&1)&&z[1]===31+(k>>1))seeds.set(k,i);
  }
  assert.equal(seeds.size,4);
  for(let v=0;v<5;v++) {
    const y=preferred(model);
    y[3]=v;
    for(const seed of seeds.values())await run(y,seed);
  }
  console.log('All 20 split view predictions match TVM byte for byte');
  if(model.coatCodes!==4)return;
  // The seed also picks one of four breeds inside each requested coat.
  const breeds=new Map();
  for(let i=0n;breeds.size<4;i++) {
    assert(i<4096n);
    const code=coatCode(model,noise(model,i));
    if(!breeds.has(code))breeds.set(code,i);
  }
  for(let coat=0;coat<4;coat++) {
    const y=preferred(model);
    y[0]=coat;
    for(const seed of breeds.values())await run(y,seed);
  }
  console.log('All 16 breeds match TVM byte for byte');
  const scenes=new Map();
  for(let i=0n;scenes.size<4;i++) {
    assert(i<4096n);
    const code=worldCode(model,noise(model,i));
    if(!scenes.has(code))scenes.set(code,i);
  }
  for(let world=0;world<8;world++) {
    const y=preferred(model);
    y[2]=world;
    for(const seed of scenes.values())await run(y,seed);
  }
  console.log('All 32 backgrounds match TVM byte for byte');
}
async function envelope(model, options) {
  const run=await runner(model,{compact:true,...options});
  const labels=coverage(model),probes=[];
  for(const y of labels)probes.push(await run(y));
  const trace=probes[0].trace.map((_,i)=>Math.max(...probes.map(p=>p.trace[i])));
  return {...probes[0],trace,peak:Math.max(...trace),total:trace.reduce((a,b)=>a+b,0),
    profiles:probes.map((p,i)=>({labels:labels[i],trace:p.trace}))};
}
if(require.main===module) {
  const model=load(process.argv.find(v=>v.endsWith('.bin')));
  const verify=process.argv.includes('--compare');
  const check=async()=>{
    if(process.argv.includes('--views'))return verifyViews(model);
    if(!verify)return simulate(model);
    const programs=new Map();
    const ref=await envelope(model,{quiet:true,compact:false,programs});
    const small=await envelope(model,{quiet:true,compact:true,programs});
    assert.deepEqual(ref,small);
    const frozen=model.meta.calibration;
    if(frozen){
      assert.deepEqual(ref.profiles,frozen.profiles);
      assert.deepEqual(ref.trace,frozen.trace);
      assert.equal(ref.total,frozen.gas);
    }
    console.log('Full and compact probes agree on bytes and gas for',ref.profiles.length,'profiles of',ref.trace.length,'steps');
  };
  check().catch(e=>{console.error(e.stack.slice(0,1800));process.exitCode=1;});
}
module.exports={simulate,runner,coverage,envelope,verifyViews};
