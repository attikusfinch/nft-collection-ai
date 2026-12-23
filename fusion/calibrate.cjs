// Select message boundaries and quote this exact binary on the pinned
// Sandbox config. Never edits a released policy or sends network traffic.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {load}=require('./model.cjs');
const {optimize}=require('./schedule.cjs');
const {quote}=require('./fees.cjs');
const {config}=require('../turbo/vm.cjs');
const {setup,mint}=require('./mint.cjs');
const {sample}=require('./upload.cjs');

async function calibrate(src,options={}) {
  const net=load(src);
  const schedule=await optimize(net,options);
  const policy=await quote(net,schedule.trace,options.item);
  console.log('quote',policy);
  return {runtime:schedule.options,policy,calibration:{config:config.hash().toString('hex'),
    gas:schedule.total,trace:schedule.trace,steps:schedule.steps,paddedPeak:schedule.peak,
    profiles:schedule.profiles}};
}
async function main() {
  const src=process.argv.find(v=>v.endsWith('.bin'));
  const opt=k=>process.argv.find(v=>v.startsWith(k+'='))?.split('=')[1];
  assert(src && path.extname(src)==='.bin','Supply a candidate .bin');
  const metadata=src.replace(/\.bin$/,'.json');
  const basis=load(src);
  const {runtime,policy,calibration}=await calibrate(src,{
    inlineGrid:process.argv.includes('--inline-grid'),
    adjacent:process.argv.includes('--adjacent'),
    registers:process.argv.includes('--registers'),
    anchorCode:process.argv.includes('--anchor-code'),
    deltaCode:process.argv.includes('--delta-code'),
    firstSlices:Number(opt('--slices')||2),combine:JSON.parse(opt('--combine')||'0'),limit:Number(opt('--limit')||957000),item:opt('--item')
  });
  const meta={...basis.meta,runtime,policy,calibration};
  if(!process.argv.includes('--write')) {
    console.log(JSON.stringify({runtime,policy,calibration}));
    return;
  }
  const dir=fs.realpathSync(path.dirname(metadata));
  const inside=path.relative(fs.realpathSync(path.join(__dirname,'tmp')),dir);
  assert(inside&&!inside.startsWith('..')&&!path.isAbsolute(inside),'Only update a local candidate in fusion/tmp');
  fs.writeFileSync(metadata+'.new',JSON.stringify(meta,null,2)+'\n');
  fs.renameSync(metadata+'.new',metadata);
  const ctx=await setup(src);
  try {
    const text=basis.extra?'Рыжий пират с шарфом в снегу смотрит вправо, фото':sample;
    const {result}=await mint(ctx,text);
    assert.equal(result.bound,policy.bound);
    assert.equal(result.generatorSteps,calibration.steps);
    console.log('W5',result);
    fs.writeFileSync(path.join(dir,'quote.json'),JSON.stringify(result,null,2)+'\n');
  } finally {ctx.user.dispose();}
}
if(require.main===module)main().catch(e=>{console.error(e.stack.slice(0,1600));process.exitCode=1;});
module.exports={calibrate};
