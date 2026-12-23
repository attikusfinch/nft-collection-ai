// Reproduce the integer export from a fixed floating-point checkpoint.
// No training data, teacher, RPC, private key or signing device is needed.
// Calibrate a fresh copy in tmp. Never overwrite the supplied model.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {spawnSync}=require('node:child_process');
const {hash,load}=require('./model.cjs');
const root=path.dirname(__dirname);
const at=(...p)=>path.join(__dirname,...p);
const hex=bytes=>hash(bytes).toString('hex');

function argumentsFor(meta) {
  assert.equal(meta.device,'cpu');
  assert(meta.refit && !meta.prune && !meta.tune);
  const args=['--device','cpu','--margin',meta.margin,'--batches',meta.batches,
    '--rounding',meta.rounding,'--refit',...meta.refit,'--refit-batches',meta.refitBatches];
  if(meta.compact){
    args.push('--compact');
    for(const l of meta.layers.filter(l=>l.words))args.push(l.narrow?.units?-1:l.narrow?.shift??0);
    if(meta.packFirst)args.push('--pack-first');
  }
  if(meta.rowBudget!=null)args.push('--row-budget',meta.rowBudget);
  if(meta.dctFit)args.push('--dct-budget',meta.dctFit.allowance);
  if(meta.impact)args.push('--impact',meta.impact);
  if(meta.recovery)args.push('--recover',meta.recovery.steps);
  if(meta.keepBN)args.push('--keep-bn');
  if(meta.recovery?.faceWeight)args.push('--face-weight',meta.recovery.faceWeight);
  if(meta.projection!=null)args.push('--projection',meta.projection);
  return args.map(String);
}

function run(program,...args){
  const r=spawnSync(program,args,{stdio:'inherit',cwd:root,windowsHide:true});
  if(r.error)throw r.error;
  assert.equal(r.status,0,path.basename(args[0])+' failed');
}

function reproduce(model,source){
  const original=load(model);
  const {meta}=original;
  assert.equal(hex(fs.readFileSync(source)),meta.sourceSHA256,'Floating-point checkpoint digest');
  const base=at('tmp');
  fs.mkdirSync(base,{recursive:true});
  const folder=fs.mkdtempSync(path.join(base,'reproduce-'));
  const file=path.join(folder,'model.bin');
  run(process.env.PYTHON||'python',at('quantize.py'),source,'--out',file,...argumentsFor(meta));
  const compiled=load(file);
  assert(compiled.raw.equals(original.raw),'Different integer weights');
  for(const ext of ['.fixture.json',original.spectrum?'.fixture.dct':'.fixture.rgb']){
    assert(fs.readFileSync(model.replace(/\.bin$/,ext)).equals(fs.readFileSync(file.replace(/\.bin$/,ext))),
      'Different fixed-seed predictions '+ext);
  }
  run(process.execPath,at('model.cjs'),file);
  run(process.execPath,at('calibrate.cjs'),file,'--write','--combine='+JSON.stringify(meta.runtime.combine),
      '--slices='+meta.runtime.firstSlices,'--item='+meta.policy.item,
      ...(meta.runtime.inlineGrid?['--inline-grid']:[]),...(meta.runtime.adjacent?['--adjacent']:[]),
      ...(meta.runtime.registers?['--registers']:[]),...(meta.runtime.anchorCode?['--anchor-code']:[]),
      ...(meta.runtime.deltaCode?['--delta-code']:[]));
  const candidate=load(file);
  for(const key of ['runtime','policy','calibration'])assert.deepEqual(candidate.meta[key],meta[key],key);
  console.log('Identical weights, fixtures and TVM pricing',meta.sha256,folder);
}

if(require.main===module){
  const argv=process.argv.slice(2);
  assert(argv.every(x=>/^--(source|model)=.+/.test(x)));
  const param=(key,defaultPath)=>path.resolve(argv.find(x=>x.startsWith(key+'='))?.slice(key.length+1)||defaultPath);
  reproduce(param('--model',at('model.bin')),param('--source',at('generator.pt')));
}
module.exports={argumentsFor,reproduce};
