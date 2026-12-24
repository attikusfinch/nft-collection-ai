// Reproduce the released integer model, generators, Sandbox receipts and
// offline lab in fresh processes. The multi-hour edition run is separate.
const assert=require('node:assert/strict');
const {spawnSync}=require('node:child_process');
const path=require('node:path');
const args=process.argv.slice(2);
assert(args.every(v=>v==='--quick'||v==='--all'||v==='--sellout'||v==='--python'));
const quick=args.includes('--quick');
const run=(file,...flags)=>{
  const src=path.join(__dirname,file+'.cjs');
  const before=Date.now();
  console.log('Checking',file,...flags);
  const result=spawnSync(process.execPath,[src,...flags],{
    cwd:path.dirname(__dirname),stdio:'inherit',windowsHide:true,
  });
  if(result.error)throw result.error;
  assert.equal(result.status,0,file+' failed '+(result.signal||''));
  console.log(file,'ok',Math.round((Date.now()-before)/100)/10,'s');
};
const wardrobe=path.join(__dirname,'wardrobe','model.bin');
run('model');
run('model',wardrobe);
run('test-base');
run('test-wardrobe',...(quick?[]:['--full']));
run('test-unique');
run('test-prompt','--wardrobe',quick?'--quick':'--all');
run('test-bundle',wardrobe);
run('test-clamp',...(quick?[]:['--full']));
run('test-bias');
run('test-byte-grid');
run('test-grid');
run('test-kernel',path.join(__dirname,'model.bin'),...(quick?['--quick']:[]));
run('test-wide');
run('test-prompt',quick?'--quick':'--all');
run('test-run',...(quick?[]:['--compare']));
run('mint',wardrobe);
run('demo');
run('demo/test',...(quick?[]:['--full']));
if(!quick) {
  if(require('./model.cjs').load().viewCodes===4)run('test-run','--views');
  run('test-raster');
  run('test-codewords');
  run('test-spectral');
  run('test-spectral','[45,15]');
  run('test-high','[28,6,256]','10');
  run('test-high','[28,6,256]','12','--split');
  run('test-high','[28,6,256]','14','--split');
  run('test-high','[29,7,256]','11','--split');
  run('test-high','[36,6,256]','12','--split');
  run('test-high','[36,6,256]','16','--split');
  run('test-bundle');
  run('test-long');
  run('upload');
  run('test-sale');
  run('test-burst');
  run('check-images');
  run('test-run',wardrobe,'--compare');
  run('test-run',wardrobe,'--views');
  // Work in tmp so new Sandbox seeds cannot change the checked-in receipts.
  const fs=require('node:fs');
  const tmp=path.join(__dirname,'tmp','wardrobe-check');
  fs.mkdirSync(tmp,{recursive:true});
  for(const name of ['model.bin','model.json'])fs.copyFileSync(path.join(__dirname,'wardrobe',name),path.join(tmp,name));
  for(const name of ['test-long','upload','test-sale','test-burst'])run(name,path.join(tmp,'model.bin'));
}
// Full-edition receipts are an independent, multi-hour optional benchmark.
if(require('node:fs').existsSync(path.join(__dirname,'edition.jsonl')))
  run('report','--verify',...(quick?['--quick']:[]));
if(args.includes('--python')){
  for(const [name,...flags] of [['test-metrics'],['test-routes'],['test-refit'],['test-narrow'],['test-output'],['test-fold'],
      ['test-transport'],['test-face'],['test-spectral'],['test-spectral','--native']]){
    const script=path.join(__dirname,name+'.py');
    const result=spawnSync(process.env.PYTHON||'python',[script,...flags],{cwd:path.dirname(__dirname),stdio:'inherit',windowsHide:true});
    if(result.error)throw result.error;
    assert.equal(result.status,0,name+' failed');
  }
}
if(args.includes('--sellout'))run('sellout','--resume');
console.log(quick?'Fusion smoke checks passed':'Fusion release verified');
