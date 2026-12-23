// Sequential by default to bound host memory. Every child operates on local
// artefacts and the Sandbox configuration pinned in fixtures.json.
const {spawnSync}=require('node:child_process');
const path=require('node:path'),assert=require('node:assert/strict');
const {options,name}=require('./options.cjs');
const cases=[
  ['--student'],['--portable'],['--on-read'],['--free-seeds'],
  ['--gif'],['--portable','--gif'],['--on-read','--gif'],
  ['--webp'],['--on-read','--webp'],['--portable','--webp'],['--open','--webp'],
  ['--delta'],['--on-read','--delta'],['--portable','--delta'],
  ['--jpeg'],['--portable','--jpeg'],['--on-read','--jpeg'],
  ['--jpeg32'],['--portable','--jpeg32'],['--on-read','--jpeg32'],
  ['--edition','--cache'],['--open','--checksums','--cache'],['--open','--free-seeds']
];
function run(script,flags=[]){
  const entry=path.join(__dirname,script);
  console.log('\n>',script,flags.join(' '));
  const r=spawnSync(process.execPath,[entry,...flags],{stdio:'inherit',cwd:path.dirname(__dirname)});
  if(r.error)throw r.error;
  if(r.status!==0)throw Error(script+' exited '+(r.signal??r.status));
}
function suite(argv=process.argv.slice(2)){
  const has=k=>argv.includes('--'+k);
  const workers=argv.find(a=>a.startsWith('--workers='))??'--workers=1';
  const quick=has('quick'),all=has('all');
  assert(!has('probe')&&!has('separate'),'The suite uses complete Studio models');
  assert(!quick||!all);
  assert(!quick||!has('sale'),'Run the sale separately from the quick suite');
  const resume=has('resume')?['--resume']:[];
  const modes=all?cases:[argv.filter(x=>!x.startsWith('--workers=')&&!x.startsWith('--python=')&&x!=='--sale'&&x!=='--resume')];
  const sales=[['--student'],['--delta'],['--jpeg'],['--jpeg32']];
  if(has('sale')&&!all)assert(sales.some(a=>name(options(a))===name(options(modes[0]))),
    'Choose --student, --delta, --jpeg, --jpeg32 or --all for a full sale');
  run('student/bounds.cjs');
  run('student/verify.cjs',argv.filter(a=>a.startsWith('--python=')));
  run('delta/check.cjs');
  run('jpeg/check.cjs');
  run('jpeg/test-dc.cjs');
  run('jpeg/check.cjs',['--jpeg32']);
  run('jpeg/test-dc.cjs',['--jpeg32']);
  for(const test of ['bench.cjs','test-lanes.cjs','test-face.cjs','open/bench.cjs','open/check-crc.cjs','student/bench.cjs'])run(test);
  run('student/bench.cjs',['--packed']);
  run('test-bundle.cjs');
  if(quick){
    // A full mint with a preloaded, complete model. The small permission
    // fixtures keep the default regression test affordable on laptops.
    run('mint.cjs',['--student']);
    run('mint.cjs',['--webp','--probe']);
    run('mint.cjs',['--delta','--probe']);
    run('mint.cjs',['--jpeg','--probe']);
    run('mint.cjs',['--jpeg32','--probe']);
    for(const mode of [['--student'],['--portable','--gif'],['--on-read']])
      run('test-studio.cjs',[...mode,'--probe']);
    run('boundary.cjs',['--student','--probe']);
    return;
  }
  for(const flags of modes){
    const opts=options(flags);
    console.log('Testing',name(opts));
    for(const script of ['upload.mjs','test-studio.cjs','boundary.cjs','burst.cjs','lifetime.cjs'])run(script,flags);
    run('crosscheck.cjs',[...flags,workers,...resume]);
    if(opts.freeSeeds)run('crosscheck.cjs',[...flags,workers,...resume,'--extra']);
  }
  if(has('sale')){
    for(const flags of all?sales:modes)run('sellout.cjs',[...flags,'--resume']);
  }
}
if(require.main===module)suite();
module.exports={suite,cases};
