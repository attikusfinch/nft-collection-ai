// Share the same model selection across compiler, benchmarks and rehearsals.
const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path');
const {ordinal}=require('./weights.cjs');
function options(argv=process.argv.slice(2)) {
  const flag=name=>argv.includes('--'+name);
  const portable=flag('portable'),onRead=flag('on-read'),open=flag('open'),edition=flag('edition');
  const student=flag('student')||onRead||portable||(!open&&!edition);
  assert(!onRead||!portable,'Choose one NFT content format');
  const delta=flag('delta'),jpeg32=flag('jpeg32'),jpeg=flag('jpeg')||jpeg32;
  assert(!jpeg32||!flag('jpeg'),'Choose one JPEG decoder');
  assert(!jpeg||student&&!flag('student')&&!delta&&!flag('webp')&&!flag('gif')&&!flag('separate'),
    'JPEG requires its own compact Studio decoder');
  assert(!delta||student&&!flag('student'),'Choose Delta or the regular student');
  const gif=flag('gif'),webp=flag('webp')||delta,freeSeeds=flag('free-seeds')||gif||webp||jpeg;
  assert(!webp||!edition&&!gif&&!flag('separate'),'WebP requires a compact or open Studio model');
  assert(!gif||student&&!flag('separate'),'GIF requires a compact Studio model');
  assert.equal(+open + +student + +edition,1,'Choose exactly one model');
  const dynamic=flag('dynamic')||freeSeeds;
  assert(!(dynamic&&(flag('checksums')||((onRead||portable)&&!gif&&!webp&&!jpeg)||edition)),'Choose a compatible checksum mode');
  const checksums=flag('checksums')||(!dynamic&&!open);
  return {studio:!flag('separate'),cache:flag('cache'),open,student,checksums,freeSeeds,onRead,portable,gif,webp,delta,jpeg,jpeg32};
}
function probeSubset(opts,theme=20) {
  if(theme!==255)opts.subset=theme<128?[ordinal(theme)]:[0,1,2].map(i=>ordinal((theme-128)*3+i));
  return opts;
}
function name(opts) {
  const arch=opts.portable?'portable':opts.onRead?'on-read':opts.student?'student':opts.open?'open':'edition';
  const flavor=opts.jpeg32?'-jpeg32':opts.jpeg?'-jpeg':opts.delta?'-delta':opts.webp?'-webp':opts.gif?'-gif':opts.freeSeeds?'-free':opts.open&&opts.checksums?'-table':opts.student&&!opts.checksums?'-dynamic':'';
  return (opts.studio?'':'separate-')+arch+flavor+(opts.subset?'-probe':'');
}
function file(opts,test,ext='json') {
  const dir=path.join(__dirname,'tmp');
  fs.mkdirSync(dir,{recursive:true});
  return path.join(dir,name(opts)+'-'+test+'.'+ext);
}
function save(opts,test,result) {
  fs.writeFileSync(file(opts,test),JSON.stringify(result,null,2)+'\n');
}
module.exports={options,probeSubset,name,file,save};
