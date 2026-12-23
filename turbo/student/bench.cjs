const {probe}=require('../vm.cjs');
const {network,embedding,render,buildPages}=require('./model.cjs');
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {Cell}=require('@ton/core');
const {snake}=require('../test-lanes.cjs');
const {scanlines}=require('../edition.cjs');
const {ordinal}=require('../weights.cjs');
const src=`import "kernel"
get fun draw(seed:int,table:cell,feat:cell,net:cell,tail:cell):(cell,cell) {
    return stripe(latent(seed,table),feat,net,tail,true);
}
fun onInternalMessage() {}`;
async function main(){
  const packed=process.argv.includes('--packed');
  const {run,fift}=await probe(src,{'gif.tolk':fs.readFileSync(path.join(__dirname,'gif.tolk'),'utf8'),'kernel.tolk':'const GIF = false\nconst PACKED = '+packed+'\n'+fs.readFileSync(path.join(__dirname,'kernel.tolk'),'utf8')});
  fs.mkdirSync(path.join(__dirname,'../tmp'),{recursive:true});
  fs.writeFileSync(path.join(__dirname,'../tmp/student.fif'),fift);
  const theme=20,o=ordinal(theme);
  const table=buildPages({subset:[o]})[124];
  for(const seed of [5490,0,524287]){
    const pose=embedding(o,seed>>>15,false);
    const net=network(8*(seed>>>15&1)+4*(seed>>>18)+Math.floor(o/15),packed);
    const raw=scanlines(render(theme,seed));
    let head=Cell.EMPTY,cursor,gas=0;
    for(let i=15;i>=0;i--){
      if(i%4===3)cursor=pose.refs[i>>>2];
      const w=net.refs[i>>>2].refs[i&3];
      const r=await run('draw',[seed,table,cursor,w,head]);
      head=r.reader.readCell();
      cursor=r.reader.readCell();
      gas+=r.gas;
      const got=snake(head),expected=raw.subarray(i*1032);
      const at=got.findIndex((x,i)=>x!==expected[i]);
      assert(at===-1&&got.length===expected.length,
        'stripe '+i+' pixel '+at+': '+got.subarray(at,at+20).toString('hex')+' vs '+expected.subarray(at,at+20).toString('hex'));
    }
    console.log('seed',seed,'gas with 16 latent calls',gas);
  }
}
if(require.main===module)main().catch(e=>{console.error(e.stack.slice(0,1700));process.exitCode=1;});
