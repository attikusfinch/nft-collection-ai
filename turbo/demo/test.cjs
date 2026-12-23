// Decode the distribution HTML, independently recover palette indices and
// compare every output with its scalar renderer. No network or browser.
const fs=require('node:fs'),assert=require('node:assert/strict');
const {randomBytes}=require('node:crypto');
const {load,decode85}=require('./core.cjs');
const {output,encode85,records}=require('../demo.cjs');
const {queue,themeId,banks,reference}=require('../weights.cjs');
const {light}=require('../edition.cjs');
const compact=require('../student/model.cjs');
const delta=require('../delta/model.cjs');
const jpeg=require('../jpeg/model.cjs');
const jpeg32=require('../jpeg32/model.cjs');
const colors=require('../../prism/palettes.json');

async function test(file,full,local){
  for(let n=0;n<48;n++){
    const a=randomBytes(n);
    assert(a.equals(decode85(encode85(a))));
  }
  const html=fs.readFileSync(file,'utf8');
  assert(!/\b(?:src|href)=["']https?:/i.test(html));
  assert(html.includes("default-src 'none'"));
  const data=JSON.parse(html.split('<script id="pack" type="application/json">')[1].split('</script>')[0]);
  assert.deepEqual(data.queue,queue);
  assert.deepEqual(data.sales,records(local));
  const render=await load(data.models);
  for(const [t,s] of [[-1,1],[15,0],[17,155],[63,1],[55,524288],[0,-1],[0,0.5]])
    assert.throws(()=>render(t,s),/Invalid/);
  let n=0;
  for(const [o,row] of queue.entries()){
    const t=themeId(o);
    for(const s of [...(full?row:[row[0]]),0,524287]){
      const actual=render(t,s);
      const expected=[
        [reference(banks[(s>>>15)&1].bytes,t,s),colors[t]],
        [compact.render(t,s),compact.palettes[t]],
        [delta.render(t,s),delta.palettes[t]]
      ];
      for(const [k,[pixels,palette]] of expected.entries()){
        const rgba=Buffer.alloc(4*128*128,255);
        for(let i=0;i<pixels.length;i++){
          const ix=light(s)*768+3*pixels[i];
          for(let j=0;j<3;j++)rgba[4*i+j]=palette[ix+j];
        }
        assert(rgba.equals(new Uint8Array(actual[k].buffer)),'RGB mismatch at '+[t,s,k]);
      }
      assert(jpeg.oracle(t,s).equals(actual[3]));
      assert(jpeg32.oracle(t,s).equals(actual[4]));
      n++;
    }
  }
  console.log('Offline demo verified',n,'inputs in five models');
}
if(require.main===module)test(output,process.argv.includes('--full'),process.argv.includes('--local'))
  .catch(e=>{console.error(e.stack?.slice(0,1200));process.exitCode=1;});
module.exports={test};
