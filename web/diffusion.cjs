'use strict';
// Publish the Diffusion studio to GitHub Pages. The page, worker and
// reference engine are copied verbatim except for their relative paths.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const root=path.resolve(__dirname,'..'),dir=path.join(root,'docs/diffusion');
const read=name=>fs.readFileSync(path.join(root,'diffusion',name));
const model=read('model/scd3.bin');
const tag=require('node:crypto').createHash('sha256');
for(const name of ['demo/index.html','demo/app.js','demo/traits.js','demo/worker.js','demo/style.css','demo/assets/traits.webp','tvm/infer.js','model/scd3.bin'])tag.update(read(name));
const version=tag.digest('hex').slice(0,8);
function rewrite(name,pairs){
  let text=read(name).toString('utf8');
  for(const [from,to] of pairs){
    assert.equal(text.split(from).length,2,name+' must contain '+from+' once');
    text=text.replace(from,()=>to);
  }
  assert(!/['"(]\.\.\/[^"]/.test(text),name+' still leaves the published folder');
  return text;
}
const v='?v='+version;
const files={
  'index.html':rewrite('demo/index.html',[['href="style.css"','href="style.css'+v+'"'],
    ['src="traits.js"','src="traits.js'+v+'"'],['src="app.js"','src="app.js'+v+'"'],
    ['<div class="brand">','<a class="brand" href="../">'],['Studio Cats</div>','Studio Cats</a>'],
    ['../../docs/diffusion/testnet.html','testnet.html']]),
  'app.js':rewrite('demo/app.js',[["'../tvm/infer.js'","'infer.js"+v+"'"],["new Worker('worker.js')","new Worker('worker.js"+v+"')"]]),
  'traits.js':read('demo/traits.js'),
  'worker.js':rewrite('demo/worker.js',[["'../tvm/infer.js'","'infer.js"+v+"'"],["'../model/scd3.bin'","'scd3.bin"+v+"'"]]),
  'style.css':rewrite('demo/style.css',[['url(assets/traits.webp)','url(assets/traits.webp'+v+')']]),
  'infer.js':read('tvm/infer.js'),'scd3.bin':model
};
for(const name of fs.readdirSync(path.join(root,'diffusion/demo/assets')))files['assets/'+name]=read('demo/assets/'+name);
if(process.argv.includes('--check')){
  for(const [name,body] of Object.entries(files))
    assert(fs.readFileSync(path.join(dir,name)).equals(Buffer.from(body)),'Rebuild docs/diffusion/'+name);
  console.log('Published Diffusion page is current',version);
}else{
  fs.mkdirSync(path.join(dir,'assets'),{recursive:true});
  for(const [name,body] of Object.entries(files))fs.writeFileSync(path.join(dir,name),body);
  console.log('docs/diffusion ready',version,Object.keys(files).length,'files');
}
