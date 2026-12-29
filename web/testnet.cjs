'use strict';
// Build the testnet page of the Diffusion collection: public templates,
// model pages and the browser bundle. Nothing here signs or sends.
// Run web/diffusion.cjs first: the page shares its styles and trait picker.
const fs=require('node:fs'),path=require('node:path');
const {createHash}=require('node:crypto');
const {Address}=require('@ton/core');
const root=path.resolve(__dirname,'..'),dir=path.join(root,'docs/diffusion');
const {build}=require('../diffusion/contract/build.cjs');
const {compileTolk}=require('../turbo/vm.cjs');
(async()=>{
  const b=await build(path.join(root,'diffusion/model/scd3.bin'),new Address(0,Buffer.alloc(32,1)));
  const parts=b.uploads.map(cell=>cell.toBoc()),bytes=Buffer.concat(parts);
  let at=0;
  const {code:launcher}=await compileTolk(fs.readFileSync(path.join(__dirname,'Launcher.tolk'),'utf8'));
  const template={launcher:launcher.toBoc().toString('base64'),count:parts.length,steps:b.cal.cuts.length,price:String(b.price),model:b.cal.sha256,
    sha256:createHash('sha256').update(bytes).digest('hex'),
    code:b.init.code.toBoc().toString('base64'),data:b.init.data.toBoc().toString('base64'),
    offsets:[0,...parts.map(p=>at+=p.length)]};
  fs.mkdirSync(dir,{recursive:true});
  fs.writeFileSync(path.join(dir,'testnet-model.boc'),bytes);
  fs.writeFileSync(path.join(dir,'testnet.json'),JSON.stringify(template)+'\n');
  const {metafile}=require('esbuild').buildSync({metafile:true,absWorkingDir:root,entryPoints:['web/testnet.mjs'],
    outfile:path.join(dir,'testnet.js'),bundle:true,format:'esm',platform:'browser',minify:true,
    inject:[path.join(__dirname,'buffer.mjs')],legalComments:'none'});
  const used=new Set(Object.keys(metafile.inputs).map(f=>f.match(/^node_modules\/((?:@[^/]+\/)?[^/]+)/)?.[1]).filter(Boolean));
  fs.writeFileSync(path.join(dir,'testnet-licenses.txt'),[...used].sort().map(name=>{
    const base=path.join(root,'node_modules',name),file=fs.readdirSync(base).find(n=>/^licen[sc]e(\.\w+)?$/i.test(n));
    if(!file)throw Error('Missing license for '+name);
    return name+'\n'+fs.readFileSync(path.join(base,file),'utf8').trim().replace(/[ \t]+$/gm,'');
  }).join('\n\n')+'\n');
  const v=createHash('sha256').update(fs.readFileSync(path.join(dir,'testnet.js'))).update(JSON.stringify(template))
    .update(fs.readFileSync(path.join(__dirname,'testnet.css')))
    .update(fs.readFileSync(path.join(dir,'style.css'))).update(fs.readFileSync(path.join(dir,'traits.js'))).digest('hex').slice(0,8);
  fs.writeFileSync(path.join(dir,'testnet.css'),fs.readFileSync(path.join(__dirname,'testnet.css')));
  fs.writeFileSync(path.join(dir,'testnet.html'),fs.readFileSync(path.join(__dirname,'testnet.html'),'utf8').replaceAll('{v}',v));
  console.log('Testnet page ready',template.count,'pages,',bytes.length,'bytes, StateInit',template.code.length+template.data.length,'base64 chars');
})().catch(e=>{console.error(e.stack);process.exitCode=1;});
