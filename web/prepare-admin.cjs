// Build owner-independent templates. Only the connected wallet supplies an owner at runtime.
const {Address,beginCell}=require('@ton/core');
const path=require('node:path'),fs=require('node:fs');
const {execFileSync}=require('node:child_process');
const root=path.join(__dirname,'..');
async function prepare(admin){
  execFileSync(process.execPath,[path.join(root,'prism/build.cjs'),'--admin'],{stdio:'inherit'});
  const dir=path.join(root,'prism/admin-build');
  const cwd=process.cwd();
  try{
    process.chdir(dir);
    const {build}=require('../prism/admin-build/model.cjs');
    const {price}=require('../prism/admin-build/collection.cjs');
    const {collection}=require('../prism/admin-build/variety.cjs');
    const g=await build(admin);
    const c=await collection(admin,g.address,price,{
      name:'Studio Cats',image:'https://attikusfinch.github.io/nft-collection-ai/cats/20-2.png',
      description:'128 × 128 kitten portraits by Catoclizm on TON.'
    });
    return {g,c};
  }finally{process.chdir(cwd)}
}
module.exports={prepare};
if(require.main===module){
  prepare(new Address(0,Buffer.alloc(32,1))).then(async ({g,c})=>{
    const dir=path.join(root,'docs/admin-data');
    fs.mkdirSync(dir,{recursive:true});
    const {uploads}=g;
    const boc=cell=>cell.toBoc().toString('base64');
    const joined=await require('@ton/tolk-js').runTolkCompiler({entrypointFileName:'JoinPage.tolk',
      fsReadCallback:name=>fs.readFileSync(path.join(__dirname,name),'utf8')});
    if(joined.status!=='ok')throw Error(joined.message);
    const plan={count:uploads.length,generator:boc(g.init.code),collection:boc(c.code),joinCode:joined.codeBoc64,
      uncappedCode:fs.readFileSync(path.join(__dirname,'collection-f79a9ea.boc')).toString('base64'),
      previousMetadata:fs.readFileSync(path.join(__dirname,'metadata-90b8456.boc')).toString('base64'),
      previousCode:fs.readFileSync(path.join(__dirname,'collection-90b8456.boc')).toString('base64'),
      prefix:boc(beginCell().storeBits(g.init.data.beginParse().loadBits(16+256+256)).endCell()),
      item:boc(c.data.refs[0]),fixed:boc(c.data.refs[1])};
    const parts=uploads.map(cell=>cell.toBoc());
    const bytes=Buffer.concat(parts);
    let start=0;
    plan.offsets=[0,...parts.map(part=>start+=part.length)];
    const id=require('node:crypto').createHash('sha256').update(bytes).digest('hex');
    plan.sha256=id;
    fs.writeFileSync(path.join(dir,'weights.boc'),bytes);
    fs.writeFileSync(path.join(dir,'plan.json'),JSON.stringify(plan)+'\n');
    const {metafile}=require('esbuild').buildSync({metafile:true,absWorkingDir:root,
      entryPoints:['web/init.mjs','web/browser-w5.mjs'],outdir:dir,outExtension:{'.js':'.mjs'},
      bundle:true,format:'esm',platform:'browser',minify:true,
      inject:[path.join(__dirname,'buffer.mjs')],legalComments:'eof'
    });
    const modules=new Set(Object.keys(metafile.inputs).map(file=>file.match(/^node_modules\/((?:@[^/]+\/)?[^/]+)/)?.[1]).filter(Boolean));
    const notices=[...modules].sort().map(name=>{
      const base=path.join(root,'node_modules',name);
      const file=fs.readdirSync(base).find(n=>/^licen[sc]e(\.\w+)?$/i.test(n));
      if(!file)throw Error('Missing license for '+name);
      return name+'\n'+fs.readFileSync(path.join(base,file),'utf8').trim().replace(/[ \t]+$/gm,'');
    });
    fs.writeFileSync(path.join(dir,'licenses.txt'),notices.join('\n\n')+'\n');
    console.log('Public templates and',uploads.length,'pages ready');
  }).catch(e=>{console.error(e.message);process.exitCode=1});
}
