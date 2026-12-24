// Standalone surprise draw. No web server, RPC, remote fonts or wallet.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {buildSync}=require('esbuild');
const {load,render,hash}=require('./model.cjs');
const {header}=require('./codec.cjs');
const {fonts}=require('../turbo/demo.cjs');
const at=(...parts)=>path.join(__dirname,...parts);
const read=file=>fs.readFileSync(at(file),'utf8');
const output=at('out','fusion.html');
function payload(src) {
  const file=src||at('wardrobe','model.bin');
  const m=load(file);
  assert(m.views && m.meta.policy);
  const receipt=src?JSON.parse(fs.readFileSync(path.join(path.dirname(src),'quote.json'),'utf8')):
    JSON.parse(read('wardrobe/upload.json')).mint;
  assert.equal(hash(render(m,receipt.labels,receipt.seed)).toString('hex'),receipt.sha256);
  assert.equal(receipt.price,m.meta.policy.price);
  return {weights:fs.readFileSync(file).toString('base64'),sha256:m.meta.sha256,
    header:m.spectrum?'':header(m.size).toString('base64'),receipt,trial:!!src&&!m.wardrobe};
}
function page(src) {
  const {css,licenses}=fonts();
  const code=buildSync({entryPoints:[at('demo/lab.cjs')],bundle:true,platform:'browser',
    legalComments:'none',charset:'utf8',target:'es2021',write:false}).outputFiles[0].text;
  const embedded=JSON.stringify(payload(src));
  assert(!/<\/script/i.test(embedded+code));
  const cat=read('../docs/assets/cat.svg');
  const lights=read('../docs/index.html').match(/<radialGradient id="globe"[\s\S]*?<\/symbol>/)[0];
  const lamps=[.055,.2,.345,.5,.655,.8,.945].map(x=>
    '<i class="lamp'+(x===.5?' center':'')+'" style="--x:'+x*100+'%;--y:'+4*x*(1-x)+'" aria-hidden="true">'+
    '<svg viewBox="0 0 50 88"><use href="#lantern"/></svg></i>').join('');
  return read('demo/lab.html')
    .replace('/*FONTS*/',()=>css)
    .replace('<!--LICENSES-->',()=>'<pre>'+licenses.replaceAll('&','&amp;').replaceAll('<','&lt;')+'</pre>')
    .replace('<!--CAT-->',()=>cat)
    .replace('<!--SILHOUETTE-->',()=>cat.match(/<path fill="#171e2d"[^>]+>/)[0].replace('#171e2d','#15254f'))
    .replace('<!--LIGHT-->',()=>lights)
    .replace('<!--LAMPS-->',()=>lamps)
    .replace('/*WALL*/',()=> 'data:image/svg+xml;base64,'+fs.readFileSync(at('../docs/assets/wall.svg')).toString('base64'))
    .replace('/*WEIGHTS*/',()=>embedded)
    .replace('/*SCRIPT*/',()=>code);
}
if(require.main===module){
  const src=process.argv.find(s=>s.endsWith('.bin'));
  const publish=process.argv.includes('--pages');
  assert(!publish||!src,'Only the tested model can be bundled for Pages');
  const target=publish?at('../docs/fusion.html'):src?at('tmp','lab-'+path.basename(path.dirname(src))+'.html'):output;
  const html=page(src);
  fs.mkdirSync(path.dirname(target),{recursive:true});
  fs.writeFileSync(target,html);
  console.log(target,Buffer.byteLength(html),'bytes');
}
module.exports={page,payload,output};
