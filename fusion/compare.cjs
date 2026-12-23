// Build a portable side-by-side viewer. Every thumbnail on the right is
// a complete getter or W5 image. No inference or network access in this UI.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {load,hash}=require('./model.cjs');
const {verifyStages}=require('./face-evidence.cjs');
const ref=require('./benchmarks/faces.json');
const previous=require('./benchmarks/development.json');
const at=(...parts)=>path.join(__dirname,...parts);
const json=file=>JSON.parse(fs.readFileSync(file,'utf8'));
const output=at('out','faces.html');
function file(src,digest) {
  const data=fs.readFileSync(src);
  assert.equal(hash(data).toString('hex'),digest);
  const type={'.webp':'webp','.jpg':'jpeg','.png':'png'}[path.extname(src)];
  assert(type);
  return 'data:image/'+type+';base64,'+data.toString('base64');
}
function content(src) {
  const model=load(src);
  const dev=src&&path.basename(path.dirname(src));
  const root=src?at('tmp','stages',model.meta.sha256):at('examples');
  const {stages,seen}=src?{stages:json(path.join(root,'replay.json')),
    seen:json(at('tmp','eval',dev+'-model','face-seen.json'))}:json(at('benchmarks','base.json')).portraits;
  verifyStages(model,stages);
  assert.equal(seen.model,stages.model);
  assert.equal(seen.floatSHA256,stages.source);
  assert.equal(seen.firstSeed,833000000);
  const get=panel=>{
    assert.equal(panel.count,672);
    return panel.noseOffset.mean;
  };
  const before=previous.map((record,i)=>{
    assert.equal(record.model,ref.panels[i].sha256);
    assert.equal(record.detectorData,seen.detectorData);
    return get(record.front);
  });
  const images=rows=>rows.map(v=>({
    text:v.text,seed:v.seed,filename:v.tvmFile,mae:v.mae,
    float:file(path.join(root,v.floatFile),v.floatHash),
    tvm:file(path.join(root,v.tvmFile),v.tvmHash)
  }));
  return {pairs:images(stages.getter),orders:images(stages.wallet),size:stages.side,
    before,fp:get(seen.original.front),now:get(seen.network.front),
    sheet:file(at('benchmarks','faces.png'),ref.pngSHA256),
    panels:ref.panels.map(({region})=>region)};
}
function page(src) {
  const embedded=JSON.stringify(content(src));
  assert(!/<\/script/i.test(embedded));
  return fs.readFileSync(at('demo','compare.html'),'utf8').replace('/*COMPARISON*/',()=>embedded);
}
if(require.main===module) {
  const src=process.argv.find(v=>v.endsWith('.bin'));
  const dest=src?at('tmp','stages-'+path.basename(path.dirname(src))+'.html'):output;
  fs.mkdirSync(path.dirname(dest),{recursive:true});
  const html=page(src);
  if(process.argv.includes('--verify'))assert.equal(fs.readFileSync(dest,'utf8'),html);
  else fs.writeFileSync(dest,html);
  console.log(dest, Buffer.byteLength(html),'bytes');
}
module.exports={page,content,output};
