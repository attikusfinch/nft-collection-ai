// Generate a single offline lab page. It contains the five trained networks,
// the original palettes, local fonts and a small subset of the signed W5 report.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {deflateSync,inflateSync}=require('node:zlib');
const {createHash}=require('node:crypto');
const {buildSync}=require('esbuild');
const {queue,banks}=require('./weights.cjs');
const fixtures=require('./fixtures.json');
const at=(...parts)=>path.join(__dirname,...parts);
const read=file=>fs.readFileSync(at(file));
const text=file=>read(file).toString('utf8');
const profiles=[
  ['Prism','open-free','PNG'],
  ['Compact','student-webp','WebP'],
  ['Delta','student-delta','WebP'],
  ['JPEG','student-jpeg','JPEG'],
  ['JPEG32','student-jpeg32','JPEG']
];
const {alphabet}=require('./demo/core.cjs');
function encode85(bytes){
  const out=Buffer.alloc(5*Math.ceil(bytes.length/4));
  let at=0;
  for(let i=0;i<bytes.length;i+=4){
    let w=bytes[i]*16777216+((bytes[i+1]<<16)|(bytes[i+2]<<8)|bytes[i+3]);
    for(let k=4;k>=0;k--){
      out[at+k]=alphabet.charCodeAt(w%85);
      w=Math.floor(w/85);
    }
    at+=5;
  }
  return [bytes.length,out.toString('ascii')];
}
function payload(){
  require('./edition.cjs').verifyInputs();
  const compressed=bytes=>encode85(deflateSync(bytes,{level:9}));
  function network(dir,key,packed){
    const bytes=read(dir+'/'+dir+'.bin');
    const raw=packed?inflateSync(bytes):bytes;
    const hash=createHash('sha256').update(raw).digest('hex');
    assert.equal(hash,fixtures[key]);
    if(dir==='delta'||dir==='jpeg32')return encode85(bytes);
    const [offset,count,stride]=dir==='jpeg'?[4,960,7*384]:[114688,960*1024,6];
    const copy=Buffer.from(raw);
    let at=offset;
    for(let i=0;i<stride;i++)for(let n=0;n<count;n++)copy[at++]=raw[offset+i+n*stride];
    return compressed(copy);
  }
  const colors=Buffer.from(require('../prism/palettes.json').filter(row=>row?.length===3072).flat());
  assert.equal(colors.length,60*3072);
  for(let i=colors.length-1;i>=3;i--)colors[i]-=colors[i-3];
  return [
    ...banks.map(bank=>compressed(bank.bytes)),
    network('student','studentModel',false),network('delta','deltaModel',true),
    network('jpeg','jpegModel',true),compressed(colors),network('jpeg32','jpeg32Model',true)
  ];
}

function fonts(){
  let css='',licenses='';
  for(const [face,weight] of [['nunito','200 1000'],['dela-gothic-one','400'],['caveat','400 700']]){
    for(const lang of ['latin','cyrillic']){
      const data=read('../docs/assets/'+face+'-'+lang+'.woff2').toString('base64');
      const range=lang==='latin'?'U+0000-024F,U+2000-206F,U+20AC,U+2190-21FF':'U+0400-052F,U+2116,U+2DE0-2DFF,U+A640-A69F';
      css+='@font-face{font-family:'+face+';font-weight:'+weight+';font-display:swap;unicode-range:'+range+
        ';src:url(data:font/woff2;base64,'+data+') format("woff2")}\n';
    }
    licenses+=text('../docs/assets/'+face+'-LICENSE.txt')+'\n';
  }
  return {css,licenses};
}
function records(local){
  const report=local?null:JSON.parse(text('results.json'));
  if(report)assert.equal(report.config,fixtures.configRoot);
  return profiles.map(([name,id,format])=>{
    const sale=local?JSON.parse(text('tmp/'+id+'-upload.json')).mint:
      report.models.find(x=>x.id===id).sale;
    const {spent,fees,item,collection,generatorSteps,theme,seed,gas}=sale;
    assert(Number(spent)<1&&Number(fees)>0&&Math.abs(Number(spent)-fees-item-collection)<1e-9);
    return {name,format,spent,fees,item,collection,generatorSteps,theme,seed,gas};
  });
}
function page(local=false){
  const {css,licenses}=fonts();
  const code=buildSync({entryPoints:[at('demo/show.cjs')],bundle:true,platform:'browser',
    minify:false,legalComments:'none',charset:'utf8',target:'es2021',write:false}).outputFiles[0].text;
  const embedded=JSON.stringify({queue,sales:records(local),models:payload()});
  assert(!/<\/script/i.test(embedded+code));
  return text('demo/view.html')
    .replace('/*FONTS*/',()=>css)
    .replace('<!--LICENSES-->',()=>'<pre>'+licenses.replaceAll('&','&amp;').replaceAll('<','&lt;')+'</pre>')
    .replace('<!--CAT-->',()=>text('../docs/assets/cat.svg'))
    .replace('/*DATA*/',()=>embedded)
    .replace('/*SCRIPT*/',()=>code);
}
const output=at('out','studio-cats.html');
if(require.main===module){
  fs.mkdirSync(at('out'),{recursive:true});
  const file=page(process.argv.includes('--local'));
  fs.writeFileSync(output,file);
  console.log(output,Buffer.byteLength(file),'bytes');
}
module.exports={page,output,payload,records,encode85,fonts};
