// The portable proof helper reads only from stdin. The supplied data is
// generated from the pinned model, the original palette and the JS decoder.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {spawnSync}=require('node:child_process');
const {createHash}=require('node:crypto');
const {raw,model,render,oracle,table,palettes,pose}=require('./model.cjs');
const {queue,themeId}=require('../weights.cjs');
const {light,verifyInputs}=require('../edition.cjs');
const fixtures=require('../fixtures.json');

const tmp=path.join(__dirname,'../tmp');
function signature(pixels,theme,seed){
  let value=0n;
  const lut=palettes[theme],start=768*light(seed);
  for(let y=0;y<8;y++)for(let x=0;x<8;x++){
    const at=(16*y+4+x%4)*128+(16*x+4+y%4);
    const i=start+3*pixels[at];
    const rgb=(lut[i]<<16)|(lut[i+1]<<8)|lut[i+2];
    value=BigInt.asUintN(64,(value^BigInt(rgb))*1099511628211n);
  }
  return value;
}
function census(){
  const exe=path.join(tmp,'delta-bounds'+(process.platform==='win32'?'.exe':''));
  const compiler=process.env.CXX||'g++';
  const r=spawnSync(compiler,['-std=c++17','-O3',path.join(__dirname,'bounds.cpp'),'-o',exe],{stdio:'inherit'});
  if(r.error)throw r.error;
  assert.equal(r.status,0);
  const samples=Buffer.alloc(960*7*10),colors=[];
  let pos=0;
  for(let o=0;o<60;o++){
    const theme=themeId(o);
    colors.push(Buffer.from(palettes[theme]));
    for(let slot=0;slot<16;slot++){
      const base=slot<<15;
      const seeds=queue[o].filter(s=>s>>>15===slot);
      assert.equal(seeds.length,4);
      for(const seed of [base,base+1,base+32767,...seeds]){
        samples.writeUInt16LE(seed&32767,pos);
        samples.writeBigUInt64LE(signature(render(theme,seed),theme,seed),pos+2);
        pos+=10;
      }
    }
  }
  assert.equal(pos,samples.length);
  const audit=spawnSync(exe,[],{input:Buffer.concat([raw,table,...colors,samples])});
  if(audit.error)throw audit.error;
  assert.equal(audit.status,0,audit.stderr.toString().slice(0,500));
  const [uniqueRGB,lo,hi,maxWeightL1,bias]=audit.stdout.toString().trim().split(/\s+/).map(Number);
  assert.equal(uniqueRGB,60*524288);
  assert.equal(model.bias,bias);
  assert(lo>=-bias&&hi+bias<255&&maxWeightL1<=380);
  return {uniqueRGB,checkedAgainstJS:pos/10,coordinates:64,residuals:uniqueRGB*256,
    range:[lo,hi],indices:[lo+bias,hi+bias],maxWeightL1};
}
function verify(python){
  verifyInputs();
  const stats=[],files=createHash('sha256'),frames=createHash('sha256');
  const compare=python?fs.openSync(python,'r'):null;
  const expected=Buffer.alloc(16384);
  if(python)assert.equal(fs.fstatSync(compare).size,3840*16384);
  let count=0,min=Infinity,max=0,total=0;
  for(let o=0;o<60;o++){
    const theme=themeId(o);
    for(let slot=0;slot<16;slot++)pose(o*16+slot,stats);
    for(const seed of queue[o]){
      const encoded=oracle(theme,seed);
      files.update(encoded);
      min=Math.min(min,encoded.length);
      max=Math.max(max,encoded.length);
      total+=encoded.length;
    }
    for(const seed of [...queue[o]].sort((a,b)=>(a>>>15)-(b>>>15))){
      const pixels=Buffer.from(render(theme,seed));
      frames.update(pixels);
      if(python){
        assert.equal(fs.readSync(compare,expected,0,16384,count*16384),16384);
        assert(expected.equals(pixels),'Delta export mismatch '+theme+'/'+seed);
      }
      count++;
    }
  }
  if(python)fs.closeSync(compare);
  const result={count,python:!!python,model:fixtures.deltaModel,
    sha256:files.digest('hex'),pixels:frames.digest('hex'),
    bytes:{min,max,mean:Math.round(total/count),bound:Math.max(...stats.map(r=>r.bound))},
    maxCells:Math.max(...stats.map(r=>r.cellCount))};
  assert.equal(result.count,3840);
  assert.equal(result.sha256,fixtures.deltaWebp);
  assert.equal(result.pixels,fixtures.deltaPixels);
  return result;
}
if(require.main===module){
  fs.mkdirSync(tmp,{recursive:true});
  const full=process.argv.includes('--census');
  const py=process.argv.find(x=>x.startsWith('--python='))?.slice(9);
  const result=verify(py);
  if(full)result.census=census();
  fs.writeFileSync(path.join(tmp,full?'delta-quality.json':'delta-verify.json'),JSON.stringify(result,null,2)+'\n');
  console.log(result);
}
module.exports={verify,census};
