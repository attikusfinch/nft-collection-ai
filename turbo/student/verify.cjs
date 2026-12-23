// Verify the exported TVM coefficients without relying on a CUDA installation.
// Pass --python=.../evaluation.bin to compare with the independently fitted model.
const fs=require('node:fs'),assert=require('node:assert/strict');
const {createHash}=require('node:crypto');
const {queue,themeId}=require('../weights.cjs');
const {model,render,display,oracle,table}=require('./model.cjs');
const {save,options}=require('../options.cjs');

function verify(python) {
  assert.equal(model.length,114688+960*6144);
  const hash=createHash('sha256'),pixelHash=createHash('sha256');
  const compare=python?fs.openSync(python,'r'):null;
  const expected=Buffer.alloc(16384);
  const seen=new Set();
  let tested=0,offset=0;
  if(python)assert.equal(fs.fstatSync(compare).size,3840*16384);
  for(const [o,row] of queue.entries()){
    const theme=themeId(o);
    for(const seed of row) {
      const png=oracle(theme,seed);
      hash.update(png);
      seen.add(createHash('sha256').update(png).digest('hex'));
      tested++;
    }
    for(const seed of [...row].sort((a,b)=>(a>>>15)-(b>>>15))) {
      const pixels=Buffer.from(render(theme,seed).map(display));
      pixelHash.update(pixels);
      if(python) {
        assert.equal(fs.readSync(compare,expected,0,16384,offset),16384);
        assert(expected.equals(pixels),'Export mismatch for '+theme+'/'+seed);
      }
      offset+=16384;
    }
  }
  if(python)fs.closeSync(compare);
  assert.equal(tested,3840);
  assert.equal(seen.size,tested);
  const result={tested,unique:seen.size,python:!!python,bytes:model.length,
    model:createHash('sha256').update(model).digest('hex'),
    quantiles:createHash('sha256').update(table).digest('hex'),
    sha256:hash.digest('hex'),pixels:pixelHash.digest('hex')};
  const fixtures=require('../fixtures.json');
  assert.equal(result.model,fixtures.studentModel);
  assert.equal(result.sha256,fixtures.studentPng);
  assert.equal(result.pixels,fixtures.studentPixels);
  // A smoke test must not overwrite an independent Python comparison.
  save(options([]),python?'verify':'verify-js',result);
  return result;
}
if(require.main===module)console.log(verify(process.argv.find(a=>a.startsWith('--python='))?.slice(9)));
module.exports={verify};
