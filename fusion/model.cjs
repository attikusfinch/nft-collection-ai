const fs = require('node:fs'), path = require('node:path');
const assert = require('node:assert/strict');
const {createHash} = require('node:crypto');
const {inflateSync} = require('node:zlib');
const {readModel, infer, quantiles} = require('./infer.cjs');
const {encode} = require('./codec.cjs');
const {jpeg}=require('./spectral.cjs');
const hash = bytes => createHash('sha256').update(bytes).digest();
function load(src=path.join(__dirname, 'model.bin')) {
  const raw = inflateSync(fs.readFileSync(src), {maxOutputLength: 8*1024*1024});
  const meta = JSON.parse(fs.readFileSync(src.replace(/\.bin$/,'.json')));
  assert.equal(hash(raw).toString('hex'), meta.sha256, 'Unexpected model');
  return {...readModel(raw), raw, meta};
}
function noise(model, seed) {
  const bytes = Buffer.alloc(8);
  bytes.writeBigUInt64BE(BigInt(seed));
  return quantiles(model, hash(bytes));
}
const fileOf = (model, data) => model.spectrum ? Buffer.from(jpeg(data,model.spectrum)) : encode(data);
const render = (model, y, seed) => fileOf(model,infer(model, y, noise(model, seed)));
if (require.main === module) {
  const src = process.argv[2] || path.join(__dirname,'model.bin');
  const model = load(src);
  const dir = path.join(__dirname,'tmp','fixtures');
  fs.mkdirSync(dir,{recursive:true});
  const f = JSON.parse(fs.readFileSync(src.replace(/\.bin$/,'.fixture.json')));
  const expected = fs.readFileSync(src.replace(/\.bin$/,model.spectrum?'.fixture.dct':'.fixture.rgb'));
  const rgb = Buffer.concat(f.y.map((y, i) => infer(model, y, f.noise[i])));
  assert.equal(hash(rgb).toString('hex'), hash(expected).toString('hex'));
  for (const i of [0,1,63]) {
    const n = model.spectrum?model.layers.at(-1).rows*(model.size/8)**2:3*model.size**2;
    fs.writeFileSync(path.join(dir, 'fixture-'+i+(model.spectrum?'.jpg':'.webp')), fileOf(model,rgb.subarray(n*i, n*(i+1))));
  }
  console.log(f.y.length, 'integer images exactly match Python', hash(rgb).toString('hex'));
}
module.exports = {load, hash, noise, render, fileOf};
