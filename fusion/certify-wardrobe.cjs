// Recompute static lane bounds for a freshly exported SCF6 checkpoint.
const fs=require('node:fs'), assert=require('node:assert/strict');
const {load}=require('./model.cjs');
const {certify}=require('./kernel.cjs');
const src=process.argv[2];
assert(src?.endsWith('.bin'));
const m=load(src);
assert(m.wardrobe && m.meta.source===load().meta.sha256);
m.meta.certificate=m.layers.map(l=>certify(l));
fs.writeFileSync(src.replace(/\.bin$/,'.json'),JSON.stringify(m.meta,null,2)+'\n');
