// Recheck the baseline quality measurements without assuming that the
// separate, exhaustive 3,840-wallet simulation has already been run.
const path=require('node:path');
const {load}=require('./model.cjs');
const {quality}=require('./evidence.cjs');
const faces=require('./face-evidence.cjs');
const result=require('./benchmarks/base.json');
const m=load();
quality(m,load(path.join(__dirname,'benchmarks','preview64.bin')),result);
faces.verifyPortraits(m,result.portraits);
faces.brief(m,result.portraits,path.join(__dirname,'examples'),false);
console.log('SCF5 baseline and eye alignment checks passed');
