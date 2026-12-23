// Keep the reader-facing table tied to the same signed transactions as
// results.json. Only replace the marked range in the local Turbo readme.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {fromNano,toNano}=require('@ton/core');
const {options,name}=require('./options.cjs');
const {cases}=require('./suite.cjs');
const {format}=require('./formats.cjs');
const number=v=>String(v).replace('.',',');
const group=v=>String(v).replace(/\B(?=(\d{3})+(?!\d))/g,' ');
function table(models){
  const lines=[
    '| Сборка | Файл | Списание, TON | Комиссии, TON | Газ генератора при покупке | Шаги | Транзакции |',
    '| --- | --- | ---: | ---: | ---: | ---: | ---: |'
  ];
  assert.equal(models.length,cases.length);
  for(const [i,args] of cases.entries()){
    const o=options(args),{id,sale:s}=models[i];
    assert.equal(name(o),id);
    assert.equal(s.format,format(o));
    assert.equal(fromNano(toNano(s.fees)+toNano(s.item)+toNano(s.collection)),s.spent);
    lines.push('| `'+args.join(' ')+'` | '+[s.format,number(s.spent),number(s.fees),group(s.gas),
      s.generatorSteps,s.transactions].join(' | ')+' |');
  }
  return lines.join('\n');
}
function write(models,check=false){
  const file=path.join(__dirname,'README.md');
  const first='<!-- START COSTS -->',last='<!-- END COSTS -->';
  const original=fs.readFileSync(file,'utf8').replaceAll('\r\n','\n');
  assert.equal(original.split(first).length,2);
  assert.equal(original.split(last).length,2);
  const start=original.indexOf(first)+first.length;
  const end=original.indexOf(last);
  assert(end>start);
  const text=original.slice(0,start)+'\n'+table(models)+'\n'+original.slice(end);
  if(check)assert(text===original,'Run node turbo/costs.cjs to refresh the table');
  else if(original!==text)fs.writeFileSync(file,text);
}
if(require.main===module)write(require('./results.json').models,process.argv.includes('--check'));
module.exports={table,write};
