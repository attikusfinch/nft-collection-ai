// Reproducible simulation of the public draw rule (not TVM's random source).
const assert=require('node:assert/strict');
const fs=require('node:fs');
const {deck,light,scenes}=require('./sandbox/catalog.cjs')();
const palette=require('./sandbox/palette.cjs');
let x=213838;function random(){x=(Math.imul(x,1664525)+1013904223)>>>0;return x/4294967296;}
const next=deck(random);
const ids=[];
for(let scene=0;scene<scenes.length;scene++){
  if(!scenes[scene])continue;
  const used=new Set(),slots=new Set(),colors=[0,0,0];
  for(let i=0;i<2000;i++){
    const {theme,seed}=next(scene);
    assert.equal(Math.floor(theme/3),scene);
    const key=theme*524288+seed,slot=theme*16+(seed>>15);
    assert(!used.has(key)&&!slots.has(slot));
    used.add(key);slots.add(slot);colors[theme%3]++;
    assert(Math.max(...colors)-Math.min(...colors)<=1);
    if(slots.size===48) slots.clear();
    ids.push([theme,seed,light(seed)]);
  }
}
const fixed=deck(random),all=new Uint8Array(524288);
for(let i=0;i<524288;i++){
  const {theme,seed}=fixed(6,1);
  assert.equal(theme,19);
  assert.equal(all[seed],0);all[seed]=1;
}
assert.equal(fixed(6,1),null);
const palettes=Array.from({length:63},(_,t)=>Math.floor(t/3)===5?null:Array.from({length:4},(_,l)=>Array.from(palette(t,l))));
fs.writeFileSync(__dirname+'/draws.json',JSON.stringify({ids,palettes}));
console.log(ids.length,'inputs, full 524288-seed deck verified');