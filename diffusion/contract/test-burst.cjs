'use strict';
const assert=require('node:assert/strict');
const {Dictionary}=require('@ton/core');
const {catalog}=require('../../fusion/words.cjs');
const {context,build,initial,check,gas,out,verify,tag,mint,address,buyer,normal,coin,dump,fail}=require('./sandbox.cjs');
function nearlySold(b) {
  // 3,832 different sets spread across all 128 bitmap words. The stride
  // is coprime to 30,720. Leave slots 0..7 for the last eight buyers.
  const bits=Array(128).fill(0n);
  let count=0;
  for(let n=0;count<3832;n++) {
    const k=(7919*n)%30720;
    if(k<8)continue;
    bits[Math.floor(k/240)]|=1n<<BigInt(k%240);count++;
  }
  const taken=Dictionary.empty(Dictionary.Keys.Uint(7),Dictionary.Values.BigUint(240));
  bits.forEach((v,i)=>{assert(v>0n);taken.set(i,v);});
  return initial(b.cfg,b.pages,0n,b.price,{next:count,taken});
}
async function burst(b) {
  const c=await context(b,{data:nearlySold(b)});
  const rows=[];
  const vocab=catalog(true);
  for(let k=0;k<8;k++) {
    const labels=[0,0,0,0,k>>1,k%2],text=vocab.describe(labels,'en');
    const who=address(10+k);
    assert.deepEqual(vocab.parse(text,true),labels);
    const tx=check(await c.send(mint(b.price,text),b.price,who));
    assert(out(tx).info.dest.equals(c.to));
    rows.push({who,labels,msg:out(tx),gas:[gas(tx)]});
  }
  assert.deepEqual(await c.supply(),[3832,3840,3840,8]);
  const ninth=check(await c.send(mint(b.price),b.price));
  assert(out(ninth).info.dest.equals(buyer)&&out(ninth).info.value.coins>b.price-coin('0.01'));
  const reserved=await c.amount('get_reserve');
  check(await c.send(tag('WITH').endCell(),normal,b.owner));
  assert.equal(await c.balance(),reserved);
  const sizes=[await c.cells()];
  for(let j=0;j<b.cal.cuts.length+2;j++) {
    for(const row of j%2?rows:[...rows].reverse()){
      const tx=check(await c.one(row.msg));
      row.gas.push(gas(tx));
      row.msg=out(tx);
      assert.equal(!!row.msg,j<b.cal.cuts.length+1);
    }
    sizes.push(await c.cells());
    if(j%5===0)console.log('wave',j+1,sizes.at(-1),Date.now());
  }
  assert.deepEqual(await c.supply(),[3840,3840,3840,0]);
  const refused=check(await c.send(mint(b.price),b.price));
  assert(out(refused).info.dest.equals(buyer));
  const result={sizes,peak:Math.max(...sizes),gas:Math.max(...rows.flatMap(r=>r.gas)),reserved,verified:[]};
  assert(result.peak<=b.cells);
  result.extra=b.cal.gas.map((g,k)=>Math.max(...rows.map(r=>r.gas[k+1]))-g);
  result.extra.forEach((v,k)=>assert(v<=(k===result.extra.length-1?60000:24000),'segment budget '+k));
  for(const [k,row] of rows.entries()) {
    const item=await verify(c,3832+k,row.who);
    assert.deepEqual(item.labels,row.labels);
    result.verified.push(item.traits);
  }
  console.log('verified',result.verified.length,'cells',result.peak,'gas',result.gas);
  dump('burst',result);
}
if(require.main===module)build(process.argv[2]).then(burst).catch(fail);
module.exports={burst};
