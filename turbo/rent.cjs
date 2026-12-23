// A separate tariff check for the measured Sandbox storage transactions.
// Charge cells and bits of each actual NFT, since compressed images do not
// all occupy the same number of cells. Config 18 is pinned in vm.cjs.
const {configParse18,loadConfigParamsAsSlice}=require('@ton/ton');
const {toNano}=require('@ton/core');
const assert=require('node:assert/strict');
const {config}=require('./vm.cjs');
const rates=configParse18(loadConfigParamsAsSlice(config.toBoc().toString('base64')).get(18));
const price=rates.at(-1);
assert(price.utime_since<=1797639788);
assert.equal(price.bit_price_ps,0n,'Re-measure bit charges on the updated configuration');
function rent({cells,bits},days){
  assert(Number.isSafeInteger(cells)&&cells>0&&Number.isSafeInteger(bits)&&bits>0);
  assert(Number.isSafeInteger(days)&&days>0);
  const rate=BigInt(cells)*price.cell_price_ps+BigInt(bits)*price.bit_price_ps;
  return (rate*BigInt(days*86400)+65535n)>>16n;
}
function verify(w,years){
  // The first issued theme adds one draw leaf to the ready dictionary.
  const collection={...w.state,cells:w.state.cells+1};
  assert.equal(toNano(w.rent30),rent(collection,30));
  assert.equal(toNano(w.itemRent30),rent(w.itemState,30));
  const state=years.itemState??w.itemState;
  for(const [name,used,total] of [['collection',collection,years.collectionRent],['item',state,years.itemRent]]){
    const records=years.funding.filter(x=>x.dest===name);
    if(name==='item')records.push(...years.transfers);
    let start=0,cost=0n;
    for(const row of records.sort((a,b)=>a.day-b.day)){
      const fee=rent(used,row.day-start);
      assert.equal(toNano(row.rent),fee,years.variant+' '+name+' day '+row.day);
      start=row.day;cost+=fee;
    }
    assert.equal(start,years.days);
    assert.equal(cost,toNano(total));
  }
}
module.exports={verify,rent};
