const {catalog}=require('./words.cjs');
const {beginCell,Dictionary}=require('@ton/core');
const assert=require('node:assert/strict');
function lexicon(wardrobe=false) {
  const {words}=catalog(wardrobe);
  const d=Dictionary.empty(Dictionary.Keys.BigUint(256),Dictionary.Values.Uint(6));
  for(const [w,id] of words) {
    const value=Buffer.from(w);
    assert(value.length>0 && value.length<=32 && !value.includes(0));
    d.set(BigInt('0x'+value.toString('hex')),id);
  }
  return beginCell().storeDictDirect(d).endCell();
}
module.exports={lexicon};
