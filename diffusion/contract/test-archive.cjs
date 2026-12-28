'use strict';
// State fixture for the last two receipt groups. It exercises only the
// ledger operations, so omitted weight pages cannot affect the result.
const assert=require('node:assert/strict');
const {beginCell,Dictionary}=require('@ton/core');
const {context,build,check,gas,out,tag,ops,buyer,address,tariff,coin,dump,fail}=require('./sandbox.cjs');

const groupCodec={
  serialize(group,builder){builder.storeSlice(group.beginParse());},
  parse(slice){return slice.asCell();}
};
function archiveState(b,now) {
  const groups=Dictionary.empty(Dictionary.Keys.Uint(10),groupCodec);
  const proof=i=>beginCell().storeAddress(buyer).storeUint(i,256).endCell();
  for(let i=0;i<958;i++){
    const g=beginCell().storeBit(1).storeSlice(proof(4*i).beginParse());
    for(let k=1;k<4;k++)g.storeMaybeRef(proof(4*i+k));
    groups.set(i,g.endCell());
  }
  const ledger=beginCell().storeBit(0).storeBit(0).storeDict(groups).endCell();
  const orders=Dictionary.empty(Dictionary.Keys.Uint(12),Dictionary.Values.Cell());
  const credit=coin('0.01');
  for(let j=0;j<8;j++){
    const i=3832+j;
    orders.set(i,beginCell().storeAddress(address(30+j)).storeUint(j,18).storeUint(i,64)
      .storeUint(now-604800,32).storeUint(now-604800,32).storeUint(b.cal.cuts.length,16)
      .storeCoins(credit).storeRef(beginCell().storeUint(i,12).endCell()).endCell());
  }
  return beginCell().storeUint(0,16).storeUint(0,256).storeUint(3840,12).storeUint(0,12)
    .storeUint(8,4).storeCoins(b.price).storeCoins(8n*credit).storeAddress(null)
    .storeRef(b.cfg).storeBit(0).storeDict(orders).storeRef(ledger).endCell();
}
async function archive(b){
  const c=await context(b,{deploy:false});
  await c.install(archiveState(b,c.bc.now));
  const result={expiry:[],ack:[],groups:960};
  for(let j=7;j>=0;j--){
    const tx=check(await c.send(tag('EXPR').storeUint(3832+j,12).endCell()));
    assert(out(tx).info.dest.equals(address(30+j)));
    result.expiry.push(gas(tx));
  }
  assert.deepEqual(await c.supply(),[0,3840,3840,0]);
  c.bc.setConfig(tariff(30));
  const ack=async i=>{
    const from=(await c.get('get_nft_address_by_index',[i])).readAddress();
    const body=beginCell().storeUint(ops.ACK,32).storeUint(i,64).storeUint(i,64).endCell();
    const tx=check(await c.send(body,coin('0.002'),from,{bounce:false}));
    result.ack.push(gas(tx));
  };
  let n=0;
  for(const j of [1,4,0,7,3,2,6,5]){
    const i=3832+j;
    await ack(i);await ack(i);
    assert.deepEqual(await c.supply(),[++n,3840,3840,0]);
  }
  assert(Math.max(...result.expiry)<=35000);
  console.log('960 receipt groups, max expiry and ACK gas',Math.max(...result.expiry),Math.max(...result.ack));
  dump('archive',result);
}
if(require.main===module)build(process.argv[2]).then(archive).catch(fail);
module.exports={archive};
