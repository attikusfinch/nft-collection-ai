// Both the quote probe and the collection compile the same fee expression.
const assert=require('node:assert/strict');
const {toNano,fromNano}=require('@ton/core');
const {probe}=require('../turbo/vm.cjs');
const {jpegLayout}=require('./spectral.cjs');

function transport(model) {
  const wide=!model.spectrum&&model.size===128;
  let bytes=wide?49200:12336,cells=wide?522:129;
  if(model.spectrum) {
    const {header,end,K,blocks}=jpegLayout(model.spectrum);
    bytes=header.length+(blocks+10)*K+end.length;
    cells=(blocks===1024?9:3)*K+3;
  }
  // Surplus capacity covers the StateInit, envelope and all TEP-64 fields.
  // mint.cjs checks the actual outgoing message DAG against both limits.
  return {fileBytes:bytes,messageBits:bytes*8+18000,messageCells:cells+56};
}
const expression=`
fun costBound():coins {
    return ITEM_VALUE+calculateForwardFee(0,OUT_BITS,OUT_CELLS)+calculateGasFee(0,GAS_BUDGET)+
        (STEPS-1)*(calculateForwardFee(0,1024,2)+calculateGasFee(0,100));
}`;
function params(b) {
  return 'const GAS_BUDGET='+b.gas+'\nconst ITEM_VALUE='+b.item+'\nconst PRICE='+b.price+
    '\nconst OUT_BITS='+b.messageBits+'\nconst OUT_CELLS='+b.messageCells+'\n';
}
const fallback={gas:13400000,item:'0.03',price:'0.965'};
function pricing(model) {
  const {gas,item,price}=model.meta.policy||fallback;
  const budget={gas,item:toNano(item),price:toNano(price),...transport(model)};
  assert(Number.isSafeInteger(gas)&&gas>0&&gas<=14100000);
  assert(budget.item>=toNano('0.03') && budget.price<toNano('0.999') && budget.price>budget.item);
  return budget;
}
async function quote(model, trace, item) {
  // Probe measurements exclude handling the order envelope, parsing,
  // persisting a concurrent order, issuance and sending continuations.
  const steps=trace.length;
  const gas=Math.ceil((trace.reduce((a,b)=>a+b,0)+steps*16700+260000+46000)/25000)*25000;
  // Wide lossless images cost more to store. Leave over a year of item
  // rent on the pinned network after issuance. This reserve is not a fee.
  const deposit=item??(model.size===256||!model.spectrum && model.size===128?'0.045':'0.03');
  const b={gas,item:toNano(deposit),price:0n,...transport(model)};
  assert(b.item>=toNano('0.03'));
  const src='import "@stdlib/gas-payments"\nconst STEPS='+steps+'\n'+params(b)+expression+`
get fun amount():int{return costBound();}
fun onInternalMessage(){}
`;
  const {run}=await probe(src);
  const bound=(await run('amount',[])).reader.readBigNumber();
  const price=(bound/1000000n+1n)*1000000n;
  assert(price<toNano('0.999'),'above spending target: '+fromNano(price));
  return {gas,item:fromNano(b.item),price:fromNano(price),bound:fromNano(bound)};
}
module.exports={expression,pricing,transport,params,quote};
