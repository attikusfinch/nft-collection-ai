// Signed W5 mint traces have exactly one successor for every message
// except the final acknowledgement. For long local tests, deliver directly
// through Sandbox SmartContract.receiveMessage, the same executor used by
// MessageQueueManager. This avoids decoding the immutable model in JS on
// every hop just to check if an account is in the masterchain.
const assert=require('node:assert/strict');
const {Cell,loadMessage}=require('@ton/core');
const {check}=require('../turbo/mint.cjs');

async function line(bc,message) {
  const transactions=[];
  let m=message instanceof Cell?loadMessage(message.beginParse()):message;
  while(m) {
    assert(transactions.length<64 && m.info.type!=='external-out');
    const dest=m.info.dest;
    assert.equal(dest.workChain,0);
    bc.increaseLt();
    const tx=await (await bc.getContract(dest)).receiveMessage(m);
    check([tx]);
    assert(tx.outMessages.size<=1);
    transactions.push(tx);
    m=tx.outMessages.get(0);
  }
  return transactions;
}

// Run one identical signed envelope from an identical snapshot twice and
// require all serialized transactions AND final account states to match.
async function compare(ctx,body,envelope) {
  const {user,addr,price,bc}=ctx;
  const snap=bc.snapshot();
  const signed=envelope??user.transfer([{to:addr,value:price,body}]);
  const states=()=>bc.snapshot().contracts.map(a=>[
    a.address.toRawString(),a.account.lastTransactionLt,a.account.lastTransactionHash,
    a.account.account.storage.balance.coins,a.account.account.storage.state.state.data.hash().toString('hex')
  ]).sort((a,b)=>a[0].localeCompare(b[0]));
  const standard=(await bc.sendMessage(signed)).transactions;
  check(standard);
  const after=states(),end=bc.lt;
  await bc.loadFrom(snap);
  const actual=await line(bc,signed);
  assert.equal(end,bc.lt);
  assert.deepEqual(states(),after);
  assert.equal(actual.length,standard.length);
  for(const [i,tx] of actual.entries()) assert(tx.raw.equals(standard[i].raw),'message '+i);
  console.log('all',actual.length,'transactions and final account states equal standard Sandbox queue');
  return actual;
}
if(require.main===module) {
  const {setup,mintBody}=require('./mint.cjs');
  setup(process.argv[2]).then(async ctx=>{
    try { await compare(ctx,mintBody('black kitten headphones beach left')); }
    finally {ctx.user.dispose();}
  }).catch(e=>{console.error(e.stack.slice(0,1500));process.exitCode=1;});
}
module.exports={line,compare};
