// Invariants for measurements made with ephemeral W5 wallets. Addresses,
// seeds and exact per-order traces may change on a fresh Sandbox run.
const assert=require('node:assert/strict');
const {toNano}=require('@ton/core');
const {hash,render}=require('./model.cjs');
const {words,parse}=require('./words.cjs');
const {lexicon}=require('./lexicon.cjs');
const {config,chain}=require('../turbo/vm.cjs');
const {build}=require('./build.cjs');
const {batches}=require('./upload.cjs');
const hex=c=>c.hash().toString('hex');
const amount=v=>{assert.equal(typeof v,'string');return toNano(v);};
const total=values=>values.reduce((s,v)=>s+amount(v),0n);
const below=(v,limit)=>assert(Number.isSafeInteger(v)&&v>0&&v<limit,String(v)+' not below '+limit);
const cheap=v=>assert(amount(v)>0n&&amount(v)<toNano('0.01'));

async function reference(src) {
  const owner=(await (await chain()).treasury('owner')).address;
  const c=await build(owner,src);
  const m=c.model;
  assert(m.extra&&m.views&&(m.size===128||m.size===256&&m.spectrum)&&!m.meta.experimental);
  const {policy,calibration:probe,runtime}=m.meta;
  assert.equal(probe.config,hex(config));
  assert.equal(probe.steps,c.budget.steps);
  assert.equal(probe.trace.length,probe.steps);
  assert.equal(probe.trace.reduce((a,b)=>a+b),probe.gas);
  assert(probe.gas<policy.gas&&amount(policy.bound)<=amount(policy.price));
  assert.equal(runtime.cuts.length,probe.steps);
  assert(probe.paddedPeak<=957000);
  if(m.viewCodes===4) {
    const pages=new Set(probe.profiles.map(p=>p.labels[3]>>1));
    assert.deepEqual([...pages].sort(),[0,1,2]);
  }
  for(const l of m.layers.filter(l=>l.bank)) {
    const used=new Set(probe.profiles.map(p=>p.labels[l.route]));
    assert.deepEqual([...used].sort(),l.bank.map((_,j)=>j));
  }
  for(let j=0;j<probe.steps;j++) {
    const rows=probe.profiles.map(p=>p.trace[j]);
    assert.equal(probe.trace[j],Math.max(...rows));
    rows.forEach(v=>below(v,1000000));
  }
  const identity={model:m.meta.sha256,tariffs:hex(config),code:hex(c.init.code),
    itemCode:hex(c.item),ready:hex(c.ready)};
  return {m,identity,steps:probe.steps,pages:c.pages.length,
    signatures:batches(c.uploads).length+1,policy};
}

function checkIdentity(record,identity,fields) {
  for(const key of fields)assert.equal(record[key],identity[key],key+' mismatch');
}

function receipts(ref,{upload,burst,permissions,long,prompts}) {
  const {m,identity,steps,pages,signatures,policy}=ref;
  const price=amount(policy.price);
  const matches=v=>assert(amount(v)>=price&&amount(v)<price+toNano('0.001')&&amount(v)<toNano('1'));
  checkIdentity(upload,identity,Object.keys(identity));
  for(const a of [burst,permissions,long])checkIdentity(a,identity,['model','code']);
  const {deployment:d,mint:r,storage:t}=upload;
  assert.equal(d.pages,pages);
  assert.equal(d.signatures,signatures);
  below(d.largest,65536);
  below(d.peak,1000000);
  assert.equal(total([d.deployFees,d.uploadFees]),amount(d.fees));
  assert.equal(total([d.fees,d.funding]),amount(d.spent));
  assert(amount(d.funding)>toNano('1'));
  for(const pos of [upload.state,upload.after,upload.nft]) {
    below(pos.cells,65536);
    below(pos.bits,65536*1024);
  }
  assert.equal(r.wallet,'W5R1');
  assert.equal(r.price,policy.price);
  assert.equal(r.bound,policy.bound);
  assert.equal(r.transactions,steps+3);
  assert.equal(r.generatorSteps,steps);
  assert.equal(r.profile.length,steps);
  assert.equal(r.peak,Math.max(...r.profile));
  assert.equal(r.gas,r.profile.reduce((a,b)=>a+b));
  assert(r.gas<=policy.gas);
  for(const x of [...r.profile,r.itemRead,r.collectionRead])below(x,1000000);
  matches(r.spent);
  assert.equal(total([r.price,r.walletFees]),amount(r.spent));
  assert.equal(total([r.fees,r.collection,r.item]),amount(r.spent));
  assert(amount(r.collection)>0n&&amount(r.item)>amount(policy.item)-toNano('0.005'));
  assert.equal(r.size,m.size);
  assert.equal(r.format,m.spectrum?'JPEG':'WebP');
  assert.deepEqual(parse(r.text,true),r.labels);
  assert.equal(BigInt(r.seed)&4095n,0n);
  const file=render(m,r.labels,r.seed);
  assert.equal(r.imageBytes,file.length);
  assert.equal(r.sha256,hash(file).toString('hex'));
  assert(r.transport.bits<=65535*8&&r.depth<512&&r.transport.depth<512);
  assert(amount(t.payout)>0n&&amount(t.rent30)>0n&&amount(t.itemRent30)>0n);
  assert.equal(t.collectionDays,Number(toNano('1')*30n/amount(t.rent30)));
  assert.equal(t.itemDays,Number(amount(r.item)*30n/amount(t.itemRent30)));
  assert.equal(burst.capacity,8);
  assert.equal(burst.outputs.length,8);
  below(burst.peakCells,65536);
  below(burst.peakGas,1000000);
  assert(burst.peakCells>=burst.pendingCells&&burst.pendingCells>=upload.state.cells);
  assert.equal(total([burst.fees,burst.collection,burst.items]),amount(burst.paid));
  assert.equal(total(burst.outputs.map(q=>q.spent)),amount(burst.paid));
  cheap(burst.extraOrderFees);
  cheap(burst.earlyRetryFees);
  for(const [i,q] of burst.outputs.entries()) {
    assert.equal(q.i,i);
    assert.equal(q.tx,steps+3);
    assert.equal(Number(BigInt(q.seed)&4095n),i);
    matches(q.spent);
  }
  assert.equal(long.outputs.length,3);
  for(const q of long.outputs) {
    assert(q.bytes===112&&q.words<=18&&q.peak<1000000&&q.first<=q.peak&&q.gas<=policy.gas);
    matches(q.spent);
    assert(amount(q.fees)>0n&&amount(q.fees)<amount(q.spent));
  }
  assert(permissions.denied>=32&&permissions.refunded>=20);
  assert(permissions.transfer&&permissions.lateDelivery&&permissions.standalone);
  assert.equal(permissions.limit,3840);
  assert.equal(permissions.retryAt,1200);
  assert.equal(permissions.normal,policy.bound);
  assert(amount(permissions.raised)>price);
  assert.equal(prompts.lexicon,hex(lexicon()));
  assert.equal(prompts.wordCount,words.size);
  assert.equal(prompts.combinations,30720);
  assert.equal(prompts.accepted+prompts.rejected,prompts.checked);
  assert(prompts.checked>=34825&&prompts.rejected>=650);
  assert.equal(prompts.longest,112);
  assert(prompts.peak>=prompts.slowest.gas&&prompts.peak<260000);
  return file;
}
module.exports={reference,receipts,checkIdentity};
