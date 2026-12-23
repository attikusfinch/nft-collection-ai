// Check archived Sandbox orders without a key, transaction replay or
// training data. Full mode reconstructs every published image locally.
const assert=require('node:assert/strict');
const {createHash}=require('node:crypto');
const {toNano,fromNano}=require('@ton/core');
const {request}=require('./sellout.cjs');
const {render,hash}=require('./model.cjs');
const count=3840;
const money=['spent','fees','kept','reserve'];
const add=xs=>xs.reduce((sum,x)=>sum+x,0n);

function verifyOrders(model,edition,rows,{quick=false}={}) {
  const policy=model.meta.policy;
  assert.equal(edition.model,model.meta.sha256);
  assert.equal(edition.orders,count);
  assert.equal(rows.length,count);
  const prompts=new Set(),primary=new Set(),seeds=new Set(),files=new Set();
  const digest=createHash('sha256');
  const amounts=Object.fromEntries(money.map(name=>[name,[]]));
  let total=0,low=Infinity,high=0,peak=0,maxRead=0;
  for(const [i,row] of rows.entries()) {
    assert.equal(row.i,i);
    const seed=BigInt(row.seed);
    assert(seed>=0n&&seed<1n<<64n&&Number(seed&4095n)===i);
    const {y}=request(i,model);
    assert.deepEqual(row.y,y);
    prompts.add(String(y));
    primary.add(String(y.slice(0,4)));
    seeds.add(seed);
    assert.match(row.sha,/^[0-9a-f]{64}$/);
    files.add(row.sha);
    if(!quick||!i||i===count-1||i%337===0) {
      const file=render(model,y,seed);
      assert.equal(hash(file).toString('hex'),row.sha,'different image at #'+i);
      digest.update(file);
    }
    const [spent,fees,kept,reserve]=money.map(name=>{
      assert.match(row[name],/^[1-9]\d*$/);
      const value=BigInt(row[name]);
      amounts[name].push(value);
      return value;
    });
    assert.equal(spent,fees+kept+reserve);
    assert(spent>=toNano(policy.price)&&spent<toNano(policy.price)+toNano('0.001')&&spent<toNano('1'));
    assert(reserve>toNano(policy.item)-toNano('0.005'));
    assert(fees<toNano(policy.bound)-toNano(policy.item)+toNano('0.005'));
    assert([row.gas,row.peak,row.read].every(Number.isSafeInteger));
    assert(row.gas>=row.peak&&row.gas<=policy.gas);
    assert(row.peak>0&&row.peak<1000000&&row.read>0&&row.read<1000000);
    low=Math.min(low,row.gas);
    high=Math.max(high,row.gas);
    peak=Math.max(peak,row.peak);
    maxRead=Math.max(maxRead,row.read);
    total+=row.gas;
  }
  if(!quick)assert.equal(digest.digest('hex'),edition.sha256);
  assert.equal(prompts.size,count);
  assert.equal(primary.size,1280);
  assert.equal(seeds.size,count);
  assert.equal(files.size,count);
  const expected={conditions:prompts.size,primary:primary.size,seeds:seeds.size,files:files.size,
    bound:policy.bound,price:policy.price,transactions:(model.meta.calibration.steps+3)*count+3,
    peakGas:peak,maxTotalGas:high,minTotalGas:low,meanGas:Math.round(total/count),peakItemRead:maxRead};
  for(const [key,val] of Object.entries(expected))assert.equal(edition[key],val,key);
  for(const name of money) {
    const v=amounts[name].sort((a,b)=>Number(a-b));
    const sum=add(v);
    assert.deepEqual(edition[name],{min:fromNano(v[0]),mean:fromNano(sum/BigInt(count)),
      max:fromNano(v.at(-1)),total:fromNano(sum)});
  }
  if(edition.crosscheck) {
    const proof=edition.crosscheck;
    assert.equal(proof.nativeVersion,require('./crosscheck.cjs').nativeVersion);
    assert(Number.isSafeInteger(proof.chunk)&&proof.chunk>=1&&proof.chunk<=64);
    assert.equal(proof.batches,Math.ceil(count/proof.chunk));
    assert.equal(proof.transactions,expected.transactions-3);
    assert.equal(proof.collectionTransactions,proof.transactions-2*count);
    assert.equal(proof.first.i,0);
    assert.equal(proof.last.i,count);
    assert.equal(BigInt(proof.last.lt)-BigInt(proof.first.lt),1000000n*BigInt(proof.transactions));
    for(const hash of [proof.first.hash,proof.last.hash,proof.digest])assert.match(hash,/^[0-9a-f]{64}$/);
  }
  assert(edition.stateCells<65536);
  assert.equal(edition.refused.requested,3841);
  assert.equal(edition.refused.transactions,3);
  assert(toNano(edition.refused.netCost)>0n&&toNano(edition.refused.netCost)<toNano('0.01'));
}
module.exports={verifyOrders,count};
