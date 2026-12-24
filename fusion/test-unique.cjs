// The edition ledger: every trait left open is drawn, no combination is
// issued twice, and a sold-out request returns the payment.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {beginCell,Cell,Dictionary,toNano,fromNano}=require('@ton/core');
const {probe}=require('../turbo/vm.cjs');
const {check}=require('../turbo/mint.cjs');
const {catalog}=require('./words.cjs');
const {setup,mintBody,readItem}=require('./mint.cjs');
const {factors,describe}=catalog(true);
const sizes=factors.map(a=>a.length);
const COUNT=sizes.reduce((a,b)=>a*b);
const encode=([c,g,w,v,n,s])=>(s<<14)|((g&8)<<12)|(n<<11)|(v<<8)|(c<<6)|((g&7)<<3)|w;
const decode=a=>[(a>>6)&3,((a>>3)&7)|((a>>12)&8),a&7,(a>>8)&7,(a>>11)&7,(a>>14)&1];
const slot=([c,g,w,v,n,s])=>((((c*12+g)*8+w)*5+v)*8+n)*2+s;
const request=([c,g,w,v,n,s])=>((s<0?3:s)<<20)|((n<0?15:n)<<16)|((v<0?5:v)<<12)|((c<0?4:c)<<8)|((g<0?15:g)<<4)|(w<0?8:w);
const source=`import "Ledger"
import "@stdlib/gas-payments"
get fun draw(state:cell,request:int,seed:int,count:int):(cell,int,int,int) {
    random.setSeed(seed as uint256);
    var taken=Taken.fromCell(state);
    var attrs=-1;
    var refused=0;
    var peak=0;
    repeat(count) {
        val before=getGasConsumedAtTheMoment();
        attrs=claim(mutate taken,request);
        peak=max(peak,getGasConsumedAtTheMoment()-before);
        if(attrs<0) {refused+=1;}
    }
    return (taken.toCell(),attrs,refused,peak);
}
get fun slot(attrs:int):int {return slotOf(attrs);}
get fun used(state:cell,attrs:int):bool {return isTaken(Taken.fromCell(state),attrs);}
fun onInternalMessage() {}
`;
function ledger(slots) {
  const words=new Map();
  for(const i of slots)words.set(Math.floor(i/240),(words.get(Math.floor(i/240))??0n)|1n<<BigInt(i%240));
  const d=Dictionary.empty(Dictionary.Keys.Uint(7),Dictionary.Values.BigUint(240));
  for(const [k,v] of words)d.set(k,v);
  return beginCell().storeDict(d).endCell();
}
function slots(cell) {
  const out=new Set();
  for(const [k,v] of cell.beginParse().loadDict(Dictionary.Keys.Uint(7),Dictionary.Values.BigUint(240)))
    for(let i=0;i<240;i++)if(v>>BigInt(i)&1n)out.add(k*240+i);
  return out;
}
function* all(prefix=[]) {
  if(prefix.length===6){yield prefix;return;}
  for(let i=0;i<sizes[prefix.length];i++)yield* all([...prefix,i]);
}
async function arithmetic() {
  const {run}=await probe(source,{'Ledger.tolk':fs.readFileSync(path.join(__dirname,'Unique.tolk'),'utf8')});
  const empty=ledger([]);
  const draw=async(state,y,seed,count=1)=>{
    const r=(await run('draw',[state,request(y),seed,count],100000000)).reader;
    return {state:r.readCell(),attrs:r.readNumber(),refused:r.readNumber(),peak:r.readNumber()};
  };
  const seen=new Set();
  let i=0;
  for(const y of all()) {
    assert.deepEqual(decode(encode(y)),y);
    seen.add(slot(y));
    if(i++%97===0)assert.equal((await run('slot',[encode(y)])).reader.readNumber(),slot(y));
  }
  assert.equal(seen.size,COUNT);
  assert.equal(Math.max(...seen),COUNT-1);
  // An exact request works once.
  const exact=[2,10,2,0,4,0];
  let r=await draw(empty,exact,1);
  assert.equal(r.attrs,encode(exact));
  assert((await run('used',[r.state,encode(exact)])).reader.readBoolean());
  assert(!(await run('used',[r.state,encode([2,10,2,0,4,1])])).reader.readBoolean());
  const again=await draw(r.state,exact,2);
  assert.equal(again.attrs,-1);
  assert(again.state.equals(r.state));
  // A request with at most 24 options gives out each of them, then refuses.
  for(const open of [[5],[0],[3],[1],[0,5],[2,5],[1,5],[3,0]]) {
    const y=exact.map((v,j)=>open.includes(j)?-1:v);
    const n=open.reduce((a,j)=>a*sizes[j],1);
    assert(n<=24);
    for(const seed of [3,77,1024]) {
      r=await draw(empty,y,seed,n+2);
      assert.equal(r.refused,2,'options '+n);
      const got=slots(r.state);
      assert.equal(got.size,n);
      for(const t of all())if(t.every((v,j)=>y[j]<0||y[j]===v))assert(got.has(slot(t)));
    }
  }
  // A complete random edition, no collisions and no refusals.
  const free=[-1,-1,-1,-1,-1,-1];
  const edition=await draw(empty,free,99,3840);
  assert.equal(edition.refused,0);
  const issued=slots(edition.state);
  assert.equal(issued.size,3840);
  const tally=sizes.map(n=>Array(n).fill(0));
  for(const y of all())if(issued.has(slot(y)))y.forEach((v,j)=>tally[j][v]++);
  for(const row of tally) {
    const mean=3840/row.length;
    // Five standard deviations. The draw is fixed by the seed above.
    for(const v of row)assert(Math.abs(v-mean)<5*Math.sqrt(mean),JSON.stringify(row));
  }
  // The dearest call checks 24 taken combinations and gives up.
  const full=ledger(Array(COUNT).keys());
  const worst=await draw(full,free,5);
  assert.equal(worst.attrs,-1);
  return {combinations:COUNT,tally,edition:issued.size,typicalPeak:edition.peak,worstPeak:worst.peak};
}
async function purchases(src) {
  const ctx=await setup(src);
  const {bc,user,addr,price}=ctx;
  const balance=async a=>(await bc.getContract(a)).balance;
  try {
    const y=[2,10,2,0,4,0],same=describe(y);
    check((await user.send({to:addr,value:price,body:mintBody(same)})).transactions);
    assert.deepEqual((await readItem(ctx,0,user.address)).labels,y);
    const taken=await bc.runGetMethod(addr,'is_taken',[{type:'int',value:BigInt(encode(y))}]);
    assert(taken.stackReader.readBoolean());
    const state=(await bc.getContract(addr)).accountState.state.data;
    for(const bounce of [true,false]) {
      const before=await balance(user.address),held=await balance(addr);
      const {transactions}=await user.send({to:addr,value:price,bounce,body:mintBody(same)});
      if(bounce)assert.equal(transactions[1].description.computePhase.exitCode,411);
      else check(transactions);
      assert((await bc.getContract(addr)).accountState.state.data.equals(state));
      const lost=before-await balance(user.address);
      assert(lost<toNano("0.02"),"refusal cost "+fromNano(lost));
      assert(await balance(addr)<=held);
    }
    // The other look of the same scene is the only one left, so it is drawn.
    check((await user.send({to:addr,value:price,body:mintBody('рыжий цилиндр розы анфас жемчуг')})).transactions);
    assert.deepEqual((await readItem(ctx,1,user.address)).labels,[2,10,2,0,4,1]);
    const surprises=[];
    let last;
    for(let i=2;i<8;i++) {
      const before=await balance(user.address);
      const text=i%2?'':'котёнок';
      const {transactions}=await user.send({to:addr,value:price,body:mintBody(text)});
      check(transactions);
      surprises.push((await readItem(ctx,i,user.address)).labels);
      last=before-await balance(user.address);
      assert(last<toNano('1'));
    }
    assert.equal(new Set(surprises.map(String)).size,surprises.length);
    assert(surprises.some(t=>t[1]>0)&&surprises.some(t=>t[4]>0));
    return {surprises,spent:fromNano(last)};
  } finally {user.dispose();}
}
async function main() {
  const ledgerReport=await arithmetic();
  console.log(ledgerReport);
  const src=process.argv[2]??path.join(__dirname,'wardrobe','model.bin');
  console.log(await purchases(src));
  console.log('Edition ledger verified');
}
if(require.main===module)main().catch(e=>{console.error(e.stack.slice(0,1800));process.exitCode=1;});
