// Exercise slot collision, allocation and saturated fallback in one interleaved run.
// The compact fixture removes unused banks, keeping the deployed code unchanged.
const fs=require("node:fs");
const path=require("node:path");
const assert=require("node:assert/strict");
const {Blockchain,createShardAccount}=require("@ton/sandbox");
const {beginCell,internal,Cell,Dictionary,toNano,fromNano}=require("@ton/core");
process.chdir(path.join(__dirname,"sandbox"));
const {build}=require("./sandbox/model.cjs");
const {check,verify}=require("./sandbox/test.cjs");
async function run(){
  const {ready,init,address}=await build();
  const bc=await Blockchain.create({config:Cell.fromBoc(fs.readFileSync("cfg.boc"))[0]});
  bc.now=1797639788;
  const user=await bc.treasury("parallel");
  const slice=ready.beginParse();
  const prefix=slice.loadBits(8+256+256);
  const pages=slice.loadDict(Dictionary.Keys.Uint(8),Dictionary.Values.Cell());
  const reduced=!process.argv.includes("--full");
  if(reduced)for(let i=23;i<227;i++)if(![165,166,167].includes(i))pages.set(i,Cell.EMPTY);
  // Leave two free slots. Every request starts probing at the same index.
  for(let i=234;i<240;i++)pages.set(i,beginCell().storeUint(i,8).endCell());
  const data=beginCell().storeBits(prefix).storeDict(pages).endCell();
  await bc.setShardAccount(address,createShardAccount({address,code:init.code,data,balance:toNano("2")}));
  const requests=[0,1,2].map(i=>({i,theme:0,seed:require("./sandbox/keys.json")[i][1],query:8*i}));
  const {transactions}=await user.sendMessages(requests.map(({theme,seed,query})=>internal({
    to:address,value:toNano("7.2"),body:beginCell().storeUint(0x41555241,32).storeUint(theme,8).storeUint(seed,19).storeUint(query,64).endCell()
  })));
  check(transactions);
  const calls=transactions.filter(t=>t.inMessage?.info.dest?.equals(address));
  const peak=Math.max(...calls.map(t=>Number(t.description.computePhase.gasUsed)));
  const counts={232:0,233:0,fallback:0};
  const completed=new Set();
  const truth=fs.readFileSync("expected.bin");
  let starts=0;
  for(const t of calls){
    const input=t.inMessage.body.beginParse();
    if(input.loadUint(32)===0x41555241)starts++;
    const msg=t.outMessages.get(0);
    const s=msg.body.beginParse(),op=s.loadUint(32);
    if(op===0x534c4f54){const slot=s.loadUint(8);assert([232,233].includes(slot));counts[slot]++;continue}
    if(op===0x434f4e54){counts.fallback++;continue}
    assert.equal(starts,3);
    assert.equal(op,0x504e4721);
    assert(msg.info.dest.equals(user.address));
    const theme=s.loadUint(8),seed=s.loadUint(19),query=s.loadUint(64);
    const r=requests.find(x=>x.query===query);
    assert.equal(r.seed,seed);
    assert.equal(theme,r.theme);
    const parts=[];
    for(let c=s.loadRef();c;c=c.refs[0])parts.push(c.beginParse().loadBuffer(c.bits.length/8));
    const png=Buffer.concat(parts),light=require("./sandbox/catalog.cjs")().light(seed);
    const pixels=verify(png,theme,"color",light);
    assert(truth.subarray(16384*r.i,16384*(r.i+1)).equals(pixels));
    assert(png.equals(require("./sandbox/indexed-png.cjs")(pixels,require("./sandbox/palette.cjs")(theme,light))));
    completed.add(query);
  }
  assert.equal(completed.size,3);
  assert.deepEqual(counts,{232:102,233:102,fallback:102});
  const end=await bc.getContract(address);
  assert(end.accountState.state.data.equals(data));
  assert.equal(fromNano(end.balance),"2");
  assert(peak<1000000);
  const result={reduced,counts,peak,requests,restored:true,gasSteps:calls.length};
  console.log(result);
  fs.writeFileSync(path.join(__dirname,"concurrent.json"),JSON.stringify(result,null,2));
}
run().catch(e=>{console.error(e.stack?.slice(0,1300));process.exitCode=1});
