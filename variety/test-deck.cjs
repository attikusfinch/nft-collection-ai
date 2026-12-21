// Exercise the real collection with a sink instead of the expensive generator.
// The full chain including PNG and item ownership is tested separately by mint.cjs.
const fs=require("node:fs"),path=require("node:path"),assert=require("node:assert/strict");
const {Blockchain}=require("@ton/sandbox");
const {Cell,beginCell,toNano,contractAddress,Dictionary}=require("@ton/core");
const {collection,price}=require("./sandbox/collection.cjs");
const rows=require("./queue.json");
process.chdir(path.join(__dirname,"sandbox"));
async function test(){
 const chain=await Blockchain.create({config:Cell.fromBoc(fs.readFileSync("cfg.boc"))[0]});
 chain.now=1797639788;chain.random=Buffer.alloc(32,11);
 const a=await chain.treasury("first"),b=await chain.treasury("second"),sink=await chain.treasury("sink");
 const init=await collection(a.address,sink.address);
 async function deploy(data){
   const state={code:init.code,data},to=contractAddress(0,state);
   const {transactions}=await a.send({to,init:state,value:toNano("0.7"),body:Cell.EMPTY});
   assert.equal(transactions[1].description.computePhase.exitCode,0);
   return to;
 }
 const to=await deploy(init.data);
 const n=v=>({type:"int",value:BigInt(v)});
 async function get(t,name,items=[]){return (await chain.runGetMethod(t,name,items.map(n))).stackReader.readNumber()}
 const priceNow=await get(to,"get_mint_price");
 assert.equal(BigInt(priceNow),price);
 for(const i of [0,14,15,16,17,30,59]){
   const theme=i>=15?i+3:i;
   for(const p of [0,3,4,15,16,63])assert.equal(await get(to,"get_queue_seed",[theme,p]),rows[i][p]);
 }
 let peak=0;
 async function send(wallet,t,theme,retry=null,exit=0){
   const body=beginCell().storeUint(retry===null?0x4d494e54:0x52455452,32).storeUint(0,64);
   if(retry===null)body.storeUint(theme,8);else body.storeUint(retry,64);
   const {transactions:txs}=await wallet.send({to:t,value:price,body:body.endCell()});
   const tx=txs[1];assert.equal(tx.description.computePhase.exitCode,exit);
   if(exit)return;
   assert(!tx.description.aborted);
   peak=Math.max(peak,Number(tx.description.computePhase.gasUsed));
   const msg=tx.outMessages.get(0);assert(msg.info.dest.equals(sink.address));
   const p=msg.body.beginParse();assert.equal(p.loadUint(32),0x41555241);
   return [p.loadUint(8),p.loadUint(19),p.loadUint(64)];
 }
 const counts=[0,0,0],seen=new Set(),history=[];
 for(let i=0;i<240;i++){
   const [th,r,k]=await send(i%2?a:b,to,134);
   assert.equal(k,i);assert.equal(Math.floor(th/3),6);
   const j=counts[th%3]++,row=rows[th-3];
   assert(Math.max(...counts)-Math.min(...counts)<=1);
   assert(!seen.has(th*524288+r));seen.add(th*524288+r);
   if(j<64)assert.equal(row.indexOf(r)>>2,j>>2);
   else assert.equal(r&32767,4);
   history.push([th,r,k]);
   if(i===5)assert.deepEqual(await send(a,to,134,0),history[0]);
 }
 for(const th of [18,19,20])assert.equal(await get(to,"get_issued",[th]),80);
 // Synthetic issued counters isolate the swap and the last possible mint.
 async function fixture(theme,issued,taken){
   const draws=Dictionary.empty(Dictionary.Keys.Uint(8),Dictionary.Values.BigUint(36));
   draws.set(theme,(BigInt(issued)<<16n)+BigInt(taken));
   const p=init.data.beginParse();
   return deploy(beginCell().storeBits(p.loadBits(p.remainingBits-1)).storeRef(p.loadRef()).storeRef(p.loadRef()).storeDict(draws).endCell());
 }
 const reserved=rows[16].filter(r=>(r>>15)===2);
 for(const [k,r] of reserved.entries()){
   const addr=await fixture(19,16*(r&32767)+15,65535^4);
   const result=await send(a,addr,19);
   assert.equal(result[1],(2<<15)+k);
 }
 const last=await fixture(19,524287,65534);
 const [,lastSeed]=await send(b,last,19);
 assert(!rows[16].includes(lastSeed));
 await send(a,last,19,null,406);
 assert.equal(await get(last,"get_issued",[19]),524288);
 const report={orders:history.length,unique:seen.size,counts,peak,retry:true,swaps:4,exhausted:406,initialBytes:init.data.toBoc().length,history};
 fs.writeFileSync("../contract.json",JSON.stringify(report,null,2));delete report.history;console.log(report);
}
test().catch(e=>{console.error(e.stack?.slice(0,1000));process.exitCode=1});