// End-to-end mint test. Both full, distinct models remain resident in one Sandbox.
const path = require("node:path");
const dirs = [path.join(__dirname,"../spectrum/filtered"),path.join(__dirname,"sandbox")];
const queues=[require("../variety/queue.json"), require("./queue.json")];
const load=async dir=>{
 const cwd=process.cwd();
 try{
   process.chdir(dir);
   const {build}=require(path.join(dir,"model.cjs"));
   const weights=fs.readFileSync("student.bin");
   const infer=require(path.join(dir,"infer.cjs"));
   return {...await build(),reference:(t,s)=>Buffer.from(infer(weights,t,s))};
 }finally{process.chdir(cwd)}
};
const { Blockchain, createShardAccount } = require("@ton/sandbox");
const {
  beginCell,
  contractAddress,
  Cell,
  toNano,
  fromNano,
  Dictionary,
} = require("@ton/core");
const fs = require("node:fs"),
  assert = require("node:assert/strict");
// test.cjs loads the Compact model's relative student.bin at import time.
process.chdir(dirs[1]);
const { verify, check } = require("./sandbox/test.cjs");
const { key, price, collection } = require("./sandbox/collection.cjs");
const format=require("./sandbox/format.cjs");
async function main() {
  const models=[];
  for(const dir of dirs)models.push(await load(dir));
  const addresses=models.map(x=>x.address);
  assert(!addresses[0].equals(addresses[1]));
  const bc = await Blockchain.create({
    config: Cell.fromBoc(fs.readFileSync("cfg.boc"))[0],
  });
  bc.now = 1797639788;
  bc.random = Buffer.alloc(32, Number(process.env.STUDIO_TEST_ENTROPY ?? 11));
  const owner = await bc.treasury("owner"),
    user = await bc.treasury("collector");
  const balance = async (a) => (await bc.getContract(a)).balance;
  const init = await collection(owner.address,addresses,queues),
    to = contractAddress(0, init);
  check(
    (await owner.send({ to, init, value: toNano("0.7"), body: Cell.EMPTY }))
      .transactions,
  );
  const { scenes, parse, light: illumination } = require("./sandbox/catalog.cjs")();
  const prompt = "black cat pirate",
    request = parse(prompt);
  assert(request, "Unknown prompt");
  const body = beginCell()
    .storeUint(0x4d494e54, 32)
    .storeUint(3, 64)
    .storeUint(request.request, 8)
    .endCell();
  for (const [bad, code] of [
    [body, 402],
    [
      beginCell()
        .storeUint(0x4d494e54, 32)
        .storeUint(4, 64)
        .storeUint(15, 8)
        .endCell(),
      404,
    ],
    [beginCell().storeUint(0x504e4721, 32).endCell(), 401],
  ]) {
    const r = await user.send({
      to,
      body: bad,
      value: code === 404 ? price : toNano("0.02"),
    });
    assert.equal(r.transactions[1].description.computePhase.exitCode, code);
  }
  for(const {address,init,ready} of models){
    await bc.setShardAccount(address,createShardAccount({address,code:init.code,data:ready,balance:toNano("2")}));
  }
  const records=[];
  for(let index=0;index<models.length;index++){
    const {address:gen,ready,reference}=models[index];
    console.log("Mint",index,gen.toRawString());
    const pre = await balance(user.address),
      held = await balance(to),
      oldGen = await balance(gen);
    const { transactions: t } = await user.send({ to, value: price, body });
    check(t);
    const nftIndex = [{ type: "int", value: BigInt(index) }];
    const addr = (
      await bc.runGetMethod(to, "get_nft_address_by_index", nftIndex)
    ).stackReader.readAddress();
    assert.equal(
      (
        await bc.runGetMethod(to, "is_pending", nftIndex)
      ).stackReader.readBoolean(),
      false,
    );
    const data = (await bc.runGetMethod(addr, "get_nft_data")).stackReader;
    assert.equal(data.readNumber(), -1);
    assert.equal(data.readNumber(), index);
    assert(data.readAddress().equals(to));
    assert(data.readAddress().equals(user.address));
    const meta = data.readCell().beginParse();
    assert.equal(meta.loadUint(8), 0);
    const fields = meta.loadDict(
      Dictionary.Keys.BigUint(256),
      Dictionary.Values.Cell(),
    );
    const description = fields.get(key("description")).beginParse();
    assert.equal(description.loadUint(8), 0);
    const note = description.loadStringTail();
    let s = fields.get(key("image_data")).beginParse();
    assert.equal(s.loadUint(8), 0);
    const pngDepth = s.asCell().depth();
    let parts = [];
    for (;;) {
      parts.push(s.loadBuffer(s.remainingBits / 8));
      if (!s.remainingRefs) break;
      s = s.loadRef().beginParse();
    }
    const png = Buffer.concat(parts);
    assert(t[1].outMessages.get(0).info.dest.equals(gen));
    assert(!t.some(tx=>tx.inMessage?.info.dest?.equals(addresses[1-index])));
    const req = t[1].outMessages.get(0).body.beginParse();
    assert.equal(req.loadUint(32), 0x41555241);
    const theme = req.loadUint(8),
      seed = req.loadUint(19),
      light = illumination(seed);
    assert.equal(req.loadUint(64),index);
    assert(queues[index][theme-3].slice(0,4).includes(seed));
    const pixels = verify(png, theme, format.mode, light);
    assert.equal(Math.floor(theme / 3), request.scene);
    if (request.coat !== -1) assert.equal(theme % 3, request.coat);
    const attrs = fields.get(key("attributes")).beginParse();
    assert.equal(attrs.loadUint(8), 0);
    const attributes = JSON.parse(attrs.loadStringTail());
    const scene = scenes[request.scene][1],
      coat = ["white", "black", "ginger"][theme % 3];
    assert.deepEqual(
      attributes,
      Object.entries({
        Seed: String(seed),
        Scene: scene,
        Coat: coat,
        Generator: String(index),
      }).map(([trait_type, value]) => ({ trait_type, value })),
    );
    assert.equal(
      note,
      "128x128 " + coat + " kitten, " + scene + ", seed " + seed,
    );
    assert(pngDepth < 512);
    assert(pixels.equals(format.pack(reference(theme, seed), format.bits)));
    assert.equal(await balance(gen), oldGen);
    assert((await bc.getContract(gen)).accountState.state.data.equals(ready), "temporary job left behind");
    const spent = pre - (await balance(user.address)),
      kept = (await balance(to)) - held,
      reserve = await balance(addr);
    const gas = t
      .filter((tx) => tx.inMessage?.info.dest?.equals(gen))
      .map((tx) => Number(tx.description.computePhase.gasUsed));
    assert(Math.max(...gas) < 1000000);
    const result = {
      generator:gen.toRawString(), collectionAddress:to.toRawString(),itemAddress:addr.toRawString(),
      format: format.mode,
      description: note,
      attributes,
      light,
      prompt,
      sandboxSeed: bc.random.toString("hex"),
      peak: Math.max(...gas),
      gas: gas.reduce((a, b) => a + b, 0),
      generatorSteps: gas.length,
      generatorForwardFees: fromNano(t.filter(tx=>tx.inMessage?.info.dest?.equals(gen)).reduce((s,tx)=>s+(tx.description.actionPhase?.totalFwdFees??0n),0n)),
      index,
      profile: gas,
      depth: pngDepth,
      pngBytes: png.length,
      theme,
      seed,
      transactions: t.length,
      spent: fromNano(spent),
      collection: fromNano(kept),
      item: fromNano(reserve),
      fees: fromNano(spent - kept - reserve),
    };
    assert(
      +result.spent < 7.51 &&
        +result.fees < 7.20 &&
        gas.length === 103 &&
        kept > 0n,
    );
    records.push(result);
    console.log(index,seed,gas.length,result.fees);
    fs.writeFileSync(path.join(__dirname,"mint-"+index+".png"),png);
    fs.writeFileSync(path.join(__dirname,"mints.json"),JSON.stringify(records,null,2)+"\n");
  }
  assert.notEqual(records[0].itemAddress,records[1].itemAddress);
}
if (require.main === module)
  main().catch((e) => {
    console.error(e.stack?.slice(0, 1500));
    process.exitCode = 1;
  });