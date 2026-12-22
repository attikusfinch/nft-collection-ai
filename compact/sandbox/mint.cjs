const { build } = require("./model.cjs");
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
const { verify, check } = require("./test.cjs");
const { key, price, collection } = require("./collection.cjs");
const format = require("./format.cjs");
// Independent integer pixel reconstruction.
const infer = require("./infer.cjs");
const weights = fs.readFileSync("student.bin");
function reference(theme, seed) {
  return Buffer.from(infer(weights, theme, seed));
}
async function main() {
  const { init: generator, ready, address: gen } = await build();
  const bc = await Blockchain.create({
    config: Cell.fromBoc(fs.readFileSync("cfg.boc"))[0],
  });
  bc.now = 1797639788;
  bc.random = Buffer.alloc(32, Number(process.env.STUDIO_TEST_ENTROPY ?? 11));
  const owner = await bc.treasury("owner"),
    user = await bc.treasury("collector");
  const balance = async (a) => (await bc.getContract(a)).balance;
  const init = await collection(owner.address, gen),
    to = contractAddress(0, init);
  check(
    (await owner.send({ to, init, value: toNano("0.7"), body: Cell.EMPTY }))
      .transactions,
  );
  const { scenes, parse, light: illumination } = require("./catalog.cjs")();
  const prompt = process.argv[2] || "cat pirate",
    request = parse(prompt);
  assert(request, "Unknown prompt");
  const body = beginCell()
    .storeUint(0x4d494e54, 32)
    .storeUint(3, 64)
    .storeUint(request.request, 8)
    .endCell();
  const quoted = (await bc.runGetMethod(to, "get_mint_price")).stackReader.readBigNumber();
  assert.equal(quoted, price);
  for (const [bad, code, value = toNano("0.02")] of [
    [body, 402, price - 1n],
    [
      beginCell()
        .storeUint(0x4d494e54, 32)
        .storeUint(4, 64)
        .storeUint(15, 8)
        .endCell(),
      404,
      price,
    ],
    [beginCell().storeUint(0x504e4721, 32).endCell(), 401],
  ]) {
    const r = await user.send({
      to,
      body: bad,
      value,
    });
    assert.equal(r.transactions[1].description.computePhase.exitCode, code);
  }
  const base = process.argv[2] ? "mint-" + request.request : "mint";
  await bc.setShardAccount(
    gen,
    createShardAccount({
      address: gen,
      code: generator.code,
      data: ready,
      balance: toNano("2"),
    }),
  );
  const series = process.argv.includes("--series"),
    records = [],
    used = new Set();
  for (let index = 0; index < (series ? 4 : 1); index++) {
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
    const req = t[1].outMessages.get(0).body.beginParse();
    assert.equal(req.loadUint(32), 0x41555241);
    const theme = req.loadUint(8),
      seed = req.loadUint(19),
      light = illumination(seed);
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
      price: fromNano(quoted),
      spent: fromNano(spent),
      collection: fromNano(kept),
      item: fromNano(reserve),
      fees: fromNano(spent - kept - reserve),
    };
    assert(
      spent >= price && spent < price + toNano("0.01") &&
        +result.fees < 7.20 &&
        gas.length === 103 &&
        kept > 0n,
    );
    console.log(result);
    const keyId = theme * 524288 + seed;
    assert(!used.has(keyId));
    used.add(keyId);
    if (series) {
      records.push(result);
      fs.mkdirSync("series", { recursive: true });
      fs.writeFileSync("series/" + index + ".png", png);
      continue;
    }
    fs.writeFileSync(base + ".json", JSON.stringify(result, null, 2));
    fs.writeFileSync(base + ".png", png);
  }
  if (series)
    fs.writeFileSync("series/report.json", JSON.stringify(records, null, 2));
}
if (require.main === module)
  main().catch((e) => {
    console.error(e.stack?.slice(0, 1500));
    process.exitCode = 1;
  });
module.exports = { reference, collection };
