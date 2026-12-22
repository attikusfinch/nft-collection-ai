// Simulate asynchronous fulfillment with a stand-in generator and real Prism PNGs.
// The full generator and the actual wallet deltas are checked by test-withdraw.cjs.
const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const { Blockchain } = require("@ton/sandbox");
const { beginCell, Cell, contractAddress, toNano, fromNano } = require("@ton/core");
process.chdir(path.join(__dirname, "sandbox"));
const { collection, price } = require("./sandbox/collection.cjs");
const { light } = require("./sandbox/catalog.cjs")();
const { reference } = require("./sandbox/mint.cjs");
const { check } = require("./sandbox/test.cjs");
const palette = require("./sandbox/palette.cjs");
const png = require("./sandbox/indexed-png.cjs");
const { withdrawalBody } = require("./withdraw-body.cjs");

function reply(request) {
  const s = request.beginParse();
  assert.equal(s.loadUint(32), 0x41555241);
  const theme = s.loadUint(8), seed = s.loadUint(19), index = s.loadUintBig(64);
  const bytes = Buffer.from(png(reference(theme, seed), palette(theme, light(seed))));
  let snake;
  for (let end = bytes.length; end > 0; end -= 127) {
    const b = beginCell().storeBuffer(bytes.subarray(Math.max(0, end - 127), end));
    if (snake) b.storeRef(snake);
    snake = b.endCell();
  }
  return beginCell().storeUint(0x504e4721, 32).storeUint(theme, 8)
    .storeUint(seed, 19).storeUint(index, 64).storeRef(snake).endCell();
}

async function main() {
  const chain = await Blockchain.create({ config: Cell.fromBoc(fs.readFileSync("cfg.boc"))[0] });
  const owner = await chain.treasury("owner"), gen = await chain.treasury("stand-in");
  const buyers = [await chain.treasury("first"), await chain.treasury("second")];
  const init = await collection(owner.address, gen.address);
  const to = contractAddress(0, init);
  const get = async (name, i) => (await chain.runGetMethod(to, name, [
    {type:"int", value:BigInt(i)}
  ])).stackReader;
  const isPending = async i => (await get("is_pending", i)).readBoolean();
  const balance = async () => (await chain.getContract(to)).balance;
  check((await owner.send({to, init, value:toNano("0.7"), body:Cell.EMPTY})).transactions);
  const orders = [];
  for (const [i, buyer] of buyers.entries()) {
    const body = beginCell().storeUint(0x4d494e54, 32).storeUint(i, 64).storeUint(18, 8).endCell();
    const { transactions } = await buyer.send({ to, value:price, body });
    check(transactions);
    orders.push(transactions[1].outMessages.get(0).body);
    assert(await isPending(i));
  }
  const before = await balance();
  check((await owner.send({to, value:toNano("0.02"),
    body:withdrawalBody(1)})).transactions);
  assert.equal(await balance(), toNano("0.5"));
  assert(await isPending(0) && await isPending(1));
  // Fulfill in reverse order. Do not use these mock response amounts as a fee estimate.
  for (const i of [1,0]) {
    const {transactions} = await gen.send({to, value:toNano("3"), body:reply(orders[i])});
    check(transactions);
    assert.equal(await isPending(i), false);
    const item = (await get("get_nft_address_by_index",i)).readAddress();
    const data = (await chain.runGetMethod(item,"get_nft_data")).stackReader;
    assert.equal(data.readNumber(), -1);
    assert.equal(data.readNumber(), i);
    assert(data.readAddress().equals(to));
    assert(data.readAddress().equals(buyers[i].address));
  }
  assert.equal((await chain.runGetMethod(to,"get_collection_data")).stackReader.readNumber(),2);
  console.log("Two pending orders, balance before withdrawal",fromNano(before),
    "TON. Delayed deliveries #1 and #0 reached their buyers.");
}
main().catch(e => { console.error(e.stack?.slice(0, 1200)); process.exitCode=1; });
