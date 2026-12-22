// Check price boundaries against the actual collection without running inference.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { Blockchain } = require("@ton/sandbox");
const { contractAddress, beginCell, Cell, toNano } = require("@ton/core");
const { collection, price } = require("./sandbox/collection.cjs");

async function main() {
  process.chdir(path.join(__dirname, "sandbox"));
  const chain = await Blockchain.create({
    config: Cell.fromBoc(fs.readFileSync("cfg.boc"))[0],
  });
  const owner = await chain.treasury("owner");
  const buyer = await chain.treasury("buyer");
  const generator = await chain.treasury("generator");
  const init = await collection(owner.address, generator.address);
  const to = contractAddress(0, init);
  await owner.send({ init, to, value: toNano("0.7"), body: Cell.EMPTY });
  const getter = async (name) =>
    (await chain.runGetMethod(to, name)).stackReader.readBigNumber();
  assert.equal(price, toNano("10"));
  assert.equal(await getter("get_mint_price"), price);
  const body = beginCell().storeUint(0x4d494e54, 32)
    .storeUint(3, 64).storeUint(18, 8).endCell();
  let count = 0n;
  for (const [value, code] of [
    [toNano("7.50"), 402],
    [price - 1n, 402],
    [price, 0],
    [price + toNano("1"), 0],
  ]) {
    const { transactions } = await buyer.send({ to, value, body });
    const tx = transactions[1];
    assert.equal(tx.description.computePhase.exitCode, code);
    const outgoing = tx.outMessages.values();
    const requests = outgoing.filter(m => m.info.dest.equals(generator.address));
    assert.equal(requests.length, code === 0 ? 1 : 0);
    if (code === 0) {
      assert.equal(requests[0].info.value.coins, toNano("7.20"));
      const refund = outgoing.find(m => m.info.dest.equals(buyer.address));
      if (value > price) {
        assert(refund.info.value.coins > toNano("0.99"));
        assert(refund.info.value.coins <= value - price);
      } else assert.equal(refund, undefined);
      count++;
    }
    assert.equal(await getter("get_collection_data"), count);
  }
  console.log("Prism price, underpayment, exact payment and refund OK");
}
main().catch(error => { console.error(error); process.exitCode = 1; });
