// Measure rent on the same generator with no requests in between.
const fs = require("node:fs"),
  assert = require("node:assert/strict");
const { Blockchain, createShardAccount } = require("@ton/sandbox");
const { Cell, beginCell, Dictionary, toNano, fromNano } = require("@ton/core");
const { build } = require("./model.cjs");
const { check } = require("./test.cjs");
async function run() {
  const { init, ready, address, uploads } = await build();
  const bc = await Blockchain.create({
    config: Cell.fromBoc(fs.readFileSync("cfg.boc"))[0],
  });
  bc.now = 1797639788;
  const wallet = await bc.treasury("storage");
  // Apply the four palette pages in TVM to populate the account's storage counters.
  const data = ready.beginParse();
  const count = data.loadUint(8);
  data.skip(256);
  const mask = data.loadUintBig(256);
  const pages = data.loadDict(
    Dictionary.Keys.Uint(8),
    Dictionary.Values.Cell(),
  );
  for (let i = count - 4; i < count; i++) pages.delete(i);
  const staged = beginCell()
    .storeUint(count - 4, 8)
    .storeBuffer(uploads.at(-4).hash())
    .storeUint(mask, 256)
    .storeDict(pages)
    .endCell();
  await bc.setShardAccount(
    address,
    createShardAccount({
      address,
      code: init.code,
      data: staged,
      balance: toNano("12"),
    }),
  );
  async function ping() {
    const { transactions } = await wallet.send({
      to: address,
      value: toNano("0.05"),
      body: Cell.EMPTY,
    });
    check(transactions);
    return transactions[1].description.storagePhase.storageFeesCollected;
  }
  for (const body of uploads.slice(-4))
    check(
      (
        await wallet.send({
          to: address,
          value: toNano("0.085"),
          body,
        })
      ).transactions,
    );
  assert((await bc.getContract(address)).accountState.state.data.equals(ready));
  for (const [theme, seed] of [
    [15, 0],
    [16, 0],
    [17, 0],
    [63, 0],
    [82, 0],
  ]) {
    const r = await wallet.send({
      to: address,
      value: toNano("1.45"),
      body: beginCell()
        .storeUint(0x41555241, 32)
        .storeUint(theme, 8)
        .storeUint(seed, 19)
        .endCell(),
    });
    assert.equal(r.transactions[1].description.computePhase.exitCode, 404);
  }
  const usage = (await bc.getContract(address)).account.account.storageStats
    .used;
  console.log(usage);
  if (fs.existsSync("results.json"))
    assert.equal(Number(usage.cells), require("./results.json").cells);
  bc.now += 30 * 86400;
  const fees = await ping();
  assert(fees > 0n);
  const result = {
    days: 30,
    cells: Number(usage.cells),
    bits: Number(usage.bits),
    fees: fromNano(fees),
  };
  fs.writeFileSync("storage.json", JSON.stringify(result, null, 2));
  console.log(result);
}
run().catch((e) => {
  console.error(e.stack?.slice(0, 1200));
  process.exitCode = 1;
});
