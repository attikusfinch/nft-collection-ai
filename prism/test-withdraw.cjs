// Local Sandbox only. Start from the deployed generator state and a fresh collection.
const fs = require("node:fs");
const assert = require("node:assert/strict");
const path = require("node:path");
const { Blockchain, createShardAccount } = require("@ton/sandbox");
const { beginCell, Cell, contractAddress, fromNano, toNano } = require("@ton/core");
process.chdir(path.join(__dirname, "sandbox"));
const { build } = require("./sandbox/model.cjs");
const { price, collection } = require("./sandbox/collection.cjs");
const { check } = require("./sandbox/test.cjs");

const reserve = toNano("0.5");
const { withdrawalBody: withdraw } = require("./withdraw-body.cjs");
const mint = beginCell().storeUint(0x4d494e54, 32).storeUint(1, 64).storeUint(18, 8).endCell();

async function main() {
  const chain = await Blockchain.create({config: Cell.fromBoc(fs.readFileSync("cfg.boc"))[0]});
  chain.now = 1797639788;
  chain.random = Buffer.alloc(32, 11);
  const owner = await chain.treasury("owner"), buyer = await chain.treasury("collector");
  const { init: model, ready, address: gen } = await build(owner.address);
  const init = await collection(owner.address, gen), to = contractAddress(0, init);
  const balance = async addr => (await chain.getContract(addr)).balance;
  const get = async (addr, name, args = []) => (await chain.runGetMethod(addr,name,args)).stackReader;
  check((await owner.send({to, init, value: toNano("0.7"), body: Cell.EMPTY})).transactions);
  const details = await get(to, "get_collection_data");
  assert.equal(details.readNumber(), 0);
  details.readCell();
  assert(details.readAddress().equals(owner.address));
  const denied = await buyer.send({to, value: toNano("0.02"), body: withdraw(0)});
  assert.equal(denied.transactions[1].description.computePhase.exitCode, 401);
  async function cashout(query, target = to, keep = reserve) {
    const start = await balance(owner.address), held = await balance(target);
    const { transactions } = await owner.send({to: target, value: toNano("0.02"), body: withdraw(query)});
    check(transactions);
    const payout = transactions[1].outMessages.get(0);
    assert(payout.info.dest.equals(owner.address));
    assert.equal(await balance(target), keep);
    const net = (await balance(owner.address)) - start;
    const fees = held - keep - net;
    assert(fees > 0n && fees < toNano("0.01"));
    return { before: fromNano(held), remaining: fromNano(keep), net: fromNano(net), fees: fromNano(fees) };
  }
  // Separate the deployment deposit from the proceeds of one mint.
  const initial = await cashout(1);
  console.log("Owner verified, initial excess withdrawn", initial);
  await chain.setShardAccount(gen, createShardAccount({
    address: gen, code: model.code, data: ready, balance: toNano("2")
  }));
  const generator = await cashout(4, gen, toNano("1"));
  assert.equal(await balance(to), reserve);
  assert((await chain.getContract(gen)).accountState.state.data.equals(ready));
  console.log("Generator excess withdrawn before mint", generator);
  const { transactions } = await buyer.send({to, value: price, body: mint});
  check(transactions);
  const steps = transactions.filter(tx => tx.inMessage?.info.dest?.equals(gen)).length;
  assert.equal(steps, 103);
  const index = [{ type: "int", value: 0n }];
  assert.equal((await get(to, "is_pending", index)).readBoolean(), false);
  const nft = (await get(to, "get_nft_address_by_index", index)).readAddress();
  const nftBalance = await balance(nft);
  const proceeds = (await balance(to)) - reserve;
  const sale = await cashout(2);
  assert(toNano(sale.net) > 0n);
  const item = await get(nft, "get_nft_data");
  assert.equal(item.readNumber(), -1);
  assert.equal(item.readNumber(), 0);
  assert(item.readAddress().equals(to));
  assert(item.readAddress().equals(buyer.address));
  assert.equal(await balance(nft), nftBalance);
  assert.equal((await get(to,"get_collection_data")).readNumber(), 1);
  assert.equal(await balance(gen), toNano("1"));
  assert((await chain.getContract(gen)).accountState.state.data.equals(ready));
  const empty = await cashout(3);
  assert(toNano(empty.net) < 0n);
  const report = { sandbox: true, price: fromNano(price), steps, initial, generator, proceeds: fromNano(proceeds),
    sale, empty, nftBalance: fromNano(nftBalance), ownerOnly: true, buyerStillOwnsNFT: true };
  fs.writeFileSync(path.join(__dirname, "withdraw.json"), JSON.stringify(report, null, 2));
  console.log(report);
}
main().catch(e => { console.error(e.stack?.slice(0, 1500)); process.exitCode = 1; });
