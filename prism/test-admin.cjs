// Local Sandbox only. Usage: node prism/test-admin.cjs [patched sandbox dir]
const fs = require("node:fs"), path = require("node:path"), assert = require("node:assert/strict");
const { Blockchain, createShardAccount, internal } = require("@ton/sandbox");
const { Address, beginCell, Cell, contractAddress, Dictionary, fromNano, toNano } = require("@ton/core");
const dir = path.resolve(process.argv[2] ?? path.join(__dirname, "sandbox"));
process.chdir(dir);
const { build } = require(path.join(dir, "model.cjs"));
const { check, verify, LOCAL_ADMIN } = require(path.join(dir, "test.cjs"));

const RESERVE = toNano("1");
const withdraw = query => beginCell().storeUint(0x57495448, 32).storeUint(query, 64).endCell();

async function main() {
  await assert.rejects(build(), /real admin address/);
  await assert.rejects(build(new Address(0, Buffer.alloc(32))), /real admin address/);

  const chain = await Blockchain.create({ config: Cell.fromBoc(fs.readFileSync("cfg.boc"))[0] });
  chain.now = 1797639788;
  chain.random = Buffer.alloc(32, 12);
  const admin = await chain.treasury("generator-admin"), user = await chain.treasury("stranger");
  const { init, ready, uploads, address: gen } = await build(admin.address);
  assert((await build(admin.address.toString())).address.equals(gen));
  assert(!(await build(LOCAL_ADMIN)).address.equals(gen));
  assert(gen.equals(contractAddress(0, init)));

  const balance = async a => (await chain.getContract(a)).balance;
  const state = async () => (await chain.getContract(gen)).accountState.state.data;
  const getAdmin = async () => (await chain.runGetMethod(gen, "get_admin")).stackReader.readAddress();
  const topUp = async coins =>
    check((await user.send({ to: gen, value: coins, body: Cell.EMPTY })).transactions);
  const at = (txs, op) => txs.find(t => t.inMessage?.info.dest?.equals(gen) &&
    t.inMessage.body.bits.length >= 32 && t.inMessage.body.beginParse().loadUint(32) === op);

  async function rejected(wallet, body, code, value = toNano("0.02")) {
    const held = await balance(gen), data = await state();
    const { transactions } = await wallet.send({ to: gen, value, body });
    assert.equal(transactions[1].description.computePhase.exitCode, code);
    assert.equal(await balance(gen), held);
    assert((await state()).equals(data));
  }
  async function cashout(query) {
    const start = await balance(admin.address), held = await balance(gen), data = await state();
    const { transactions } = await admin.send({ to: gen, value: toNano("0.02"), body: withdraw(query) });
    check(transactions);
    const payout = transactions[1].outMessages.get(0);
    assert(payout.info.dest.equals(admin.address));
    assert.equal(transactions[1].outMessagesCount, 1);
    assert.equal(await balance(gen), RESERVE);
    assert((await state()).equals(data));
    const net = (await balance(admin.address)) - start, fees = held - RESERVE - net;
    assert(fees > 0n && fees < toNano("0.01"));
    return { before: fromNano(held), remaining: fromNano(RESERVE), net: fromNano(net), fees: fromNano(fees) };
  }

  // A real deployment message, then the first upload. Withdrawal works before loading ends.
  check((await user.send({ to: gen, init, value: toNano("3"), body: Cell.EMPTY })).transactions);
  assert((await getAdmin()).equals(admin.address));
  await rejected(user, withdraw(1), 401);
  const loading = await cashout(1);
  check((await user.send({ to: gen, value: toNano("0.085"), body: uploads[0] })).transactions);
  assert((await getAdmin()).equals(admin.address));

  // Complete model. The last four pages go through TVM so that the account gets real
  // storage counters: with createShardAccount's zero counters a lower balance cannot be serialized.
  const data = ready.beginParse(), count = data.loadUint(16);
  data.skip(256);
  const mask = data.loadUintBig(256);
  assert(data.loadAddress().equals(admin.address));
  const pages = data.loadDict(Dictionary.Keys.Uint(9), Dictionary.Values.Cell());
  for (let i = count - 4; i < count; i++) pages.delete(i);
  const staged = beginCell().storeUint(count - 4, 16).storeBuffer(uploads.at(-4).hash())
    .storeUint(mask, 256).storeAddress(admin.address).storeDict(pages).endCell();
  await chain.setShardAccount(gen,
    createShardAccount({ address: gen, code: init.code, data: staged, balance: toNano("0.5") }));
  for (const body of uploads.slice(-4))
    check((await user.send({ to: gen, value: toNano("0.085"), body })).transactions);
  assert((await state()).equals(ready));
  assert((await getAdmin()).equals(admin.address));

  // Below the reserve, then one nanoton above it: compute passes, but after gas the
  // reservation fails in the action phase and the attached value bounces.
  const low = await balance(gen);
  assert(low < toNano("0.98"));
  await rejected(admin, withdraw(2), 402);
  const { transactions: short } = await admin.send({ to: gen, value: RESERVE - low + 1n, body: withdraw(3) });
  assert.equal(short[1].description.computePhase.exitCode, 0);
  assert.equal(short[1].description.actionPhase.success, false);
  assert.equal(short[1].outMessages.get(0).info.bounced, true);
  assert.equal(await balance(gen), low);
  assert((await state()).equals(ready));

  await topUp(toNano("41"));
  await rejected(user, withdraw(4), 401);
  await rejected(admin, beginCell().storeUint(0x57495448, 32).endCell(), 9);
  await rejected(admin, beginCell().storeSlice(withdraw(4).beginParse()).storeBit(1).endCell(), 9);
  const full = await cashout(4);
  const repeat = await cashout(5);
  assert(toNano(repeat.net) < 0n);

  // Withdraw while a generation is running: the job must finish from its own message value.
  await topUp(toNano("5"));
  const keys = require(path.join(dir, "keys.json")), i = 248, [theme, seed] = keys[i];
  const order = beginCell().storeUint(0x41555241, 32).storeUint(theme, 8).storeUint(seed, 19).endCell();
  const job = await chain.sendMessageIter(internal({ from: user.address, to: gen, value: toNano("7.20"), body: order }));
  const txs = [];
  for (let n = 0; n < 40; n++) txs.push((await job.next()).value);
  assert(!(await state()).equals(ready), "job is not in flight");
  // Sandbox queues the withdrawal behind the pending step and drains both chains.
  const rest = (await admin.send({ to: gen, value: toNano("0.02"), body: withdraw(6) })).transactions;
  txs.push(...rest);
  check(txs);
  const cash = at(rest, 0x57495448);
  const own = txs.filter(t => t.inMessage?.info.dest?.equals(gen));
  const where = own.indexOf(cash);
  assert(where > 0 && where < own.length - 1, "withdrawal did not interleave");
  assert(cash.outMessages.get(0).info.value.coins > toNano("4"));
  const steps = own.filter(t => t !== cash);
  assert.equal(steps.length, 103);
  const answer = steps.at(-1).outMessages.get(0);
  assert(answer.info.dest.equals(user.address));
  const s = answer.body.beginParse();
  assert.equal(s.loadUint(32), 0x504e4721);
  s.skip(8 + 19 + 64);
  const parts = [];
  for (let snake = s.loadRef(); snake; snake = snake.refs[0]) {
    const p = snake.beginParse();
    parts.push(p.loadBuffer(p.remainingBits / 8));
  }
  const light = require(path.join(dir, "catalog.cjs"))().light(seed);
  const pixels = verify(Buffer.concat(parts), theme, "color", light);
  assert(pixels.equals(fs.readFileSync("expected.bin").subarray(i * 16384, (i + 1) * 16384)));
  assert.equal(await balance(gen), RESERVE);
  assert((await state()).equals(ready));

  const report = { sandbox: true, reserve: fromNano(RESERVE), loading, full, repeat,
    inFlight: { steps: steps.length, withdrawnAfterStep: where, remaining: fromNano(await balance(gen)),
      refund: fromNano(answer.info.value.coins), imageMatches: true },
    adminOnly: true, belowReserveExitCode: 402 };
  fs.writeFileSync(path.join(__dirname, "admin.json"), JSON.stringify(report, null, 2) + "\n");
  console.log(report);
}
main().catch(e => { console.error(e.stack?.slice(0, 1500)); process.exitCode = 1; });
