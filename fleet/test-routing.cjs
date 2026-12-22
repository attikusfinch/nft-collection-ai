// Exercise the real fleet collection with plain receiver wallets standing in for
// the N generators. The variety queue is multiplied for every generator: shard s
// takes the themes rotated by 7*s and its seed slots XOR-ed with s, which keeps
// every queue rule and makes all N queues (and their cells) distinct, so the
// deploy size below is the real worst case for N generators.
// Run from fleet/: node test-routing.cjs   (collection scripts, Item.tolk and
// cfg.boc are taken from fleet/sandbox, or from FLEET_SANDBOX if set).
const fs = require("node:fs"),
  path = require("node:path"),
  assert = require("node:assert/strict");
const { Blockchain } = require("@ton/sandbox");
const {
  Cell,
  beginCell,
  toNano,
  contractAddress,
  Dictionary,
  Address,
} = require("@ton/core");
const dir = path.resolve(
  process.env.FLEET_SANDBOX || path.join(__dirname, "sandbox"),
);
const { collection, price, key } = require(path.join(dir, "collection.cjs"));
const rows = require(path.join(__dirname, "../variety/queue.json"));
process.chdir(dir);

const MINT = 0x4d494e54,
  RETRY = 0x52455452,
  PNG = 0x504e4721,
  REQUEST = 0x41555241;
const poses = ["lying", "sitting", "standing", "on the Moon", "eating", "", "pirate", "chef", "DJ", "in the library", "in a flower basket", "in the snow", "Crown of Dawn", "Star Mage", "Orbit Keeper", "Sunflowers", "Cowboy", "Pumpkin Night", "Scholar", "Rose Garden", "Cardboard Castle"];
const coats = ["white", "black", "ginger"];
const queuesFor = (n) =>
  Array.from({ length: n }, (_, s) =>
    rows.map((_, t) => rows[(t + 7 * s) % 60].map((x) => x ^ (s << 15))),
  );
const row = (queues, shard, theme) => queues[shard][theme >= 18 ? theme - 3 : theme];
// Reserved low parts of a slot in order of appearance (k index).
const lowsOf = (r, slot) => r.filter((x) => x >> 15 === slot).map((x) => x & 32767);

function sizeLimits(config) {
  const params = Dictionary.loadDirect(
    Dictionary.Keys.Int(32),
    Dictionary.Values.Cell(),
    config,
  );
  const s = params.get(43).beginParse();
  const tag = s.loadUint(8);
  assert(tag === 1 || tag === 2);
  return { maxMsgBits: s.loadUint(32), maxMsgCells: s.loadUint(32) };
}
function cellStats(roots) {
  const seen = new Set();
  let bits = 0;
  const walk = (c) => {
    const h = c.hash().toString("hex");
    if (seen.has(h)) return;
    seen.add(h);
    bits += c.bits.length;
    c.refs.forEach(walk);
  };
  roots.forEach(walk);
  return { cells: seen.size, bits };
}

async function rejects(promise, re) {
  await assert.rejects(promise, re);
}

async function suite(n, plan) {
  const config = Cell.fromBoc(fs.readFileSync("cfg.boc"))[0];
  const limits = sizeLimits(config);
  const chain = await Blockchain.create({ config });
  chain.now = 1797639788;
  chain.random = Buffer.alloc(32, 11 + n);
  const owner = await chain.treasury("owner"),
    a = await chain.treasury("first"),
    b = await chain.treasury("second"),
    stranger = await chain.treasury("stranger");
  const gens = [];
  for (let k = 0; k < n; k++) gens.push(await chain.treasury("generator-" + k));
  const queues = queuesFor(n);
  const init = await collection(owner.address, gens.map((g) => g.address), queues);

  // Deploy message limits: whole StateInit must fit one internal message.
  const stats = cellStats([init.code, init.data]);
  const queueCells = cellStats([init.data.refs[0].refs[2]]);
  assert(queueCells.cells > 120 * n, "queues of different generators must not share cells");
  assert(stats.cells < limits.maxMsgCells, `cells ${stats.cells}`);
  assert(stats.bits < limits.maxMsgBits, `bits ${stats.bits}`);
  async function deploy(data) {
    const state = { code: init.code, data },
      to = contractAddress(0, state);
    const { transactions } = await owner.send({ to, init: state, value: toNano("0.7"), body: Cell.EMPTY });
    assert(transactions[0].description.actionPhase.success, "deploy action phase");
    const tx = transactions.find((t) => t.inMessage?.info.dest?.equals?.(to));
    assert.equal(tx.description.computePhase.exitCode, 0);
    assert.equal((await chain.getContract(to)).accountState.type, "active");
    return to;
  }
  const to = await deploy(init.data);
  const deployBytes = init.data.toBoc().length + init.code.toBoc().length;

  const int = (v) => ({ type: "int", value: BigInt(v) });
  const get = async (t, name, items = []) =>
    (await chain.runGetMethod(t, name, items.map(int))).stackReader;
  const num = async (t, name, items) => (await get(t, name, items)).readNumber();
  assert.equal(BigInt(await num(to, "get_mint_price")), price);
  assert.equal(await num(to, "get_generator_count"), n);
  for (let k = 0; k < n; k++) {
    assert((await get(to, "get_generator", [k])).readAddress().equals(gens[k].address));
    for (const i of [0, 14, 15, 59]) {
      const theme = i >= 15 ? i + 3 : i;
      for (const p of [0, 4, 63])
        assert.equal(await num(to, "get_queue_seed", [k, theme, p]), queues[k][i][p]);
    }
  }

  let peak = 0;
  const shardOfAddress = (addr) => gens.findIndex((g) => g.address.equals(addr));
  async function send(wallet, t, theme, retry = null, exit = 0, value = price) {
    const body = beginCell().storeUint(retry === null ? MINT : RETRY, 32).storeUint(0, 64);
    if (retry === null) body.storeUint(theme, 8);
    else body.storeUint(retry, 64);
    const { transactions: txs } = await wallet.send({ to: t, value, body: body.endCell() });
    const tx = txs[1];
    assert.equal(tx.description.computePhase.exitCode, exit);
    if (exit) return;
    assert(!tx.description.aborted);
    peak = Math.max(peak, Number(tx.description.computePhase.gasUsed));
    const msg = tx.outMessages.get(0);
    const shard = shardOfAddress(msg.info.dest);
    assert(shard >= 0, "request must go to a generator");
    assert.equal(msg.info.value.coins, 7200000000n);
    const p = msg.body.beginParse();
    assert.equal(p.loadUint(32), REQUEST);
    const res = [p.loadUint(8), p.loadUint(19), p.loadUint(64), shard];
    assert.equal(p.remainingBits, 0);
    return res;
  }

  // Model of the expected routing and draw state.
  const total = new Map(),
    perShard = new Map(),
    seen = new Set(),
    history = [];
  let next = 0,
    transitions = 0;
  function expectOrder([th, r, k, shard]) {
    assert.equal(k, next++);
    const t = total.get(th) ?? 0;
    assert.equal(shard, t % n, `order ${k}: theme ${th} #${t} must go to shard ${t % n}`);
    total.set(th, t + 1);
    const sk = shard * 256 + th,
      j = perShard.get(sk) ?? 0;
    perShard.set(sk, j + 1);
    assert.equal(j, Math.floor(t / n));
    const q = row(queues, shard, th);
    const id = `${shard}:${th}:${r}`;
    assert(!seen.has(id), "duplicate seed " + id);
    seen.add(id);
    if (j < 64) assert.equal(q.indexOf(r) >> 2, j >> 2, "queue quartet");
    else {
      if (j === 64) transitions++;
      assert(!q.includes(r));
      const round = j >> 4,
        lows = lowsOf(q, r >> 15),
        kk = lows.indexOf(round);
      assert.equal(r & 32767, kk >= 0 ? kk : round);
    }
    history.push({ theme: th, seed: r, index: k, shard });
  }

  // 1. Scene only (auto coat): round robin per theme + coat balance.
  const coatCount = [0, 0, 0];
  for (let i = 0; i < plan.auto; i++) {
    const res = await send(i % 2 ? a : b, to, 134);
    assert.equal(Math.floor(res[0] / 3), 6);
    coatCount[res[0] % 3]++;
    assert(Math.max(...coatCount) - Math.min(...coatCount) <= 1, "coat balance");
    expectOrder(res);
    assert.equal(await num(to, "get_order_shard", [res[2]]), res[3]);
  }
  // 2. Explicit themes interleaved: every shard passes its first 64.
  for (let i = 0; i < plan.direct.count; i++) {
    const th = plan.direct.themes[i % plan.direct.themes.length];
    const res = await send(a, to, th);
    assert.equal(res[0], th);
    expectOrder(res);
  }
  for (const [th, t] of total) {
    assert.equal(await num(to, "get_issued", [th]), t);
    for (let s = 0; s < n; s++)
      assert.equal(await num(to, "get_shard_issued", [s, th]), perShard.get(s * 256 + th) ?? 0);
  }

  // 3. Retry goes to the very same generator with the same request.
  for (const h of [history[0], history[1], history.find((x) => x.shard === n - 1), history.at(-1)]) {
    const again = await send(stranger, to, 0, h.index);
    assert.deepEqual(again, [h.theme, h.seed, h.index, h.shard]);
  }
  await send(a, to, 0, next + 5, 405);

  // 4. Answers: only the routed generator with the exact theme/seed is accepted.
  const png = beginCell().storeBuffer(Buffer.from("not-a-real-png")).endCell();
  const answer = (h, over = {}) =>
    beginCell()
      .storeUint(PNG, 32)
      .storeUint(over.theme ?? h.theme, 8)
      .storeUint(over.seed ?? h.seed, 19)
      .storeUint(h.index, 64)
      .storeRef(png)
      .endCell();
  async function reply(wallet, body, exit) {
    const { transactions: txs } = await wallet.send({ to, value: toNano("0.5"), body });
    const tx = txs.find((t) => t.inMessage?.info.src?.equals?.(wallet.address) && t.inMessage.info.dest.equals(to));
    assert.equal(tx.description.computePhase.exitCode, exit);
    return { tx, txs };
  }
  await reply(stranger, beginCell().storeUint(PNG, 32).endCell(), 401);
  const delivered = [];
  for (const h of [history[0], history[1], history.find((x) => x.shard === n - 1)]) {
    if (delivered.includes(h)) continue;
    await reply(stranger, answer(h), 401);
    for (let w = 0; w < n; w++) if (w !== h.shard) await reply(gens[w], answer(h), 410);
    await reply(gens[h.shard], answer(h, { seed: h.seed ^ 1 }), 408);
    await reply(gens[h.shard], answer(h, { theme: h.theme === 0 ? 1 : h.theme - 1 }), 408);
    assert.equal(await num(to, "get_order_shard", [h.index]), h.shard);
    const { tx, txs } = await reply(gens[h.shard], answer(h), 0);
    assert.equal(tx.outMessagesCount, 1);
    const item = (await get(to, "get_nft_address_by_index", [h.index])).readAddress();
    const itx = txs.find((t) => t.inMessage?.info.dest?.equals?.(item));
    assert.equal(itx.description.computePhase.exitCode, 0);
    const ack = txs.find((t) => t.inMessage?.info.src?.equals?.(item) && t.inMessage.info.dest.equals(to));
    assert.equal(ack.description.computePhase.exitCode, 0);
    assert.equal((await get(to, "is_pending", [h.index])).readBoolean(), false);
    assert.equal(await num(to, "get_order_shard", [h.index]), -1);
    const data = await get(item, "get_nft_data");
    assert.equal(data.readNumber(), -1);
    assert.equal(data.readNumber(), h.index);
    assert(data.readAddress().equals(to));
    const buyer = h.index % 2 ? a : b;
    assert(data.readAddress().equals(h.index < plan.auto ? buyer.address : a.address));
    const meta = data.readCell().beginParse();
    assert.equal(meta.loadUint(8), 0);
    const fields = meta.loadDict(Dictionary.Keys.BigUint(256), Dictionary.Values.Cell());
    const str = (name) => {
      const s = fields.get(key(name)).beginParse();
      assert.equal(s.loadUint(8), 0);
      return s.loadStringTail();
    };
    const scene = poses[Math.floor(h.theme / 3)],
      coat = coats[h.theme % 3];
    assert.equal(str("name"), "Studio Cats #" + h.index);
    assert.equal(str("description"), "128x128 " + coat + " kitten, " + scene + ", seed " + h.seed);
    assert.deepEqual(
      JSON.parse(str("attributes")),
      Object.entries({ Seed: String(h.seed), Scene: scene, Coat: coat, Generator: String(h.shard) })
        .map(([trait_type, value]) => ({ trait_type, value })),
    );
    const img = fields.get(key("image_data")).beginParse();
    assert.equal(img.loadUint(8), 0);
    assert(img.loadRef().equals(png));
    // Late duplicates are ignored, from any generator; retry is gone.
    for (let w = 0; w < n; w++) {
      const late = await reply(gens[w], answer(h), 0);
      assert.equal(late.tx.outMessagesCount, 0);
    }
    await send(a, to, 0, h.index, 405);
    delivered.push(h);
  }

  // 5. Remaining limits of the mint entry point.
  await send(a, to, 134, null, 402, price - 1n);
  for (const bad of [15, 17, 63, 133, 149]) await send(a, to, bad, null, 404);
  await reply(stranger, beginCell().storeUint(0x41434b21, 32).storeUint(0, 64).storeUint(history[2].index, 64).endCell(), 401);
  await reply(stranger, beginCell().storeUint(0x12345678, 32).storeUint(0, 64).endCell(), 400);
  await reply(gens[0], beginCell().storeUint(0x57495448, 32).storeUint(0, 64).endCell(), 401);
  assert.equal((await get(to, "is_pending", [history[2].index])).readBoolean(), true);
  await reply(owner, beginCell().storeUint(0x57495448, 32).storeUint(0, 64).endCell(), 0);
  assert.equal((await chain.getContract(to)).balance, toNano("0.5"));

  // 6. Synthetic draw states: reserved-low swap and exhaustion per shard.
  function fixture(entries, totals) {
    const draws = Dictionary.empty(Dictionary.Keys.Uint(16), Dictionary.Values.BigUint(36));
    for (const [shard, theme, issued, taken] of entries)
      draws.set(shard * 256 + theme, (BigInt(issued) << 16n) + BigInt(taken));
    const tot = Dictionary.empty(Dictionary.Keys.Uint(8), Dictionary.Values.Uint(23));
    for (const [theme, t] of totals) tot.set(theme, t);
    const p = init.data.beginParse();
    return deploy(
      beginCell()
        .storeAddress(p.loadAddress())
        .storeUint(p.loadUint(64), 64)
        .storeCoins(p.loadCoins())
        .storeRef(p.loadRef())
        .storeBit(0)
        .storeDict(draws)
        .storeDict(tot)
        .endCell(),
    );
  }
  const last = n - 1;
  const q19 = row(queues, last, 19);
  const reserved = lowsOf(q19, 2);
  for (const [k, low] of reserved.entries()) {
    const issued = 16 * low + 15;
    const addr = await fixture([[last, 19, issued, 65535 ^ 4]], [[19, n * issued + last]]);
    const res = await send(a, addr, 19);
    assert.equal(res[3], last);
    assert.equal(res[1], (2 << 15) + k);
  }
  const end = await fixture(
    [[last, 19, 524287, 65534], [0, 19, 524288, 0]],
    [[19, n * 524287 + last]],
  );
  const [, lastSeed, , lastShard] = await send(b, end, 19);
  assert.equal(lastShard, last);
  assert(!q19.includes(lastSeed));
  assert.equal(await num(end, "get_issued", [19]), n * 524288);
  await send(a, end, 19, null, 406);
  // Other themes of the exhausted collection still work.
  assert.equal((await send(a, end, 20))[3], 0);

  // Constructor checks.
  const g = gens.map((x) => x.address);
  await rejects(collection(owner.address, [g[0], g[1], g[0]], queuesFor(3)), /duplicates/);
  await rejects(collection(owner.address, [g[0], new Address(g[0].workChain, Buffer.from(g[0].hash))], queuesFor(2)), /duplicates/);
  await rejects(collection(owner.address, [g[0]], queuesFor(1)), /2\.\.12/);
  await rejects(collection(owner.address, Array.from({ length: 13 }, (_, i) => new Address(0, Buffer.alloc(32, i))), queuesFor(13)), /2\.\.12/);
  await rejects(collection(owner.address, g.slice(0, 2), queuesFor(3)), /queues/);
  const broken = queuesFor(2);
  broken[1] = broken[1].map((r) => r.slice());
  broken[1][5][1] = broken[1][5][0];
  await rejects(collection(owner.address, g.slice(0, 2), broken), /queues\[1\]\[5\]/);

  return {
    generators: n,
    orders: history.length,
    unique: seen.size,
    coats: coatCount,
    shardsPastFirst64: transitions,
    retries: 4,
    delivered: delivered.length,
    swaps: reserved.length,
    exhausted: 406,
    peakMintGas: peak,
    deploy: { ...stats, bocBytes: deployBytes, ...limits },
  };
}

async function main() {
  const results = [];
  // n=2: 480 auto-coat orders = 80 per (shard, coat): every shard crosses 64.
  results.push(await suite(2, { auto: 480, direct: { themes: [21, 0], count: 2 * 2 * 66 } }));
  // n=12: 72 auto-coat orders, then two interleaved themes x 12 shards x 66.
  results.push(await suite(12, { auto: 72, direct: { themes: [21, 59], count: 2 * 12 * 66 } }));
  for (const r of results) console.log(r);
  for (const r of results) assert(r.shardsPastFirst64 >= r.generators * 2);
  console.log("fleet routing: OK");
}
main().catch((e) => {
  console.error(e.stack?.slice(0, 2000));
  process.exitCode = 1;
});
