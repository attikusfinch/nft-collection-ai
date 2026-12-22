const { Address, Cell, Dictionary, beginCell, toNano } = require("@ton/core");
const { runTolkCompiler } = require("@ton/tolk-js");
const fs = require("node:fs"),
  { createHash } = require("node:crypto");
const key = (name) =>
  BigInt("0x" + createHash("sha256").update(name).digest("hex"));

const price = toNano("7.50");
const MIN_GENERATORS = 2,
  MAX_GENERATORS = 12;
async function compile(name) {
  const r = await runTolkCompiler({
    entrypointFileName: name + ".tolk",
    fsReadCallback: (p) => fs.readFileSync(p, "utf8"),
  });
  if (r.status === "error") throw Error(r.message);
  return Cell.fromBase64(r.codeBoc64);
}

const queueValue = {
  serialize: (v, b) => b.storeBits(v.order).storeRef(v.reserved),
  parse: (s) => ({ order: s.loadBits(384), reserved: s.loadRef() }),
};

// Checks the guarantees of one generator's queue (same form as
// variety/queue.json) and encodes its theme queues as stored on chain:
// order = 64 x (slot:4, k:2) bits; reserved cell = 16 x 4 x uint15 low parts,
// k = order of appearance of that low part within its slot.
function encodeQueue(queue, label) {
  if (!Array.isArray(queue) || queue.length !== 60)
    throw Error(`${label}: expected 60 theme queues`);
  const dict = Dictionary.empty(Dictionary.Keys.Uint(8), queueValue);
  queue.forEach((seeds, t) => {
    if (!Array.isArray(seeds) || seeds.length !== 64)
      throw Error(`${label}[${t}]: expected 64 seeds`);
    const lows = Array.from({ length: 16 }, () => []);
    const order = beginCell();
    for (const seed of seeds) {
      if (!Number.isInteger(seed) || seed < 0 || seed >= 1 << 19)
        throw Error(`${label}[${t}]: bad seed ${seed}`);
      const slot = seed >> 15,
        low = seed & 32767;
      if (low < 4 || lows[slot].includes(low) || lows[slot].length === 4)
        throw Error(`${label}[${t}]: seed ${seed} breaks slot rules`);
      order.storeUint(slot, 4).storeUint(lows[slot].length, 2);
      lows[slot].push(low);
    }
    const reserved = beginCell();
    for (const l of lows) for (const low of l) reserved.storeUint(low, 15);
    dict.set(t, {
      order: order.endCell().beginParse().loadBits(384),
      reserved: reserved.endCell(),
    });
  });
  return dict;
}

// owner: Address; generators: Address[] (2..12, distinct); queues: one
// variety-style queue (60 x 64 seeds) per generator, in the same order.
// Generator k is shard k in orders, requests and the "Generator" attribute.
async function collection(owner, generators, queues) {
  if (!Address.isAddress(owner)) throw Error("owner: expected Address");
  if (
    !Array.isArray(generators) ||
    generators.length < MIN_GENERATORS ||
    generators.length > MAX_GENERATORS
  )
    throw Error(
      `generators: expected ${MIN_GENERATORS}..${MAX_GENERATORS} addresses`,
    );
  generators.forEach((g, k) => {
    if (!Address.isAddress(g)) throw Error(`generators[${k}]: expected Address`);
    const j = generators.findIndex((h) => h.equals(g));
    if (j !== k)
      throw Error(`generators[${k}]: duplicates generators[${j}] ${g}`);
  });
  if (!Array.isArray(queues) || queues.length !== generators.length)
    throw Error(`queues: expected ${generators.length} queues, one per generator`);

  const shardValue = {
    serialize: (v, b) => b.storeAddress(v.generator).storeDict(v.queue),
    parse: (s) => ({
      generator: s.loadAddress(),
      queue: s.loadDict(Dictionary.Keys.Uint(8), queueValue),
    }),
  };
  const shards = Dictionary.empty(Dictionary.Keys.Uint(8), shardValue);
  const index = Dictionary.empty(
    Dictionary.Keys.Address(),
    Dictionary.Values.Uint(8),
  );
  generators.forEach((generator, k) => {
    shards.set(k, { generator, queue: encodeQueue(queues[k], `queues[${k}]`) });
    index.set(generator, k);
  });

  const fields = Dictionary.empty(
    Dictionary.Keys.BigUint(256),
    Dictionary.Values.Cell(),
  );
  fields.set(
    key("name"),
    beginCell()
      .storeUint(0, 8)
      .storeStringTail("Studio Cats | TON Sandbox")
      .endCell(),
  );
  const meta = beginCell().storeUint(0, 8).storeDict(fields).endCell();
  const fixed = beginCell()
    .storeRef(meta)
    .storeRef(await compile("Item"))
    .storeUint(generators.length, 8)
    .storeDict(shards)
    .storeDict(index)
    .endCell();
  return {
    code: await compile("Collection"),
    data: beginCell()
      .storeAddress(owner)
      .storeUint(0, 64)
      .storeCoins(price)
      .storeRef(fixed)
      .storeBit(0) // pending
      .storeBit(0) // draws
      .storeBit(0) // totals
      .endCell(),
  };
}

module.exports = { collection, key, price };
