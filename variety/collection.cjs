const { Cell, Dictionary, beginCell, toNano } = require("@ton/core");
const { runTolkCompiler } = require("@ton/tolk-js");
const fs = require("node:fs"),
  path = require("node:path"),
  { createHash } = require("node:crypto");
const key = (name) =>
  BigInt("0x" + createHash("sha256").update(name).digest("hex"));

const price = toNano("7.50");
async function compile(name) {
  const r = await runTolkCompiler({
    entrypointFileName: name + ".tolk",
    fsReadCallback: (p) => fs.readFileSync(p, "utf8"),
  });
  if (r.status === "error") throw Error(r.message);
  return Cell.fromBase64(r.codeBoc64);
}

// Checks queue.json guarantees and encodes theme queues as stored on chain:
// order = 64 x (slot:4, k:2) bits; reserved cell = 16 x 4 x uint15 low parts,
// k = order of appearance of that low part within its slot.
function encodeQueue(queue) {
  if (!Array.isArray(queue) || queue.length !== 60)
    throw Error("queue.json: expected 60 theme queues");
  const value = {
    serialize: (v, b) => b.storeBits(v.order).storeRef(v.reserved),
    parse: (s) => ({ order: s.loadBits(384), reserved: s.loadRef() }),
  };
  const dict = Dictionary.empty(Dictionary.Keys.Uint(8), value);
  queue.forEach((seeds, t) => {
    if (!Array.isArray(seeds) || seeds.length !== 64)
      throw Error(`queue.json[${t}]: expected 64 seeds`);
    const lows = Array.from({ length: 16 }, () => []);
    const order = beginCell();
    for (const seed of seeds) {
      if (!Number.isInteger(seed) || seed < 0 || seed >= 1 << 19)
        throw Error(`queue.json[${t}]: bad seed ${seed}`);
      const slot = seed >> 15,
        low = seed & 32767;
      if (low < 4 || lows[slot].includes(low) || lows[slot].length === 4)
        throw Error(`queue.json[${t}]: seed ${seed} breaks slot rules`);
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

async function collection(owner, gen, mintPrice = price, metadata = {name:"Studio Cats | TON Sandbox"}, source = {}) {
  const compileFile = source.compile ?? compile;
  const fields = Dictionary.empty(
    Dictionary.Keys.BigUint(256),
    Dictionary.Values.Cell(),
  );
  for (const [name, value] of Object.entries(metadata)) {
    fields.set(key(name), beginCell().storeUint(0, 8).storeStringTail(value).endCell());
  }
  const meta = beginCell().storeUint(0, 8).storeDict(fields).endCell();
  const queue = encodeQueue(
    source.queue ?? JSON.parse(fs.readFileSync(path.join(__dirname, "queue.json"), "utf8")),
  );
  return {
    code: await compileFile("Collection"),
    data: beginCell()
      .storeAddress(owner)
      .storeAddress(gen)
      .storeUint(0, 64)
      .storeCoins(mintPrice)
      .storeRef(await compileFile("Item"))
      .storeRef(beginCell().storeRef(meta).storeDict(queue))
      .storeUint(0, 32) // acknowledged items
      .storeBit(0)
      .storeBit(0)
      .endCell(),
  };
}

module.exports = { collection, key, price };
