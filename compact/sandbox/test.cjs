const fs = require("node:fs"),
  assert = require("node:assert/strict");
const { Blockchain, createShardAccount } = require("@ton/sandbox");
const { Cell, beginCell, toNano, fromNano } = require("@ton/core");
const { inflateSync, crc32 } = require("node:zlib");
const { build } = require("./model.cjs");
function verify(png, theme, mode = "color", light = 0) {
  const depth = { color: 8, gray8: 8, gray4: 4, mono: 1 }[mode],
    line = 1 + 16 * depth;
  assert.equal(png.subarray(0, 8).toString("hex"), "89504e470d0a1a0a");
  let pos = 8,
    pixels;
  for (let name of mode === "color"
    ? ["IHDR", "PLTE", "IDAT", "IEND"]
    : ["IHDR", "IDAT", "IEND"]) {
    const n = png.readUInt32BE(pos);
    pos += 4;
    const part = png.subarray(pos, pos + n + 4);
    assert.equal(part.subarray(0, 4).toString(), name);
    assert.equal(crc32(part), png.readUInt32BE(pos + n + 4), name);
    if (name === "IHDR")
      assert.equal(
        part.subarray(4).toString("hex"),
        "0000008000000080" +
          Buffer.of(depth, mode === "color" ? 3 : 0, 0, 0, 0).toString("hex"),
      );
    if (name === "PLTE")
      assert(
        part
          .subarray(4)
          .equals(Buffer.from(require("./palette.cjs")(theme, light))),
      );
    if (name === "IDAT") {
      const raw = inflateSync(part.subarray(4));
      assert.equal(raw.length, 128 * line);
      pixels = Buffer.concat(
        Array.from({ length: 128 }, (_, i) => {
          assert.equal(raw[i * line], 0);
          return raw.subarray(i * line + 1, (i + 1) * line);
        }),
      );
    }
    pos += n + 8;
  }
  assert.equal(pos, png.length);
  return pixels;
}
function check(txs) {
  for (let [i, t] of txs.entries()) {
    let d = t.description;
    if (d.aborted)
      throw Error(
        "tx " +
          i +
          " exit " +
          d.computePhase.exitCode +
          " gas " +
          d.computePhase.gasUsed +
          " action " +
          d.actionPhase?.resultCode,
      );
  }
}
async function run() {
  const { init, ready, uploads, address: to } = await build();
  const bc = await Blockchain.create({
    config: Cell.fromBoc(fs.readFileSync("cfg.boc"))[0],
  });
  bc.now = 1797639788;
  bc.random = Buffer.alloc(32, 12);
  const user = await bc.treasury("test");
  const balance = async (a) => (await bc.getContract(a)).balance;
  let dep = null;
  if (process.argv.includes("--warm")) {
    await bc.setShardAccount(
      to,
      createShardAccount({
        address: to,
        code: init.code,
        data: ready,
        balance: toNano("2"),
      }),
    );
  } else {
    const before = await balance(user.address);
    check(
      (await user.send({ to, init, value: toNano("1"), body: Cell.EMPTY }))
        .transactions,
    );
    for (const [i, body] of uploads.entries()) {
      check(
        (await user.send({ to, body, value: toNano("0.085") })).transactions,
      );
      if (i % 32 === 0) console.log("upload", i);
    }
    dep = {
      fees: fromNano(
        before - (await balance(user.address)) - (await balance(to)),
      ),
      reserve: fromNano(await balance(to)),
      pages: uploads.length,
    };
    console.log(dep);
  }
  const deployed = await bc.getContract(to);
  assert(deployed.accountState.state.data.equals(ready));
  const size = deployed.account.account.storageStats.used;
  console.log("ready", size);
  const keys = require("./keys.json"),
    truth = fs.readFileSync("expected.bin");

  const ids = process.argv.filter((x) => /^\d+$/.test(x)).map(Number);
  const samples = [];
  for (const i of process.argv.includes("--upload") ? [] : (ids.length ? ids : [0, 1, 2, 7])) {
    const [theme, seed] = keys[i];
    const light = require("./catalog.cjs")().light(seed);
    const body = beginCell()
      .storeUint(0x41555241, 32)
      .storeUint(theme, 8)
      .storeUint(seed, 19)
      .endCell();
    const before = await balance(user.address),
      held = await balance(to);
    const now = Date.now();
    const { transactions: txs } = await user.send({
      to,
      body,
      value: toNano("7.20"),
    });
    const steps = txs.filter((t) => t.inMessage?.info.dest?.equals(to));
    const gas = steps.map((t) => Number(t.description.computePhase.gasUsed));
    console.log(
      "elapsed",
      Date.now() - now,
      "steps",
      steps.length,
      "peak",
      Math.max(...gas),
      "start",
      gas.slice(0, 6),
      "end",
      gas.slice(-5),
    );
    check(txs);
    const response = steps.at(-1).outMessages.get(0);
    assert(response.info.dest.equals(user.address));
    const s = response.body.beginParse();
    assert.equal(s.loadUint(32), 0x504e4721);
    assert.equal(s.loadUint(8), theme);
    assert.equal(s.loadUint(19), seed);
    assert.equal(s.loadUint(64), 0);
    let snake = s.loadRef(),
      parts = [];
    while (snake) {
      const p = snake.beginParse();
      parts.push(p.loadBuffer(p.remainingBits / 8));
      snake = snake.refs[0];
    }
    const png = Buffer.concat(parts),
      pixels = verify(png, theme, "color", light);
    const target = truth.subarray(i * 16384, (i + 1) * 16384);
    const bad = pixels.findIndex((v, j) => target[j] !== v);
    assert.equal(
      bad,
      -1,
      "pixel " + bad + " got " + pixels[bad] + " expected " + target[bad],
    );
    assert((await bc.getContract(to)).accountState.state.data.equals(ready), "temporary job left behind");
    const cost = fromNano(before - (await balance(user.address)));
    const delta = fromNano((await balance(to)) - held);
    assert.equal(delta, "0");
    assert(+cost < 7.20 && Math.max(...gas) < 1000000);
    fs.mkdirSync("samples", { recursive: true });
    fs.writeFileSync("samples/" + i + ".png", png);
    const r = {
      i,
      theme,
      light,
      seed,
      cost,
      delta,
      refund: fromNano(response.info.value.coins),
      count: steps.length,
      gas: gas.reduce((a, b) => a + b, 0),
      peak: Math.max(...gas),
    };
    console.log(r);
    samples.push(r);
  }
  fs.writeFileSync(
    dep ? "results.json" : "warm-"+samples[0].i+".json",
    JSON.stringify(
      { dep, bytes: ready.toBoc().length, cells: Number(size.cells), samples },
      null,
      2,
    ),
  );
}
module.exports = { verify, check };
if (require.main === module)
  run().catch((e) => {
    console.error(e.stack?.slice(0, 1500));
    process.exitCode = 1;
  });
