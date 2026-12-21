const { Cell, Dictionary, beginCell, toNano } = require("@ton/core");
const { runTolkCompiler } = require("@ton/tolk-js");
const fs = require("node:fs"),
  { createHash } = require("node:crypto");
const key = (name) =>
  BigInt("0x" + createHash("sha256").update(name).digest("hex"));

const price = toNano("1.75");
async function compile(name) {
  const r = await runTolkCompiler({
    entrypointFileName: name + ".tolk",
    fsReadCallback: (p) => fs.readFileSync(p, "utf8"),
  });
  if (r.status === "error") throw Error(r.message);
  return Cell.fromBase64(r.codeBoc64);
}
async function collection(owner, gen) {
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
  return {
    code: await compile("Collection"),
    data: beginCell()
      .storeAddress(owner)
      .storeAddress(gen)
      .storeUint(0, 64)
      .storeCoins(price)
      .storeRef(await compile("Item"))
      .storeRef(meta)
      .storeBit(0)
      .storeBit(0)
      .endCell(),
  };
}

module.exports = { collection, key, price };
