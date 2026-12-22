// Adds an admin-only withdrawal to a generator freshly written by spectrum/build.cjs.
// Usage: require("./generator-admin.cjs")(dir), once per build.
const fs = require("node:fs"), path = require("node:path"), assert = require("node:assert/strict");

module.exports = function (dir) {
  const out = {};
  // Every pattern must occur exactly once. Files are written only if all patches fit.
  const patch = (file, ...edits) => {
    let s = fs.readFileSync(path.join(dir, file), "utf8").replaceAll("\r", "");
    for (const [a, b] of edits) {
      assert.equal(s.split(a).length, 2, file + ": template changed: " + a.slice(0, 80));
      s = s.replace(a, () => b);
    }
    out[file] = s;
  };

  patch("Generate.tolk",
    ["type Model = map<uint9, cell>\n", `type Model = map<uint9, cell>

// Kept for storage rent. Not a reserve for unfinished jobs: their value travels in messages.
const STORAGE_RESERVE = 1000000000
`],
    ["    mask: uint256\n    pages: Model", "    mask: uint256\n    admin: address\n    pages: Model"],
    ["    assert (state.count == 457) throw 409;\n", `    if (op == 0x57495448) {
        req.loadUint(64);
        req.assertEnd();
        assert (in.senderAddress == state.admin) throw 401;
        assert (contract.getOriginalBalance() > STORAGE_RESERVE) throw 402;
        reserveGramsOnBalance(STORAGE_RESERVE, RESERVE_MODE_EXACT_AMOUNT | RESERVE_MODE_BOUNCE_ON_ACTION_FAIL);
        createMessage({bounce: BounceMode.NoBounce, dest: state.admin, value: 0})
            .send(SEND_MODE_CARRY_ALL_BALANCE | SEND_MODE_BOUNCE_ON_ACTION_FAIL);
        return;
    }
    assert (state.count == 457) throw 409;
`],
    ["fun onBouncedMessage(_in: InMessageBounced) {}", `fun onBouncedMessage(_in: InMessageBounced) {}

get fun get_admin(): address { return Store.fromCell(contract.getData()).admin; }
get fun get_upload_count(): int { return Store.fromCell(contract.getData()).count; }
`]);

  patch("model.cjs",
    ["const { Cell, beginCell, Dictionary, contractAddress } =", "const { Address, Cell, beginCell, Dictionary, contractAddress } ="],
    ["async function build() {\n", `// The admin is part of the initial state, so it also determines the generator address.
async function build(adminAddress) {
  const admin = typeof adminAddress === "string" ? Address.parse(adminAddress) : adminAddress;
  if (!Address.isAddress(admin) || admin.hash.every((b) => b === 0))
    throw Error("build(adminAddress): a real admin address is required");
`],
    ["    .storeUint(mask, 256)\n    .storeBit(0)", "    .storeUint(mask, 256)\n    .storeAddress(admin)\n    .storeBit(0)"],
    ["    .storeUint(mask, 256)\n    .storeDict(dict)", "    .storeUint(mask, 256)\n    .storeAddress(admin)\n    .storeDict(dict)"]);

  patch("test.cjs",
    ["const { Cell, beginCell, toNano, fromNano } =", "const { Address, Cell, beginCell, toNano, fromNano } ="],
    ['const { build } = require("./model.cjs");\n', `const { build } = require("./model.cjs");
// Sandbox only: nobody holds a key for this address. Never deploy with it.
const LOCAL_ADMIN = new Address(0, require("node:crypto").createHash("sha256").update("prism local sandbox admin").digest());
`],
    ["await build();", "await build(LOCAL_ADMIN);"],
    ["module.exports = { verify, check };", "module.exports = { verify, check, LOCAL_ADMIN };"]);

  patch("storage.cjs",
    ['const { check } = require("./test.cjs");', 'const { check, LOCAL_ADMIN } = require("./test.cjs");'],
    ["await build();", "await build(LOCAL_ADMIN);"],
    ["  const mask = data.loadUintBig(256);\n", "  const mask = data.loadUintBig(256);\n  const admin = data.loadAddress();\n"],
    ["    .storeUint(mask, 256)\n", "    .storeUint(mask, 256)\n    .storeAddress(admin)\n"]);

  patch("overflow.cjs",
    ['const { build } = require("./model.cjs");\n', 'const { build } = require("./model.cjs");\nconst { LOCAL_ADMIN } = require("./test.cjs");\n'],
    ["await build();", "await build(LOCAL_ADMIN);"],
    // The prefix now ends with a 267-bit standard address.
    ["s.loadBits(16+256+256)", "s.loadBits(16+256+256+267)"]);

  patch("mint.cjs",
    ['const { verify, check } = require("./test.cjs");', 'const { verify, check, LOCAL_ADMIN } = require("./test.cjs");'],
    ["await build();", "await build(LOCAL_ADMIN);"]);

  for (const [file, s] of Object.entries(out)) fs.writeFileSync(path.join(dir, file), s);
};
