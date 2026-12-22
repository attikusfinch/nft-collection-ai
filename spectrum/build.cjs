// Spectrum: one generator contract holding two complete Compact weight banks.
// Bank = (seed>>15)&1. The unchanged 19-bit seed then drives the selected bank
// exactly as in compact/sandbox. Pages (9-bit keys):
//   0          shared tables + conditions (first 2272 bytes, identical in both banks)
//   1..226     bank 0 pages 1..226 of Compact (networks, face correction, poses)
//   227..452   bank 1, same order (Compact page p -> p+226)
//   453..456   shared palette headers (Compact pages 227..230)
//   510, 511   two transient job slots (Compact used eight, 232..239)
// Usage: node spectrum/build.cjs [--src DIR] [--out DIR] [--first DIR] [--second DIR]
const fs = require("node:fs"), path = require("node:path"), assert = require("node:assert/strict");
const arg = (name, def) => {
  const i = process.argv.indexOf(name);
  return i < 0 ? def : path.resolve(process.argv[i + 1]);
};
const src = arg("--src", __dirname);
const dir = arg("--out", path.join(__dirname, "sandbox"));
const tpl = path.join(__dirname, "../compact/sandbox");
const BANK = 3069120, MODEL = 2781408, RESTORE = 287712, HEADER = 256 + 63 * 32;
const PAGES = 457, SHIFT = 226, PALETTES = 453, SLOT = 510, SLOTS = 2;
fs.mkdirSync(dir, { recursive: true });
const write = (file, s) => fs.writeFileSync(path.join(dir, file), s);
const read = file => fs.readFileSync(path.join(tpl, file), "utf8").replaceAll("\r", "");
const patch = (s, a, b, all = false) => {
  const v = all ? s.replaceAll(a, b) : s.replace(a, () => b);
  assert(v !== s, "template changed: " + String(a).slice(0, 80));
  return v;
};

function weights(folder) {
  const model = fs.readFileSync(path.join(folder, "model.bin"));
  const restore = fs.readFileSync(path.join(folder, "restore.bin"));
  assert.equal(model.length, MODEL, "model.bin");
  assert.equal(restore.length, RESTORE, "restore.bin");
  return Buffer.concat([model, restore]);
}
const first = arg("--first", null);
const bank0 = first ? weights(first) : fs.readFileSync(path.join(tpl, "student.bin"));
assert.equal(bank0.length, BANK, "first bank");
const bank1 = weights(arg("--second", src));
assert(bank0.subarray(0, HEADER).equals(bank1.subarray(0, HEADER)), "shared tables/conditions differ (first 2272 bytes)");
assert(!bank0.equals(bank1), "bank 1 equals bank 0");
write("student.bin", Buffer.concat([bank0, bank1]));

for (const name of ["catalog.cjs", "cfg.boc", "Collection.tolk", "collection.cjs", "format.cjs", "indexed-png.cjs",
  "Item.tolk", "kernels.cjs", "mint.cjs", "palette.cjs", "palettes.json"])
  fs.copyFileSync(path.join(tpl, name), path.join(dir, name));
for (const name of ["infer.cjs", "expected.bin", "keys.json", "check.cjs"]) {
  const from = path.join(src, name);
  if (fs.existsSync(from)) fs.copyFileSync(from, path.join(dir, name));
  else if(name!=="expected.bin") throw Error("Required source missing: " + name);
}

// Contract.
let g = read("Generate.tolk");
g = patch(g, "type Pages = map<uint8, cell>", "type Pages = map<uint8, cell>\ntype Model = map<uint9, cell>");
g = patch(g, "    count: uint8\n    expected: uint256\n    mask: uint256\n    pages: Pages",
  "    count: uint16\n    expected: uint256\n    mask: uint256\n    pages: Model");
g = patch(g, "// Jobs occupy one of eight transient slots", "// Jobs occupy one of two transient slots");
g = patch(g, "state.count < 231", "state.count < " + PAGES);
g = patch(g, "state.pages.set(state.count, req.loadRef());", "state.pages.set(state.count as uint9, req.loadRef());");
g = patch(g, "state.count == 231", "state.count == " + PAGES);
g = patch(g, "attempt<8)", "attempt<" + SLOTS + ")");
g = patch(g, "val candidate=232+((query+attempt)&7);", "val candidate=" + SLOT + "+((query+attempt)&" + (SLOTS - 1) + ");");
g = patch(g, "slot=req.loadUint(8);\n            assert (slot>=232 && slot<240) throw 401;",
  "slot=req.loadUint(9);\n            assert (slot>=" + SLOT + " && slot<" + (SLOT + SLOTS) + ") throw 401;");
g = patch(g, "storeUint(slot,8)", "storeUint(slot,9)");
g = patch(g, "val h=dense4(input,state.pages.mustGet(1+82*mode),8,mask);",
  "val shift=" + SHIFT + "*((seed>>15)&1);\n        val h=dense4(input,state.pages.mustGet(shift+1+82*mode),8,mask);");
g = patch(g, "state.pages.mustGet(2+82*mode)", "state.pages.mustGet(shift+2+82*mode)");
g = patch(g, "val index=20*(ordinal/15)+82*(j.seed>>18);",
  "val shift=" + SHIFT + "*((j.seed>>15)&1);\n        val index=shift+20*(ordinal/15)+82*(j.seed>>18);");
g = patch(g, "state.pages.mustGet(167+ordinal),state.pages.mustGet(165),state.pages.mustGet(166)",
  "state.pages.mustGet(shift+167+ordinal),state.pages.mustGet(shift+165),state.pages.mustGet(shift+166)");
g = patch(g, "state.pages.mustGet(227 + light(j.seed))", "state.pages.mustGet(" + PALETTES + " + light(j.seed))");
assert(!/(?<!shift\+)\b(231|232|240|227|165|166|167)\b/.test(g.replace(/fun crcTable[^\n]*/, "")), "stale page constant");
write("Generate.tolk", g);

// Page builder.
let m = read("model.cjs");
m = patch(m, 'const data = fs.readFileSync("student.bin");\nlet at = 256 + 63 * 32;',
  `const BANK = ${BANK}, HEADER = ${HEADER};
const full = fs.readFileSync("student.bin");
if (full.length !== 2 * BANK) throw Error("student size");
const banks = [full.subarray(0, BANK), full.subarray(BANK)];
if (!banks[0].subarray(0, HEADER).equals(banks[1].subarray(0, HEADER))) throw Error("shared header");
let data = banks[0];
let at = HEADER;`);
m = patch(m, /const halves = \[\[.*\]\];\n/, "");
m = patch(m, 'const hidden=matrix(1,80,64,true), correction=matrix(1,64,64,true);\nif(at+480*577 !== data.length) throw Error("student size");',
  `let halves, hidden, correction;
// Re-create the Compact layout for one bank. Matrix closures read \`data\` lazily.
function layout(bank) {
  data = banks[bank];
  at = HEADER;
  halves = [0, 1].map(() => [matrix(1,64,128), matrix(1,128,128), matrix(4,128,128), matrix(4,256,1024), matrix(4,256,128,true), matrix(4,128,64,true), matrix(4,64,64,true)]);
  hidden = matrix(1,80,64,true);
  correction = matrix(1,64,64,true);
  if (at + 480 * 577 !== data.length) throw Error("bank size");
}
layout(0);`);
m = patch(m, "  for(const networks of halves){", "  for(const spectrum of [0,1]){\n  layout(spectrum);\n  for(const networks of halves){");
m = patch(m, "    pages.push(beginCell().storeDict(poses).endCell());\n  }\n",
  "    pages.push(beginCell().storeDict(poses).endCell());\n  }\n  }\n  data = banks[0];\n");
m = patch(m, "if (pages.length !== 231)", "if (pages.length !== " + PAGES + ")");
m = patch(m, "  const dict = Dictionary.empty(\n    Dictionary.Keys.Uint(8),", "  const dict = Dictionary.empty(\n    Dictionary.Keys.Uint(9),");
m = patch(m, "    .storeUint(0, 8)\n    .storeUint(hash, 256)", "    .storeUint(0, 16)\n    .storeUint(hash, 256)");
m = patch(m, "    .storeUint(pages.length, 8)", "    .storeUint(pages.length, 16)");
m = patch(m, "module.exports = { build };", "module.exports = { build, PAGES: " + PAGES + ", SLOTS: [" + SLOT + "," + (SLOT + 1) + "] };");
write("model.cjs", m);

// Rent check: count is uint16, page keys are uint9, palettes are still the last four pages.
let s = read("storage.cjs");
s = patch(s, "const count = data.loadUint(8);", "const count = data.loadUint(16);");
s = patch(s, "    Dictionary.Keys.Uint(8),\n    Dictionary.Values.Cell(),\n  );\n  for (let i = count - 4",
  "    Dictionary.Keys.Uint(9),\n    Dictionary.Values.Cell(),\n  );\n  for (let i = count - 4");
s = patch(s, ".storeUint(count - 4, 8)", ".storeUint(count - 4, 16)");
s = patch(s, "  console.log(usage);", "  console.log(usage);\n  assert(Number(usage.cells) < 65536, \"account state exceeds 65536 cells\");");
write("storage.cjs", s);

// Generator test: report the bank and enforce the account cell limit.
let t = read("test.cjs");
t = patch(t, '  console.log("ready", size);', '  console.log("ready", size);\n  assert(Number(size.cells) < 65536, "account state exceeds 65536 cells");');
t = patch(t, "      seed,\n      cost,", "      seed,\n      bank: (seed >> 15) & 1,\n      cost,");
write("test.cjs", t);

// Saturated slots: both slots preoccupied, every step must use the message fallback.
const o = patch(patch(patch(patch(t, "const { init, ready, uploads, address: to } = await build();", `
  const { init, ready:empty, uploads, address:to } = await build();
  const { Dictionary }=require("@ton/core");
  const s=empty.beginParse(),prefix=s.loadBits(16+256+256);
  const pages=s.loadDict(Dictionary.Keys.Uint(9),Dictionary.Values.Cell());
  for(const i of require("./model.cjs").SLOTS)pages.set(i,beginCell().storeUint(i,9).endCell());
  const ready=beginCell().storeBits(prefix).storeDict(pages).endCell();`),
  "const response = steps.at(-1)", `assert.equal(steps.length,103);
    for(const t of steps.slice(1))assert.equal(t.inMessage.body.beginParse().loadUint(32),0x434f4e54);
    const response = steps.at(-1)`),
  '"samples/" + i + ".png"', '"samples/overflow-" + i + ".png"'),
  '"warm-"+samples[0].i+".json"', '"overflow-"+samples[0].i+".json"');
write("overflow.cjs", "// Both job slots occupied: node overflow.cjs --warm <i>.\n" + o);
console.log("spectrum sandbox written to", dir);
