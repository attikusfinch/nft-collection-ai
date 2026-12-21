const fs = require("fs"),
  assert = require("node:assert/strict"),
  { reference } = require("./mint.cjs"),
  { verify } = require("./test.cjs");
const keys = require("./keys.json"),
  truth = fs.readFileSync("expected.bin");
const indexedPng = require("./indexed-png.cjs");
const palette = require("./palette.cjs");
assert.equal(require("./format.cjs").mode, "color");
if (fs.existsSync("mint.json"))
  assert.equal(require("./mint.json").format, "color");
const { light, count, parse, scenes } = require("./catalog.cjs")();
assert.equal(keys.length, 960);
assert.equal(truth.length,960*16384);
const used=new Set(keys.map(([theme,seed])=>theme*16+(seed>>>15)));
assert.equal(used.size,960);
assert.equal(keys[0][1],0);
assert.equal(keys.at(-1)[1],524287);
const prev=fs.readFileSync("../../compact/sandbox/expected.bin");
const oldKeys=require("../../compact/sandbox/keys.json");
assert.deepEqual(keys,oldKeys);
let changed=0;
assert.equal(scenes.filter(Boolean).length, 20);
assert.equal(parse("cat pirate").request, 134);
assert.equal(parse("чёрный кот пират").request, 19);
assert.equal(parse("cat pirate zombie"), null);
assert.throws(() => reference(21, 524288));
assert.throws(() => reference(19, 524288));
for (let i = 0; i < scenes.length; i++)
  if (scenes[i]) assert.equal(parse(scenes[i][1]).scene, i);

for (let t of [15, 16, 17]) {
  assert.throws(() => palette(t));
  assert.throws(() => reference(t, 1));
}
for (let i = 0; i < keys.length; i++) {
  const [theme, seed] = keys[i],
    indices = truth.subarray(i * 16384, (i + 1) * 16384);
  assert(reference(theme, seed).equals(indices), "Mismatch " + i);
  const equal=indices.equals(prev.subarray(i*16384,(i+1)*16384));
  if((seed&32768)===0) assert(equal,"Original bank changed at "+i);
  else changed+=Number(!equal);
  assert(seed < 32768 * count(theme));
  const level = light(seed);
  const png = Buffer.from(indexedPng(indices, palette(theme, level)));
  assert(verify(png, theme, "color", level).equals(indices));
}
assert.equal(changed,480);
console.log(keys.length, "inferences match PyTorch, full-frame color verified");
for (const [report, path] of [
  ["results.json", "samples/"],
  ...fs.readdirSync(".").filter(n=>/^warm-[0-9]+[.]json$/.test(n)).map(n=>[n,"samples/"]),
  ["mint.json", "mint.png"],
  ...fs
    .readdirSync(".")
    .filter((n) => /^mint-\d+\.json$/.test(n))
    .map((n) => [n, n.replace(".json", ".png")]),
])
  if (fs.existsSync(report)) {
    const json = require("./" + report);
    for (const item of json.samples ?? [json]) {
      const png = fs.readFileSync(
        item.i === undefined ? path : path + item.i + ".png",
      );
      const actual = verify(png, item.theme, item.format, item.light);
      if ((item.format ?? "color") === "color")
        assert(png.equals(indexedPng(actual, palette(item.theme, item.light))));
      const depth = { gray4: 4, mono: 1 }[item.format] || 8;
      assert(
        actual.equals(
          require("./format.cjs").pack(reference(item.theme, item.seed), depth),
        ),
      );
      assert(item.peak < 1000000 && Number(item.spent ?? item.cost) < 10);
    }
    console.log(report, "verified");
  }