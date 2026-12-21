// Same contract and all model pages, eight preoccupied slots, same input as warm-0.
const fs=require("node:fs");
const path=require("node:path");
const assert=require("node:assert/strict");
const dir=path.join(__dirname,"sandbox");
const script=fs.readFileSync(path.join(dir,"test.cjs"),"utf8")
  .replace("const { init, ready, uploads, address: to } = await build();",`
  const { init, ready:empty, uploads, address:to } = await build();
  const { Dictionary }=require("@ton/core");
  const s=empty.beginParse(),prefix=s.loadBits(520);
  const pages=s.loadDict(Dictionary.Keys.Uint(8),Dictionary.Values.Cell());
  for(let i=232;i<240;i++)pages.set(i,beginCell().storeUint(i,8).endCell());
  const ready=beginCell().storeBits(prefix).storeDict(pages).endCell();`)
  .replace("const response = steps.at(-1)",`assert.equal(steps.length,103);
    for(const t of steps.slice(1))assert.equal(t.inMessage.body.beginParse().loadUint(32),0x434f4e54);
    const response = steps.at(-1)`)
  .replace('"samples/" + i + ".png"','"samples/overflow.png"')
  .replace('"warm-"+samples[0].i+".json"','"overflow.json"');
assert(script.includes("storeBits(prefix)") && script.includes("0x434f4e54") && script.includes("overflow.json"));
const file=path.join(dir,"overflow.cjs");
fs.writeFileSync(file,script);
assert.equal(require("node:child_process").spawnSync(process.execPath,[file,"--warm","0"],{cwd:dir,stdio:"inherit"}).status,0);
assert(fs.readFileSync(path.join(dir,"samples/overflow.png")).equals(fs.readFileSync(path.join(dir,"samples/0.png"))));
