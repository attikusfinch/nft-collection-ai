// Run the generator with the exact scene and seed from a previous mint.
// The collection draws fresh randomness at its new address, so entropy alone is insufficient.
const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const dest = path.join(__dirname, "sandbox");
const name = process.argv[2];
assert(["mint","mint-135"].includes(name));
const code = fs.readFileSync(path.join(dest,"test.cjs"),"utf8");
const script = code
  .replace('const [theme, seed] = keys[i];',`const {theme,seed}=require("../../accelerated/${name}.json");`)
  .replace('const target = truth.subarray(i * 16384, (i + 1) * 16384);',
    `const old=fs.readFileSync("../../accelerated/${name}.png");
     assert(png.equals(old),"PNG byte mismatch");
     const target=verify(old,theme,"color",light);`)
  .replace('"samples/" + i + ".png"',`"samples/${name}.png"`)
  .replace('"warm-"+samples[0].i+".json"',`"replay-${name}.json"`);
assert(script.includes("PNG byte mismatch") && script.includes("replay-"));
const file = path.join(dest,"replay-"+name+".cjs");
fs.writeFileSync(file,script);
const p=require("node:child_process").spawnSync(process.execPath,[file,"--warm","0"],{cwd:dest,stdio:"inherit"});
assert.equal(p.status,0);