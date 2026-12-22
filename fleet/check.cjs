// Exercise the JS interpreter on independent PyTorch fixtures. Full TVM mints
// additionally check the collection response, owner, NFT metadata and PNG.
const assert=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path");
const infer=require("./sandbox/infer.cjs"),keys=require("./sandbox/keys.json");
const file=n=>fs.readFileSync(path.join(__dirname,"sandbox",n));
const truth=file("expected.bin"),weights=file("student.bin");
assert.equal(truth.length,960*16384);
assert.equal(keys.length,960);
for(const [i,[theme,seed]] of keys.entries()){
 const x=infer(weights,theme,seed);
 assert(truth.subarray(i*16384,(i+1)*16384).equals(x),"Image "+i);
}
console.log("All 960 outputs match PyTorch");