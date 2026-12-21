// Thin router over the exact Compact integer implementation. Keep the full
// 19-bit seed for lighting, noise and the per-branch style code.
const compact = require("node:fs").existsSync(require("node:path").join(__dirname,"../compact/sandbox/infer.cjs"))
  ? require("../compact/sandbox/infer.cjs") : require("../../compact/sandbox/infer.cjs");
function infer(bytes,theme,seed) {
  const stride=3069120;
  if(bytes.length!==2*stride) throw Error("Expected two complete generator banks");
  const start=((seed>>>15)&1)*stride;
  return compact(bytes.subarray(start,start+stride),theme,seed);
}
module.exports=infer;