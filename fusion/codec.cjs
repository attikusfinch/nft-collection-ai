// RFC 9649. No transform, colour table, cache, predictors or cross-image data.
const assert = require('node:assert/strict');
const {reverse8} = require('../turbo/webp.cjs');
function header(side) {
  assert([64, 128].includes(side));
  const group = [];
  let pos = 0;
  const put = (x, n=1) => {
    assert(Number.isInteger(x) && x >= 0 && x < 2**n);
    for (let i=0; i<n; i++, pos++) group[pos>>3] = (group[pos>>3]||0) | ((x>>i&1)<<(pos&7));
  };
  function literals(limit, extra) {
    put(0); put(8+extra,4);
    for (let i=0; i<12+extra; i++) put(i===11?1:0,3);
    put(limit?1:0);
    if (limit) { put(3,3); put(254,8); }
  }
  function constant(x) {
    put(1); put(0); put(x?1:0); put(x,x?8:1);
  }
  put(0x2f,8); put(side-1,14); put(side-1,14); put(0,4);
  put(0); put(0); put(0);
  // Fixed eight-bit literals for G, R and B. The two explicit counts and
  // unused meta-code lengths align the payload at byte 48.
  literals(true,3); literals(true,3); literals(false,0);
  constant(255); constant(0);
  assert.equal(pos,224);
  const riff = Buffer.from('RIFF....WEBPVP8L....');
  const length = group.length + 3*side*side;
  riff.writeUInt32LE(12+length,4);
  riff.writeUInt32LE(length,16);
  return Buffer.concat([riff, Buffer.from(group)]);
}
function encode(rgb) {
  const side = Math.sqrt(rgb.length/3);
  const out = Buffer.alloc(rgb.length);
  for (let i=0; i<rgb.length; i+=3) {
    out[i] = reverse8(rgb[i+1]);
    out[i+1] = reverse8(rgb[i]);
    out[i+2] = reverse8(rgb[i+2]);
  }
  return Buffer.concat([header(side), out]);
}
module.exports={header, encode};
