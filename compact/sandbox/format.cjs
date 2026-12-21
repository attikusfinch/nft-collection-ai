// Compile one format per generator. The seed and network stay the same.
const { crc32 } = require("node:zlib");
const mode = "color";
const bits = { color: 8, gray8: 8, gray4: 4, mono: 1 }[mode];
if (![1, 4, 8].includes(bits)) throw Error("Unknown CAT_FORMAT");
const indexed = mode === "color",
  stride = 16 * bits + 1,
  len = stride * 128;
const stream = Buffer.from([
  73,
  68,
  65,
  84,
  120,
  1,
  1,
  len & 255,
  len >> 8,
  255 - (len & 255),
  255 - (len >> 8),
]);
function pack(image, depth) {
  if (depth === 8) return image;
  const screen = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];
  const bytes = new Uint8Array(2048 * depth);
  for (let i = 0; i < image.length; i++) {
    const value =
      depth === 4
        ? Math.floor((image[i] + 8) / 17)
        : Number(image[i] >= screen[4 * ((i >> 7) & 3) + (i & 3)] * 16 + 8);
    bytes[(i * depth) >> 3] |= value << (8 - depth - ((i * depth) & 7));
  }
  return bytes;
}
module.exports = {
  mode,
  bits,
  indexed,
  stride,
  len,
  stream,
  initial: ~crc32(stream) >>> 0,
  pack,
  base: indexed ? "mint" : mode,
};
