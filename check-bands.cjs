// Independently check every exported block at a non-fixed column, including
// the CRC contribution after shifting from the stored right-edge alignment.
const { dictionaryPages } = require("./model.cjs");
const { Dictionary } = require("@ton/core");
const { crc32 } = require("node:zlib");
const assert = require("node:assert/strict");
const book = require("fs").readFileSync("book.bin");
const zero = crc32(Buffer.alloc(516)),
  blank = Buffer.alloc(516);
const suffix = Array.from({ length: 32 }, (_, col) =>
  Buffer.alloc(124 - 4 * col),
);
let count = 0;
for (const page of dictionaryPages()) {
  const dict = page
    .beginParse()
    .loadDict(Dictionary.Keys.Uint(7), Dictionary.Values.Cell());
  for (let key = 0; key < 128; key++) {
    const row = dict.get(key).beginParse();
    for (let j = 0; j < 4; j++) {
      const pix = row.loadBuffer(16);
      assert(pix.equals(book.subarray(count * 16, count * 16 + 16)));
      const crc = row.loadUint(32),
        a = row.loadUint(12),
        b = row.loadUint(16),
        c = count % 32;
      blank.fill(0);
      for (let r = 0; r < 4; r++)
        pix.copy(blank, 1 + r * 129 + 4 * c, 4 * r, 4 * r + 4);
      let sum = 0,
        adler = 0;
      for (const v of blank) {
        sum += v;
        adler += sum;
      }
      assert.equal(a, sum);
      assert.equal((b - 4 * c * a - adler) % 65521 === 0, true);
      assert.equal(
        crc32(suffix[c], crc) ^ crc32(suffix[c]),
        crc32(blank) ^ zero,
      );
      count++;
    }
    assert.equal(row.remainingBits, 0);
  }
}
assert.equal(count, 16384);
console.log(count, "packed codebook entries and shifted checksums verified");
