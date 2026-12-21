// Keep the browser download byte-compatible with the TVM's stored DEFLATE block.
function indexedPng(pixels, colors) {
  if (pixels.length !== 128 * 128 || colors.length !== 256 * 3)
    throw Error("Unexpected image or palette size");
  const raw = new Uint8Array(129 * 128);
  for (let y = 0; y < 128; y++)
    raw.set(pixels.subarray(y * 128, (y + 1) * 128), 129 * y + 1);
  let a = 1,
    b = 0;
  for (const v of raw) {
    a = (a + v) % 65521;
    b = (b + a) % 65521;
  }
  const word = (n) => [n >>> 24, (n >>> 16) & 255, (n >>> 8) & 255, n & 255];
  function chunk(type, bytes) {
    const content = [...type].map((c) => c.charCodeAt(0)).concat([...bytes]);
    let crc = -1;
    for (const v of content) {
      crc ^= v;
      for (let i = 0; i < 8; i++)
        crc = (crc >>> 1) ^ (crc & 1 ? 0xedb88320 : 0);
    }
    return [...word(bytes.length), ...content, ...word(~crc)];
  }
  const n = raw.length;
  return Uint8Array.from([
    137,
    80,
    78,
    71,
    13,
    10,
    26,
    10,
    ...chunk("IHDR", [...word(128), ...word(128), 8, 3, 0, 0, 0]),
    ...chunk("PLTE", colors),
    ...chunk("IDAT", [
      120,
      1,
      1,
      n & 255,
      n >> 8,
      ~n & 255,
      (~n >> 8) & 255,
      ...raw,
      ...word((b << 16) | a),
    ]),
    ...chunk("IEND", []),
  ]);
}
module.exports = indexedPng;
