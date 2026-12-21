function infer(bytes, theme, seed) {
  if (
    !Number.isInteger(theme) ||
    theme < 0 ||
    theme >= 63 ||
    Math.floor(theme / 3) === 5 ||
    !Number.isInteger(seed) ||
    seed < 0 ||
    seed >= 524288
  )
    throw Error("Invalid request");
  const order = theme > 17 ? theme - 3 : theme;
  const u = seed >> 15;
  const b = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const a = new Int32Array(32),
    out = new Uint8Array(16384);
  a[Math.floor(order / 3) & 1] = 63;
  a[2 + (theme % 3)] = 63;
  a[5 + (u >> 2)] = 63;
  a[9 + (u & 3)] = 63;
  for (let j = 0; j < 2; j++) {
    const start = (j ? (seed >> 7) & 254 : seed & 255) * 8;
    a.set(bytes.subarray(start, start + 8), 16 + 8 * j);
  }
  let offset = 2048;
  function layer(d, n, g = 1, bank = 0, output = false) {
    const w = new Int8Array(
      bytes.buffer,
      bytes.byteOffset + offset + bank * d * n,
      d * n,
    );
    const m = offset + g * d * n + bank * n * 4,
      bias = offset + g * (d + 4) * n + bank * n * 8;
    offset += g * n * (d + 12);
    const mult = Array.from({ length: n }, (_, j) =>
      b.getUint32(m + 4 * j, true),
    );
    const add = Array.from({ length: n }, (_, j) =>
      Number(b.getBigInt64(bias + j * 8, true)),
    );
    return (x, y) => {
      for (let j = 0; j < n; j++) {
        let total = 0;
        for (let k = 0; k < d; k++) total += w[d * j + k] * x[k];
        const v = Math.floor((total * mult[j] + add[j]) / 262144);
        y[j] = Math.min(output ? (j % 4 ? 7 : 31) : 63, Math.max(0, v));
      }
    };
  }
  const h = new Int32Array(128),
    ctx = new Int32Array(96),
    z = new Int32Array(4096);
  layer(32, 128)(a, h);
  layer(128, 96)(h, ctx);
  layer(96, 4096, 10, Math.floor(order / 6), true)(ctx, z);
  for (let k = 0; k < 1024; k++) {
    const j = 4 * k,
      code = (z[j] << 9) | (z[j + 1] << 6) | (z[j + 2] << 3) | z[j + 3];
    const src = offset + 16 * code,
      dst = 512 * (k >> 5) + 4 * (k & 31);
    for (let r = 0; r < 4; r++)
      out.set(bytes.subarray(src + r * 4, src + r * 4 + 4), dst + 128 * r);
  }
  return out;
}
module.exports = infer;
