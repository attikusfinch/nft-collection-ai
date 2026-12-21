const fs = require("node:fs");
const { Cell, beginCell, Dictionary, contractAddress } = require("@ton/core");
const { runTolkCompiler } = require("@ton/tolk-js");
const data = fs.readFileSync("student.bin");
let at = 2048;
function matrix(n, d, h) {
  const w = at,
    scale = w + n * d * h,
    bias = scale + n * h * 4;
  at = bias + n * h * 8;
  return function (group, first = 0, count = h) {
    let chunks = Cell.EMPTY;
    const stride = 16;
    for (let base = first + count - stride; base >= first; base -= stride) {
      let pairs = Cell.EMPTY;
      const header = beginCell();

      for (let t = group * h + base; t < group * h + base + stride; t++)
        header
          .storeUint(data.readUInt32LE(scale + 4 * t), 20)
          .storeInt(data.readBigInt64LE(bias + 8 * t), 40);
      for (let row = base + stride - 2; row >= base; row -= 2) {
        const index = group * h + row;
        const K = d / 16;
        // Write in reverse to keep each linked list short (<=80 cells).
        for (let start = Math.floor((K - 1) / 4) * 4; start >= 0; start -= 4) {
          let b = beginCell();
          for (let j = start; j < Math.min(K, start + 4); j++) {
            const a = w + index * d + (K - 1 - j) * 16;
            let word = 0n;
            for (let t = 15; t >= 0; t--)
              word =
                (word << 16n) +
                BigInt(
                  data.readInt8(a + t) +
                    32 +
                    64 * (data.readInt8(a + d + t) + 32),
                );
            b.storeUint(word, 252);
          }

          pairs = b.storeRef(pairs).endCell();
        }
      }
      chunks = header.storeRef(pairs).storeRef(chunks).endCell();
    }
    return chunks;
  };
}
const networks = [matrix(1, 32, 128), matrix(1, 128, 96), matrix(10, 96, 4096)];
const format = require("./format.cjs");
function prefix(theme, light) {
  const z = require("node:zlib");
  const word = (n) => {
    let b = Buffer.alloc(4);
    b.writeUInt32BE(n);
    return b;
  };
  function chunk(tag, data) {
    let b = Buffer.concat([Buffer.from(tag), data]);
    return Buffer.concat([word(data.length), b, word(z.crc32(b))]);
  }
  // One uncompressed DEFLATE block, including a zero filter byte per row.
  const bytes = Buffer.concat([
    Buffer.from("89504e470d0a1a0a", "hex"),
    chunk(
      "IHDR",
      Buffer.concat([
        word(128),
        word(128),
        Buffer.of(format.bits, Number(format.indexed) * 3, 0, 0, 0),
      ]),
    ),
    format.indexed
      ? chunk("PLTE", Buffer.from(require("./palette.cjs")(theme, light)))
      : Buffer.alloc(0),
    word(format.len + 11),
    format.stream,
  ]);
  let header = Cell.EMPTY;
  for (let i = 0; i < bytes.length; i += 120)
    header = beginCell()
      .storeBuffer(bytes.subarray(i, i + 120))
      .storeRef(header)
      .endCell();
  return header;
}
if (at + 16384 * 16 !== data.length) throw Error("student size");
function dictionaryPages() {
  const pages = [];
  // Relative to an all-zero band, with the block aligned at the right edge.
  const { crc32 } = require("node:zlib");
  const blank = crc32(Buffer.alloc(516));
  for (let page = 0; page < 32; page++) {
    const dict = Dictionary.empty(
      Dictionary.Keys.Uint(7),
      Dictionary.Values.Cell(),
    );
    for (let k = 0; k < 128; k++) {
      const cell = beginCell();
      for (let j = 0; j < 4; j++) {
        const id = page * 512 + 4 * k + j;
        const tile = data.subarray(at + id * 16, at + (id + 1) * 16);
        const band = Buffer.alloc(516);
        let sum = 0,
          weighted = 0;
        for (let p = 0; p < 16; p++) {
          const loc = 1 + 129 * (p >> 2) + (p & 3);
          band[loc + 124] = tile[p];
          sum += tile[p];
          weighted += tile[p] * (516 - loc);
        }
        cell
          .storeBuffer(tile)
          .storeUint((crc32(band) ^ blank) >>> 0, 32)
          .storeUint(sum, 12)
          .storeUint(weighted % 65521, 16);
      }
      dict.set(k, cell.endCell());
    }
    pages.push(beginCell().storeDict(dict).endCell());
  }
  return pages;
}
async function build() {
  const out = await runTolkCompiler({
    entrypointFileName: "Generate.tolk",
    fsReadCallback: (p) =>
      p.endsWith("kernels.tolk")
        ? require("./kernels.cjs")
        : fs.readFileSync(p, "utf8"),
  });
  if (out.status === "error") throw Error(out.message);
  const code = Cell.fromBase64(out.codeBoc64);
  const pages = [];
  const table = Dictionary.empty(
    Dictionary.Keys.Uint(8),
    Dictionary.Values.Cell(),
  );
  for (let i = 0; i < 256; i++)
    table.set(
      i,
      beginCell()
        .storeBuffer(data.subarray(8 * i, 8 * i + 8))
        .endCell(),
    );
  pages.push(
    beginCell()
      .storeRef(networks[0](0))
      .storeRef(networks[1](0))
      .storeDict(table)
      .endCell(),
  );
  for (let g = 0; g < 10; g++)
    for (let j = 0; j < 16; j++) pages.push(networks[2](g, 256 * j, 256));
  pages.push(...dictionaryPages());
  for (let light = 0; light < 4; light++) {
    const palettes = Dictionary.empty(
      Dictionary.Keys.Uint(8),
      Dictionary.Values.Cell(),
    );
    for (let theme = 0; theme < 63; theme++) {
      if (theme >= 15 && theme <= 17) continue;
      palettes.set(theme, prefix(theme, light));
    }
    pages.push(beginCell().storeDict(palettes).endCell());
  }
  if (pages.length !== 197) throw Error("page count");
  const dict = Dictionary.empty(
    Dictionary.Keys.Uint(8),
    Dictionary.Values.Cell(),
  );
  const uploads = [];
  let hash = 0n;
  for (let i = pages.length - 1; i >= 0; i--) {
    const body = beginCell()
      .storeUint(0x55504c44, 32)
      .storeUint(hash, 256)
      .storeRef(pages[i])
      .endCell();
    hash = BigInt("0x" + body.hash().toString("hex"));
    uploads.unshift(body);
    dict.set(i, pages[i]);
  }
  const mask = BigInt("0x" + "003f".repeat(16));
  const initial = beginCell()
    .storeUint(0, 8)
    .storeUint(hash, 256)
    .storeUint(mask, 256)
    .storeBit(0)
    .endCell();
  const ready = beginCell()
    .storeUint(pages.length, 8)
    .storeUint(0, 256)
    .storeUint(mask, 256)
    .storeDict(dict)
    .endCell();
  const init = { code, data: initial };
  return { init, ready, uploads, address: contractAddress(0, init) };
}
module.exports = { build, dictionaryPages };
