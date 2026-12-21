const fs = require("node:fs");
const { Cell, beginCell, Dictionary, contractAddress } = require("@ton/core");
const { runTolkCompiler } = require("@ton/tolk-js");
const data = fs.readFileSync("student.bin");
let at = 256 + 63 * 32;
function matrix(n, d, h, wide=false) {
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

      if(wide) {
        for(let row=base+stride-1;row>=base;--row) {
          const K=d/16;
          for(let j=K-1-(K-1)%4;j>=0;j-=4) {
            const part=beginCell();
            for(let i=j;i<Math.min(j+4,K);i++) {
              let word=0n;
              const pos=w+(group*h+row)*d+(K-1-i)*16;
              for(let p=15;p>=0;--p)word=(word<<16n)+BigInt(data.readInt8(pos+p)+32);
              part.storeUint(word,246);
            }
            pairs=part.storeRef(pairs).endCell();
          }
        }
      } else for (let row = base + stride - 2; row >= base; row -= 2) {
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
const halves = [[matrix(1,64,128), matrix(1,128,128), matrix(4,128,128), matrix(4,256,1024), matrix(4,256,128,true), matrix(4,128,64,true), matrix(4,64,64,true)], [matrix(1,64,128), matrix(1,128,128), matrix(4,128,128), matrix(4,256,1024), matrix(4,256,128,true), matrix(4,128,64,true), matrix(4,64,64,true)]];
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
const hidden=matrix(1,80,64,true), correction=matrix(1,64,64,true);
if(at+480*577 !== data.length) throw Error("student size");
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

  const table = Dictionary.empty(Dictionary.Keys.Uint(8), Dictionary.Values.Cell());
  const cond = Dictionary.empty(Dictionary.Keys.Uint(8), Dictionary.Values.Cell());
  for(let i=0;i<256;i++) table.set(i,beginCell().storeUint(data[i],8).endCell());
  for(let i=0;i<63;i++) cond.set(i,beginCell().storeBuffer(data.subarray(256+32*i,288+32*i)).endCell());
  pages.push(beginCell().storeDict(table).storeDict(cond).endCell());
  for(const networks of halves){
  pages.push(networks[0](0),networks[1](0));
  for (let bank=0;bank<4;bank++) {
    pages.push(networks[2](bank));
    for(let i=0;i<16;i++)pages.push(networks[3](bank,i*64,64));
    pages.push(networks[4](bank),networks[5](bank),networks[6](bank));
  }
  }

// One page per scene/coat combination. Each chain contains six rows of six codes.
  pages.push(hidden(0),correction(0));
  for(let theme=0;theme<60;theme++){
    const poses=Dictionary.empty(Dictionary.Keys.Uint(8),Dictionary.Values.Cell());
    for(let k=0;k<8;k++){
      const start=at+577*(8*theme+k);
      let row=null;
      for(let y=5;y>=0;y--){
        const b=beginCell();
        if(y===0)b.storeUint(data[start],8);
        for(let j=0;j<96;j++) b.storeUint(data[start+1+96*y+j],6);
        if(row)b.storeRef(row);
        row=b.endCell();
      }
      poses.set(k,row);
    }
    pages.push(beginCell().storeDict(poses).endCell());
  }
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
  if (pages.length !== 231) throw Error("page count");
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
module.exports = { build };
