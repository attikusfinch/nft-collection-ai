// Generate fixed-width integer matrix-vector kernels in Tolk.
// Two output neurons share one word per group of 16 input features.
// Input vectors are linked lists of 16 lanes each, last group first.
const { initial } = require("./format.cjs");
function kernel(k) {
  let inputs = "",
    accumulate = "";
  for (let j = 0; j < k; j++) {
    inputs += "    val x" + j + " = src.loadUint(246);\n";
    if (j + 1 < k) inputs += "    src = src.loadRef().beginParse();\n";
    if (j > 0 && j % 4 === 0)
      accumulate += "                s = s.loadRef().beginParse();\n";
    accumulate += "                val w" + j + " = s.loadUint(252);\n";
    for (let v = 0; v < 2; v++) {
      accumulate +=
        "                " +
        (v ? "b" : "a") +
        " += mulDivFloor(x" +
        j +
        ", " +
        (v ? "((w" + j + " >> 6) & mask)" : "(w" + j + " & mask)") +
        ", 1 << 240) & 65535;\n";
    }
  }
  const output = k === 6;
  return `
fun dense${k}(input:cell, weights:cell, chunks:int, mask:int):cell {
    var src=input.beginParse();
    val offset=src.loadUint(20);
    src=src.loadRef().beginParse();
${inputs}
    var cursor=weights.beginParse();
    ${output ? "var buf=beginCell();" : "var tail=beginCell().endCell(); var sum=0;"}
    repeat(chunks){
        var coeff=cursor;
        var page=cursor.loadRef();
        cursor=cursor.loadRef().beginParse();
        ${output ? "var width=5;" : "var packed=0;"}
        repeat(8){
            var a= -offset;
            var b= -offset;
            var s=page.beginParse();
${accumulate}
            a=max(0,min(${output ? "(1<<width)-1" : "63"},(a*coeff.loadUint(20)+coeff.loadInt(40))>>18));
            b=max(0,min(${output ? "7" : "63"},(b*coeff.loadUint(20)+coeff.loadInt(40))>>18));
            page=s.loadRef();
            ${output ? "buf.storeUint(a,width).storeUint(b,3); width=8-width;" : "packed=(packed<<32)|(a<<16)|b; sum+=a+b;"}
        }
        ${output ? "" : "tail=beginCell().storeUint(packed,246).storeRef(tail).endCell();"}
    }
    return ${output ? "buf.endCell()" : "beginCell().storeUint(sum<<5,20).storeRef(tail).endCell()"};
}
`;
}
// Advance the internal PNG checksum by four complete filtered scanlines.
function advance() {
  const { crc32 } = require("node:zlib"),
    zero = Buffer.alloc(516);
  const terms = Array.from({ length: 8 }, (_, i) => {
    const tab = Array.from(
      { length: 16 },
      (_, v) => (crc32(zero, (v << (i * 4)) >>> 0) ^ crc32(zero)) >>> 0,
    );
    return "array<int>[" + tab.join(",") + "].get((v>>" + i * 4 + ")&15)";
  });
  return "fun advance(v:int):int {return " + terms.join(" ^ ") + ";}\n";
}
module.exports =
  "const ROW_CHUNKS = 2\nconst PNG_HEADERS = 7\nconst CRC_INIT = " +
  initial +
  "\n" +
  [2, 8, 6].map((k) => kernel(k)).join("") +
  advance();
