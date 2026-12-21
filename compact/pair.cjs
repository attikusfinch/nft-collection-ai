// Two pixels per neuron. A row of four pre-expanded words fits in one cell.
// Stack at the loop boundary: x5..x0 lo hi left right coeff page.
const mac = "240 MULRSHIFT# 16 MODPOW2#";
const clip = "18 RSHIFT# 0 PUSHINT MAX 255 PUSHINT MIN";
const code=[
  "16 PUSHINT REPEAT:<{ CTOS LDREF 246 LDU 246 LDU 246 LDU 246 PLDU",
  // w0..w3. Right dot uses x5,x4,x2,x1, retaining each word for the left.
  "s15 s3 PUSH2",mac,"s15 s3 PUSH2",mac,"ADD",
  "s13 s2 PUSH2",mac,"ADD s12 s1 PUSH2",mac,"ADD 4 1 BLKSWAP",
  // rightDot w0..w3. Consume the words, last first.
  "s11 PUSH",mac,"SWAP s12 PUSH",mac,"ADD SWAP s13 PUSH",mac,
  "ADD SWAP s13 PUSH",mac,"ADD",
  // rightDot leftDot -> leftDot+lo rightDot+hi
  "s7 PUSH ADD SWAP s6 PUSH ADD",
  "s0 s3 XCHG 20 LDU 40 LDI s0 s5 XCHG",
  // left right coeff page leftDot scale bias rightDot
  "s2 PUSH MUL OVER ADD",clip,
  "s0 s6 XCHG s1 s6 XCHG 8 STU s0 s5 XCHG",
  "-ROT MUL ADD",clip,
  "s0 s4 XCHG s1 s4 XCHG 8 STU s0 s3 XCHG",
  "}> 2DROP s9 POP s7 POP 6 BLKDROP SWAP"
];
module.exports = `
fun pairChunk(x5:int,x4:int,x3:int,x2:int,x1:int,x0:int,lo:int,hi:int,left:builder,right:builder,coeff:slice,page:cell):(builder,builder)
    asm "${code.join(" ")}"
`;