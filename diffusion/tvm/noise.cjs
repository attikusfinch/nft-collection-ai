'use strict';
// Preserve all 256 SHA bits. After adding nibble pairs, multiply by
// 257 and shift by 8 to put each pair of byte sums in its low byte.
// The largest such sum is 60. MULRSHIFT# has a wide intermediate.
function noiseSource(n) {
  function body(blend) {
    // At loop entry s0.. are j, prefix, 0x0f0f, 257, 63, offset,
    // and (for re-noise) a, 64-a, old. Tuck each result underneath
    // these registers rather than rebuilding the tuple on every push.
    const registers=blend?9:6;
    const mix=blend?'s8 PUSH MUL s9 s1 PUSH2 INDEXVAR s8 PUSH MUL ADD s6 PUSH ADD 6 RSHIFT# s5 PUSH AND':'s6 PUSH ADD';
    return `
fun fold${registers}(prefix:builder,nibble:int,mask:int,offset:int${blend?',a:int,b:int,old:array<int>':''}):array<int>
    asm(${blend?'old b a ':''}offset mask nibble prefix)
    "257 PUSHINT 2 ROLLREV 0 PUSHINT ${n} PUSHINT <{"
    "s1 s0 PUSH2 8 STUR BTOS SHA256U"
    "DUP s4 PUSH AND SWAP 4 RSHIFT# s4 PUSH AND ADD s4 PUSH 8 MULRSHIFT# s5 PUSH AND"
    "${mix} ${registers} ROLLREV INC"
    "}>CONT REPEAT ${registers} BLKDROP ${n} PUSHINT TUPLEVAR"`;
  }
  return body(false)+body(true)+`
fun sampleNoise(seed:int,draw:int,p:int,a:int,old:array<int>):array<int> {
    val prefix=beginCell().storeUint(seed,64).storeUint(draw,8).storeUint(p,8);
    if(a==0){return fold6(prefix,3855*REP,63*REP,2*REP);}
    return fold9(prefix,3855*REP,63*REP,(160-2*a)*REP,a,64-a,old);
}`;
}
module.exports={noiseSource};
