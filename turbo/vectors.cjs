// Serialization for hidden 16-lane tensors. Only six low bits in each
// channel are occupied, so the highest lane ends at bit 246.
function vectors(n){
  return `
fun save${n}(xs:array<int>,tail:cell):cell asm
    "SWAP ${n} PUSHINT UNTUPLEVAR ${n} PUSHINT ROLLX"
    "${n/4} PUSHINT <{ 4 1 REVERSE NEWC STREF 246 STU 246 STU 246 STU 246 STU ENDC }>CONT REPEAT"
fun read${n}(data:cell):array<int> asm
    "CTOS ${n/4} PUSHINT <{ 246 LDU 246 LDU 246 LDU 246 LDU PLDREF CTOS }>CONT REPEAT DROP"
    "${n} PUSHINT TUPLEVAR"
`;
}
module.exports={vectors};
