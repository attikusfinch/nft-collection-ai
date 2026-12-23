// One unsigned byte per tile. Let h and l be the top two bits of
// each byte. 00 maps to 0, 11 to 127, 01 and 10 keep the low six
// bits and use h as bit 6. The shifts below apply to whole registers.
@inline
fun clamp7(x:int):int {
    val a=(x>>1)&(64*0x0101010101010101010101010101010101010101010101010101010101010101);
    val b=x&(64*0x0101010101010101010101010101010101010101010101010101010101010101);
    val h=mulDivFloor(a,127,64);
    return h^((x^h)&mulDivFloor(a^b,63,64));
}

// One sub-block per row. 0x82 is the block length. Each 0x80 resets
// the codebook and is followed by exactly 64 uncompressed literals.
fun gifTail(m:int,n:int,o:int,p:int,tail:cell):(int,cell) asm (p o n tail m)
    "128 RSHIFT#MOD SWAP 5 ROLLREV SWAP NEWC STREF 128 STU 256 STU x{80} STSLICECONST 256 STU 256 STU ENDC"

fun gifRows(a:int,b:int,c:int,d:int,e:int,f:int,g:int,h:int,
    i:int,j:int,k:int,l:int,m:int,tail:cell):cell
    asm (c b a f e d i h g m l k j tail)
    "NEWC STREF 256 STU x{80} STSLICECONST 256 STU 256 STU x{8280} STSLICECONST 128 STU ENDC"
    "NEWC STREF 256 STU 256 STU x{8280} STSLICECONST 256 STU ENDC"
    "NEWC STREF 256 STU x{8280} STSLICECONST 256 STU 256 STU x{80} STSLICECONST ENDC"
    "NEWC STREF x{8280} STSLICECONST 256 STU 256 STU x{80} STSLICECONST 256 STU ENDC"
