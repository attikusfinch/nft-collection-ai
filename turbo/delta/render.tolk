import "kernel"
import "codes"

// One row of 16 sites, each with seven signed weights. Offset and
// activation are the same as in the 32x32 spatial projection.
@inline
fun projectDelta(z:Latent,v:int,n:cell):(int,cell) {
    var s=n.beginParse();
    var dot=z.base+s.loadUint(248)*z.a+s.loadUint(248)*z.b;
    dot+=s.loadUint(248)*z.c+s.loadUint(248)*z.d;
    s=s.loadRef().beginParse();
    dot+=s.loadUint(248)*z.e+s.loadUint(248)*z.f+s.loadUint(248)*z.g;
    val a=saturate(dot);
    // Multiply each activation by its own four-bit gain, without carries
    // between lanes. The static residual already includes the zero point.
    val amount=(a&mulDivFloor(v&(512*REP),255,512))
        +((a&mulDivFloor(v&(1024*REP),255,1024))<<1)
        +((a&mulDivFloor(v&(2048*REP),255,2048))<<2)
        +((a&mulDivFloor(v&(4096*REP),255,4096))<<3);
    return (((amount+32*REP)>>6)&(63*REP),s.loadRef());
}

// VP8L reads the first bit of each byte from its least significant end.
// Only the first scanline of each band needs this operation.
@inline
fun reverseBytes(input:int):int {
    val m1=85*ONES;
    val m2=51*ONES;
    val m4=15*ONES;
    val a=((input>>1)&m1)|((input&m1)<<1);
    val b=((a>>2)&m2)|((a&m2)<<2);
    return ((b>>4)&m4)|((b&m4)<<4);
}

// Stack invariant: dictionary, 16-bit lanes, residual slice, builder.
// Alternate a predicted prefix word with the next seven static symbols.
fun emitCodes(dict:array<slice>,values:int,mutate s:slice):builder asm
    "NEWC 16 PUSHINT <{ s0 s2 XCHG 16 RSHIFT#MOD s4 s(-1) PUXC INDEXVAR"
    "s3 s1 XCHG2 STSLICE SWAP 7 LDU SWAP LDSLICEX s0 s2 XCHG STSLICE }>CONT REPEAT 2 2 BLKDROP2"

@inline
fun symbols(dict:array<slice>,end:array<slice>,values:int,mutate s:slice,rem:int):slice {
    var b=emitCodes(dict,values&(255*REP),mutate s);
    // All 16 choices decode to the same four zeros. Select the length
    // which makes the complete band a multiple of 16 bits.
    b.storeSlice(end.get((-rem-b.bitsCount())&15));
    b.storeSlice(s.loadBits(s.remainingBitsCount()&7));
    return b.endCell().beginParse();
}

// A constant shift on an 8x8 tile alters only its upper-left coefficient
// after the mixed horizontal/vertical difference. Walk the grid backwards.
// The result carries its own byte count for the variable-length RIFF header.
fun render(z:Latent,features:cell,net:cell,_tail:cell,_compact:bool):cell {
    val (dict,last)=codeTables();
    var head=features.beginParse();
    var total=head.loadUint(16);
    var s=head.loadRef().beginParse();
    var network=net;
    var v=s.loadUint(253);
    var current=0;
    (current,network)=projectDelta(z,v,network);
    var i=16;
    var tail=beginCell().endCell();
    repeat(16) {
        val count=s.loadUint(3);
        val mod=s.loadUint(4);
        var next=s.loadRef().beginParse();
        var part=s.loadRef();
        var value=0;
        var up=0;
        i-=1;
        if(i>0){
            value=next.loadUint(253);
            (up,network)=projectDelta(z,value,network);
        }
        // Each projection is in 0..60, so 64 + current - up is in 4..124.
        // The extra 256 in v absorbs all borrows in the second difference.
        val row=current+64*REP-up;
        val r=row+(v&(511*REP))-((row&((1<<240)-1))<<16)-64;
        var bits=symbols(dict,last,r,mutate s,mod);
        total+=bits.remainingBitsCount()>>3;
        repeat(count) {
            var piece=part.beginParse();
            part=piece.loadRef();
            tail=beginCell().storeSlice(piece).storeRef(tail).endCell();
        }
        var b=beginCell();
        repeat(bits.remainingBitsCount()>>8){
            b.storeUint(reverseBytes(bits.loadUint(256)),256);
        }
        val more=bits.remainingBitsCount();
        b.storeUint(reverseBytes(bits.loadUint(more)),more);
        tail=b.storeSlice(s).storeRef(tail).endCell();
        s=next;
        v=value;
        current=up;
    }
    return beginCell().storeUint(total,16).storeRef(tail).endCell();
}
