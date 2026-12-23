import "shared"
import "checksum"

// Prepend the uncompressed image chain to its freshly computed IDAT trailer.
// LDREF removes the only reference, leaving the bits for STSLICE.
fun attach(tail:cell,head:cell):cell asm
    "256 PUSHINT <{ CTOS LDREF SWAP }>CONT REPEAT DROP"
    // Merge three 64/65-byte slices into two. Keep the original byte
    // ordering, including the PNG filter byte at each row boundary.
    "256 PUSHINT ROLLX 85 PUSHINT <{ ROT 256 LDSLICE s1 s3 XCHG"
    "NEWC STSLICE STSLICE STREF ENDC ROT NEWC STSLICE STREF STSLICE ENDC }>CONT REPEAT"
    "NEWC STREF STSLICE ENDC"

fun finishChunk(mutate j:Job,limit:int):bool {
    var s=j.aux!.beginParse();
    val next=s.loadRef();
    val crc=s.loadUint(256);
    val a=s.loadUint(16);
    val b=s.loadUint(16);
    // Leave room for copying the snake and sending the final PNG.
    val n=min(limit,j.remaining);
    val (cursor,c,u,v)=digest(next,n,crc,a,b);
    j.remaining-=n;
    if(j.remaining==0) {
        j.image=attach(endChunk(c,u,v),j.image);
        return true;
    }
    j.aux=beginCell().storeUint(c,256).storeUint(u,16).storeUint(v,16).storeRef(cursor).endCell();
    return false;
}

fun startChunk(mutate j:Job):bool {
    if(!j.dynamic){return true;}
    j.step=6;
    j.grid=[];
    j.remaining=128;
    j.aux=beginCell().storeUint(CRC_START,256).storeUint(1,16).storeUint(0,16).storeRef(j.image).endCell();
    return false;
}
