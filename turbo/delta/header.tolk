// The complete WebP prefix occupies 1,030 bytes. The two codebook cells
// are shared across all palettes. Write the two little-endian sizes last.
fun putLE32(mutate b:builder,n:int):void asm(n b) "STULE4"

fun deltaHeader(tail:cell,h:cell):cell {
    var info=tail.beginParse();
    val size=info.loadUint(16)+1030;
    var next=info.loadRef();
    var head=h.beginParse();
    var book=head.loadRef().beginParse();
    repeat(2) {
        val bytes=book.loadBits(book.remainingBitsCount());
        next=beginCell().storeSlice(bytes).storeRef(next).endCell();
        book=book.loadRef().beginParse();
    }
    repeat(6) {
        val bytes=head.loadBits(head.remainingBitsCount());
        next=beginCell().storeSlice(bytes).storeRef(next).endCell();
        head=head.loadRef().beginParse();
    }
    var header=beginCell().storeUint(0x52494646,32);
    putLE32(mutate header,size-8);
    header.storeUint(0x574542505650384c,64);
    putLE32(mutate header,size-20);
    return header.storeSlice(head).storeRef(next).endCell();
}
