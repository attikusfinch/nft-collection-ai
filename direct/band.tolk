// Convert the network's sixteen 8x8 outputs to eight indexed PNG scanlines.
fun writeBand(mutate j:Job) {
    val lo = array<int> [
        0x00000000, 0x77073096, 0xee0e612c, 0x990951ba,
        0x076dc419, 0x706af48f, 0xe963a535, 0x9e6495a3,
        0x0edb8832, 0x79dcb8a4, 0xe0d5e91e, 0x97d2d988,
        0x09b64c2b, 0x7eb17cbd, 0xe7b82d07, 0x90bf1d91
    ];
    val hi = array<int> [
        0x00000000, 0x1db71064, 0x3b6e20c8, 0x26d930ac,
        0x76dc4190, 0x6b6b51f4, 0x4db26158, 0x5005713c,
        0xedb88320, 0xf00f9344, 0xd6d6a3e8, 0xcb61b38c,
        0x9b64c2b0, 0x86d3d2d4, 0xa00ae278, 0xbdbdf21c
    ];

    var a=j.a;
    var b=j.b;
    var crc=j.crc;
    var tail=j.image;
    var y=0;
    repeat(8) {
        crc=crcByte(lo,hi,crc,0);
        b+=a;
        var col=0;
        var chunk=beginCell().storeUint(0,8);
        repeat(2) {
            repeat(8) {
                var tile=j.nextGrid.mustGet(col).beginParse();
                tile.skipBits(y*64);
                var piece=tile.loadBits(64);
                chunk.storeSlice(piece);
                repeat(8) {
                    val v=piece.loadUint(8);
                    crc=crcByte(lo,hi,crc,v);
                    a+=v;
                    b+=a;
                }
                col+=1;
            }
            tail=chunk.storeRef(tail).endCell();
            chunk=beginCell();
        }
        y+=1;
    }
    j.a=a%65521;
    j.b=b%65521;
    j.crc=crc;
    j.image=tail;
    j.row+=8;
}