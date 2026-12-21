import "kernels.tolk"

type Pages = map<uint8, cell>
struct Store {
    count: uint8
    expected: uint256
    mask: uint256
    pages: Pages
}

// Per-request data travels with internal messages. No shared writable session.
struct Job {
    buyer: address
    theme: uint8
    seed: uint19
    row: uint8
    crc: uint32
    a: uint32
    b: uint48
    context: cell
    query: uint64
    image: cell
}

@inline
fun crcByte(lo: array<int>, hi: array<int>, crc: int, byte: int): int {
    val i = crc ^ byte;
    return (crc >> 8) ^ lo.get(i & 15) ^ hi.get((i >> 4) & 15);
}

fun render(mutate j:Job, pages:Pages, tokens:cell){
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

    // Each 4-row band includes four PNG filter bytes. Shift each stored
    // right-aligned CRC delta by four bytes for each following block.
    // Adler weights are left-aligned, so subtract the horizontal offset.
    var tail=j.image;
    var codes=tokens.beginParse();
    repeat(2){
        var a=j.a;
        var b=j.b+516*a;
        var band=0;
        var col=0;
        // Left half of four consecutive scanlines.
        var a0=beginCell().storeUint(0,8);
        var a1=beginCell().storeUint(0,8);
        var a2=beginCell().storeUint(0,8);
        var a3=beginCell().storeUint(0,8);
        repeat(16){
            val token=codes.loadUint(14);
            val dic=createMapFromLowLevelDict<uint7,cell>(pages.mustGet(161+(token>>9)).beginParse().loadDict());
            var tile=dic.mustGet((token>>2)&127).beginParse();
            tile.skipBits((token&3)*188);
            a0.storeUint(tile.loadUint(32),32);
            a1.storeUint(tile.loadUint(32),32);
            a2.storeUint(tile.loadUint(32),32);
            a3.storeUint(tile.loadUint(32),32);
            repeat(4){band=crcByte(lo,hi,band,0);}
            band^=tile.loadUint(32);
            val da=tile.loadUint(12);
            a+=da;
            b+=tile.loadUint(16)-col*da;
            col+=4;
        }
        // Right half of four consecutive scanlines.
        var b0=beginCell();
        var b1=beginCell();
        var b2=beginCell();
        var b3=beginCell();
        repeat(16){
            val token=codes.loadUint(14);
            val dic=createMapFromLowLevelDict<uint7,cell>(pages.mustGet(161+(token>>9)).beginParse().loadDict());
            var tile=dic.mustGet((token>>2)&127).beginParse();
            tile.skipBits((token&3)*188);
            b0.storeUint(tile.loadUint(32),32);
            b1.storeUint(tile.loadUint(32),32);
            b2.storeUint(tile.loadUint(32),32);
            b3.storeUint(tile.loadUint(32),32);
            repeat(4){band=crcByte(lo,hi,band,0);}
            band^=tile.loadUint(32);
            val da=tile.loadUint(12);
            a+=da;
            b+=tile.loadUint(16)-col*da;
            col+=4;
        }
        tail=b0.storeRef(a0.storeRef(tail).endCell()).endCell();
        tail=b1.storeRef(a1.storeRef(tail).endCell()).endCell();
        tail=b2.storeRef(a2.storeRef(tail).endCell()).endCell();
        tail=b3.storeRef(a3.storeRef(tail).endCell()).endCell();
        j.row+=4;

        j.a=a%65521;
        j.b=b%65521;
        j.crc=advance(j.crc)^band;
    }
    j.image=tail;
}

fun finish(j: Job, headers: cell): cell {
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

    val adler = ((j.b % 65521) << 16) | (j.a % 65521);
    var crc = j.crc;
    var sh = 32;
    repeat (4) {
        sh -= 8;
        crc = crcByte(lo, hi, crc, adler >> sh);
    }
    var tail = beginCell().storeUint(adler, 32).storeUint(crc ^ 0xffffffff, 32)
        .storeUint(0x0000000049454e44ae426082, 96).endCell();
    var input = j.image.beginParse();
    repeat (128*ROW_CHUNKS) {
        val bits = input.loadBits(input.remainingBitsCount());
        tail = beginCell().storeSlice(bits).storeRef(tail).endCell();
        input = input.loadRef().beginParse();
    }

    val palettes=createMapFromLowLevelDict<uint8, cell>(headers.beginParse().loadDict());
    var head=palettes.mustGet(j.theme).beginParse();
    repeat(PNG_HEADERS){
        val bytes=head.loadBits(head.remainingBitsCount());
        tail=beginCell().storeSlice(bytes).storeRef(tail).endCell();
        head=head.loadRef().beginParse();
    }
    return tail;
}
fun sendTo(dest: address, body: cell) {
    createMessage({bounce: BounceMode.NoBounce, value: 0, dest, body})
        .send(SEND_MODE_CARRY_ALL_REMAINING_MESSAGE_VALUE);
}

fun light(seed:int):int {
    return (seed ^ (seed>>7) ^ (seed>>14)) & 3;
}
fun onInternalMessage(in: InMessage) {
    var req = in.body;
    if (req.isEmpty()) { return; }
    var state = Store.fromCell(contract.getData());
    val op = req.loadUint(32);
    if (op == 0x55504c44) {
        assert (state.count < 197 && in.body.hash() == state.expected) throw 403;
        state.expected = req.loadUint(256);
        state.pages.set(state.count, req.loadRef());
        state.count += 1;
        contract.setData(state.toCell());
        return;
    }
    assert (state.count == 197) throw 409;
    val mask = state.mask;
    var j: Job;
    if (op == 0x41555241) {
        assert (in.valueCoins >= 1450000000) throw 402;
        val theme = req.loadUint(8);
        assert (theme < 63 && (theme < 15 || theme > 17)) throw 404;
        random.initialize();
        val seed = req.isEmpty() ? random.range(524288) : req.loadUint(19);
        val query = req.isEmpty() ? 0 : req.loadUint(64);
        req.assertEnd();

        var weights=state.pages.mustGet(0).beginParse();
        val w1=weights.loadRef();
        val w2=weights.loadRef();
        val table=createMapFromLowLevelDict<uint8,cell>(weights.loadDict());
        val u=seed>>15;
        val ordinal=theme>17 ? theme-3 : theme;
        val lo=(63<<(16*(15-((ordinal/3)&1)))) | (63<<(16*(13-theme%3))) |
            (63<<(16*(10-(u>>2)))) | (63<<(16*(6-(u&3))));
        var hi=0;
        var sum=252;
        var code=seed;
        repeat(2) {
            var f=table.mustGet(code & 255).beginParse();
            repeat(8) {
                val lane=f.loadUint(8);
                hi=(hi<<16)|lane;
                sum+=lane;
            }
            code=(code>>7)&254;
        }
        val input=beginCell().storeUint(sum<<5,20).storeRef(
            beginCell().storeUint(hi,246).storeRef(
                beginCell().storeUint(lo,246).endCell()).endCell()).endCell();
        val h=dense2(input,w1,8,mask);
        val context=dense8(h,w2,6,mask);
        j={buyer:in.senderAddress,theme,seed,row:0,crc:CRC_INIT,a:1,b:0,context,query,image:beginCell().endCell()};
    } else {
        assert (op == 0x434f4e54 && in.senderAddress == contract.getAddress()) throw 401;
        j = Job.fromCell(req.loadRef());
        if (j.row == 128) {
            val answer = beginCell().storeUint(0x504e4721, 32).storeUint(j.theme, 8)
                .storeUint(j.seed, 19).storeUint(j.query,64).storeRef(finish(j,state.pages.mustGet(193 + light(j.seed)))).endCell();
            sendTo(j.buyer, answer);
            return;
        }
        val ord=j.theme>17 ? j.theme-3 : (j.theme as int);
        val page=state.pages.mustGet(1+16*(ord/6)+(j.row>>3));
        val tokens=dense6(j.context,page,16,mask);
        render(mutate j,state.pages,tokens);
    }
    sendTo(contract.getAddress(), beginCell().storeUint(0x434f4e54, 32).storeRef(j.toCell()).endCell());
}
fun onBouncedMessage(_in: InMessageBounced) {}