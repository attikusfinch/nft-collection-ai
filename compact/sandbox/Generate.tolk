import "kernels.tolk"

type Pages = map<uint8, cell>
struct Store {
    count: uint8
    expected: uint256
    mask: uint256
    pages: Pages
}

// Jobs occupy one of eight transient slots or travel in the message.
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
    phase: uint8
    site: uint8
    grid: Pages
    nextGrid: Pages
}

@inline
fun crcByte(lo: array<int>, hi: array<int>, crc: int, byte: int): int {
    val i = crc ^ byte;
    return (crc >> 8) ^ lo.get(i & 15) ^ hi.get((i >> 4) & 15);
}

// Convert the network's sixteen 8x8 outputs to eight indexed PNG scanlines.

fun crcTable():array<int> asm "0 PUSHINT 1996959894 PUSHINT 3993919788 PUSHINT 2567524794 PUSHINT 124634137 PUSHINT 1886057615 PUSHINT 3915621685 PUSHINT 2657392035 PUSHINT 249268274 PUSHINT 2044508324 PUSHINT 3772115230 PUSHINT 2547177864 PUSHINT 162941995 PUSHINT 2125561021 PUSHINT 3887607047 PUSHINT 2428444049 PUSHINT 498536548 PUSHINT 1789927666 PUSHINT 4089016648 PUSHINT 2227061214 PUSHINT 450548861 PUSHINT 1843258603 PUSHINT 4107580753 PUSHINT 2211677639 PUSHINT 325883990 PUSHINT 1684777152 PUSHINT 4251122042 PUSHINT 2321926636 PUSHINT 335633487 PUSHINT 1661365465 PUSHINT 4195302755 PUSHINT 2366115317 PUSHINT 997073096 PUSHINT 1281953886 PUSHINT 3579855332 PUSHINT 2724688242 PUSHINT 1006888145 PUSHINT 1258607687 PUSHINT 3524101629 PUSHINT 2768942443 PUSHINT 901097722 PUSHINT 1119000684 PUSHINT 3686517206 PUSHINT 2898065728 PUSHINT 853044451 PUSHINT 1172266101 PUSHINT 3705015759 PUSHINT 2882616665 PUSHINT 651767980 PUSHINT 1373503546 PUSHINT 3369554304 PUSHINT 3218104598 PUSHINT 565507253 PUSHINT 1454621731 PUSHINT 3485111705 PUSHINT 3099436303 PUSHINT 671266974 PUSHINT 1594198024 PUSHINT 3322730930 PUSHINT 2970347812 PUSHINT 795835527 PUSHINT 1483230225 PUSHINT 3244367275 PUSHINT 3060149565 PUSHINT 1994146192 PUSHINT 31158534 PUSHINT 2563907772 PUSHINT 4023717930 PUSHINT 1907459465 PUSHINT 112637215 PUSHINT 2680153253 PUSHINT 3904427059 PUSHINT 2013776290 PUSHINT 251722036 PUSHINT 2517215374 PUSHINT 3775830040 PUSHINT 2137656763 PUSHINT 141376813 PUSHINT 2439277719 PUSHINT 3865271297 PUSHINT 1802195444 PUSHINT 476864866 PUSHINT 2238001368 PUSHINT 4066508878 PUSHINT 1812370925 PUSHINT 453092731 PUSHINT 2181625025 PUSHINT 4111451223 PUSHINT 1706088902 PUSHINT 314042704 PUSHINT 2344532202 PUSHINT 4240017532 PUSHINT 1658658271 PUSHINT 366619977 PUSHINT 2362670323 PUSHINT 4224994405 PUSHINT 1303535960 PUSHINT 984961486 PUSHINT 2747007092 PUSHINT 3569037538 PUSHINT 1256170817 PUSHINT 1037604311 PUSHINT 2765210733 PUSHINT 3554079995 PUSHINT 1131014506 PUSHINT 879679996 PUSHINT 2909243462 PUSHINT 3663771856 PUSHINT 1141124467 PUSHINT 855842277 PUSHINT 2852801631 PUSHINT 3708648649 PUSHINT 1342533948 PUSHINT 654459306 PUSHINT 3188396048 PUSHINT 3373015174 PUSHINT 1466479909 PUSHINT 544179635 PUSHINT 3110523913 PUSHINT 3462522015 PUSHINT 1591671054 PUSHINT 702138776 PUSHINT 2966460450 PUSHINT 3352799412 PUSHINT 1504918807 PUSHINT 783551873 PUSHINT 3082640443 PUSHINT 3233442989 PUSHINT 3988292384 PUSHINT 2596254646 PUSHINT 62317068 PUSHINT 1957810842 PUSHINT 3939845945 PUSHINT 2647816111 PUSHINT 81470997 PUSHINT 1943803523 PUSHINT 3814918930 PUSHINT 2489596804 PUSHINT 225274430 PUSHINT 2053790376 PUSHINT 3826175755 PUSHINT 2466906013 PUSHINT 167816743 PUSHINT 2097651377 PUSHINT 4027552580 PUSHINT 2265490386 PUSHINT 503444072 PUSHINT 1762050814 PUSHINT 4150417245 PUSHINT 2154129355 PUSHINT 426522225 PUSHINT 1852507879 PUSHINT 4275313526 PUSHINT 2312317920 PUSHINT 282753626 PUSHINT 1742555852 PUSHINT 4189708143 PUSHINT 2394877945 PUSHINT 397917763 PUSHINT 1622183637 PUSHINT 3604390888 PUSHINT 2714866558 PUSHINT 953729732 PUSHINT 1340076626 PUSHINT 3518719985 PUSHINT 2797360999 PUSHINT 1068828381 PUSHINT 1219638859 PUSHINT 3624741850 PUSHINT 2936675148 PUSHINT 906185462 PUSHINT 1090812512 PUSHINT 3747672003 PUSHINT 2825379669 PUSHINT 829329135 PUSHINT 1181335161 PUSHINT 3412177804 PUSHINT 3160834842 PUSHINT 628085408 PUSHINT 1382605366 PUSHINT 3423369109 PUSHINT 3138078467 PUSHINT 570562233 PUSHINT 1426400815 PUSHINT 3317316542 PUSHINT 2998733608 PUSHINT 733239954 PUSHINT 1555261956 PUSHINT 3268935591 PUSHINT 3050360625 PUSHINT 752459403 PUSHINT 1541320221 PUSHINT 2607071920 PUSHINT 3965973030 PUSHINT 1969922972 PUSHINT 40735498 PUSHINT 2617837225 PUSHINT 3943577151 PUSHINT 1913087877 PUSHINT 83908371 PUSHINT 2512341634 PUSHINT 3803740692 PUSHINT 2075208622 PUSHINT 213261112 PUSHINT 2463272603 PUSHINT 3855990285 PUSHINT 2094854071 PUSHINT 198958881 PUSHINT 2262029012 PUSHINT 4057260610 PUSHINT 1759359992 PUSHINT 534414190 PUSHINT 2176718541 PUSHINT 4139329115 PUSHINT 1873836001 PUSHINT 414664567 PUSHINT 2282248934 PUSHINT 4279200368 PUSHINT 1711684554 PUSHINT 285281116 PUSHINT 2405801727 PUSHINT 4167216745 PUSHINT 1634467795 PUSHINT 376229701 PUSHINT 2685067896 PUSHINT 3608007406 PUSHINT 1308918612 PUSHINT 956543938 PUSHINT 2808555105 PUSHINT 3495958263 PUSHINT 1231636301 PUSHINT 1047427035 PUSHINT 2932959818 PUSHINT 3654703836 PUSHINT 1088359270 PUSHINT 936918000 PUSHINT 2847714899 PUSHINT 3736837829 PUSHINT 1202900863 PUSHINT 817233897 PUSHINT 3183342108 PUSHINT 3401237130 PUSHINT 1404277552 PUSHINT 615818150 PUSHINT 3134207493 PUSHINT 3453421203 PUSHINT 1423857449 PUSHINT 601450431 PUSHINT 3009837614 PUSHINT 3294710456 PUSHINT 1567103746 PUSHINT 711928724 PUSHINT 3020668471 PUSHINT 3272380065 PUSHINT 1510334235 PUSHINT 255 PUSHINT TUPLEVAR"
fun byteIndex(x:int):int asm "8 MODPOW2#"
@inline
fun crcStep(tab:array<int>,crc:int,v:int):int {
    val i=byteIndex(crc^v);
    return (crc>>8) ^ (i==255 ? 755167117 : tab.get(i));
}
fun writeBand(mutate j:Job) {
    val tab=crcTable();
    var a=j.a;
    var b=j.b;
    var crc=j.crc;
    var tail=j.image;
    var pieces:array<slice> = [];
    var i=0;
    repeat(16) {
        pieces.push(j.nextGrid.mustGet(i).beginParse());
        i+=1;
    }
    repeat(8) {
        crc=crcStep(tab,crc,0);
        b+=a;
        var col=0;
        var chunk=beginCell().storeUint(0,8);
        repeat(2) {
            repeat(8) {
                var tile=pieces.get(col);
                var piece=tile.loadBits(64);
                pieces.set(tile,col);
                chunk.storeSlice(piece);
                val v0=piece.loadUint(8); crc=crcStep(tab,crc,v0); a+=v0; b+=a;
val v1=piece.loadUint(8); crc=crcStep(tab,crc,v1); a+=v1; b+=a;
val v2=piece.loadUint(8); crc=crcStep(tab,crc,v2); a+=v2; b+=a;
val v3=piece.loadUint(8); crc=crcStep(tab,crc,v3); a+=v3; b+=a;
val v4=piece.loadUint(8); crc=crcStep(tab,crc,v4); a+=v4; b+=a;
val v5=piece.loadUint(8); crc=crcStep(tab,crc,v5); a+=v5; b+=a;
val v6=piece.loadUint(8); crc=crcStep(tab,crc,v6); a+=v6; b+=a;
val v7=piece.loadUint(8); crc=crcStep(tab,crc,v7); a+=v7; b+=a;
                col+=1;
            }
            tail=chunk.storeRef(tail).endCell();
            chunk=beginCell();
        }

    }
    j.a=a%65521;
    j.b=b%65521;
    j.crc=crc;
    j.image=tail;
    j.row+=8;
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
// Keep only the output band in Job. Codes stay in the read-only model pages.
fun restorePatch(tile: cell, codes: slice, first: cell, last: cell, mask: int): cell {
    var pix=tile.beginParse();
    var xs:array<int> = [];
    var sum=0;
    repeat(4) {
        var word=0;
        repeat(16) {
            val v=pix.loadUint(8)>>2;
            word=(word<<16)|v;
            sum+=v;
        }
        xs.push(word);
    }
    var word=0;
    repeat(16) {
        val v=codes.loadUint(6);
        word=(word<<16)|v;
        sum+=v;
    }
    xs.push(word);
    return restoreNet(xs,-(sum<<5),first,last,tile.beginParse());
}

fun restoreBand(mutate j: Job, route: cell, first: cell, last: cell, mask: int) {
    val poses=createMapFromLowLevelDict<uint8,cell>(route.beginParse().loadDict());
    val key=2*((j.seed>>16)&3)+(j.seed>>18);
    var codes=poses.mustGet(key).beginParse();
    val origin=codes.loadUint(8);
    val row=(j.row>>3)-(origin>>4);
    if(row<0 || row>=6 || j.site==22) {
        writeBand(mutate j);
        j.nextGrid=[];
        j.site=0;
        return;
    }
    repeat(row) { codes=codes.loadRef().beginParse(); }
    codes.skipBits((j.site-16)*96);
    repeat(3) {
        val col=(origin&15)+j.site-16;
        val tile=j.nextGrid.mustGet(col);
        j.nextGrid.set(col,restorePatch(tile,codes,first,last,mask));
        codes.skipBits(96);
        j.site+=1;
    }
}
// Two horizontally adjacent 2x2 neighborhoods share the middle column.
// Weight groups arrive in the order lower-right, lower-left, upper-right, upper-left.
fun pair(p0:cell,p1:cell,p2:cell,p3:cell,p4:cell,p5:cell,weights:cell,mask:int):(cell,cell) {
    var s0=p0.beginParse(); var s1=p1.beginParse(); var s2=p2.beginParse();
    var s3=p3.beginParse(); var s4=p4.beginParse(); var s5=p5.beginParse();
    val mid=s1.loadUint(20)+s4.loadUint(20);
    val lo= -mid-s0.loadUint(20)-s3.loadUint(20);
    val hi= -mid-s2.loadUint(20)-s5.loadUint(20);
    val x0=s0.loadUint(246); val x1=s1.loadUint(246); val x2=s2.loadUint(246);
    val x3=s3.loadUint(246); val x4=s4.loadUint(246); val x5=s5.loadUint(246);
    var cursor=weights.beginParse();
    var left=beginCell();
    var right=beginCell();
    repeat(4) {
        var coeff=cursor;
        var page=cursor.loadRef();
        cursor=cursor.loadRef().beginParse();
        (left,right)=pairChunk(x5,x4,x3,x2,x1,x0,lo,hi,left,right,coeff,page);
    }
    return (left.endCell(),right.endCell());
}
fun onInternalMessage(in: InMessage) {
    var req = in.body;
    if (req.isEmpty()) { return; }
    var state = Store.fromCell(contract.getData());
    val op = req.loadUint(32);
    if (op == 0x55504c44) {
        assert (state.count < 231 && in.body.hash() == state.expected) throw 403;
        state.expected = req.loadUint(256);
        state.pages.set(state.count, req.loadRef());
        state.count += 1;
        contract.setData(state.toCell());
        return;
    }
    assert (state.count == 231) throw 409;
    val mask = state.mask;
    var j: Job;
    var slot=0;
    if (op == 0x41555241) {
        assert (in.valueCoins >= 7200000000) throw 402;
        val theme = req.loadUint(8);
        assert (theme < 63 && (theme < 15 || theme > 17)) throw 404;
        random.initialize();
        val seed = req.isEmpty() ? random.range(524288) : req.loadUint(19);
        val query = req.isEmpty() ? 0 : req.loadUint(64);
        req.assertEnd();
        var attempt=0;
        while (slot==0 && attempt<8) {
            val candidate=232+((query+attempt)&7);
            if (!state.pages.exists(candidate)) { slot=candidate; }
            attempt+=1;
        }

var tables=state.pages.mustGet(0).beginParse();
        val normal=createMapFromLowLevelDict<uint8,cell>(tables.loadDict());
        val classes=createMapFromLowLevelDict<uint8,cell>(tables.loadDict());
        var cond=classes.mustGet(theme).beginParse();
        var sum=0;
        var tail=beginCell().endCell();
        var rng=seed&65535;
        val mode=seed>>18;
        var laneIndex=0;
        var part=0;
        repeat(4) {
            var word=0;
            repeat(16) {
                var lane=0;
                if (part<2) {
                    rng=(1664525*rng+1013904223)&0xffffffff;
                    lane=normal.mustGet(rng>>24).beginParse().loadUint(8);
                    if(laneIndex<2) {
                        lane=((seed>>(16+laneIndex))&1)*63;
                    }
                    laneIndex+=1;
                } else {
                    lane=cond.loadUint(8);
                }
                word=(word<<16)|lane;
                sum+=lane;
            }
            tail=beginCell().storeUint(word,246).storeRef(tail).endCell();
            part+=1;
        }
        val input=beginCell().storeUint(sum<<5,20).storeRef(tail).endCell();
        val h=dense4(input,state.pages.mustGet(1+82*mode),8,mask);
        val context=dense8(h,state.pages.mustGet(2+82*mode),8,mask);
        j={buyer:in.senderAddress,theme,seed,row:0,crc:CRC_INIT,a:1,b:0,context,query,image:beginCell().endCell(),phase:4,site:0,grid:[],nextGrid:[]};
    } else {
        assert (in.senderAddress == contract.getAddress()) throw 401;
        if (op == 0x534c4f54) {
            slot=req.loadUint(8);
            assert (slot>=232 && slot<240) throw 401;
            j=Job.fromCell(state.pages.mustGet(slot));
        } else {
            assert (op == 0x434f4e54) throw 401;
            j=Job.fromCell(req.loadRef());
        }
        req.assertEnd();
        if (j.row == 128) {
            if (slot!=0) {
                state.pages.delete(slot);
                contract.setData(state.toCell());
            }
            val answer = beginCell().storeUint(0x504e4721, 32).storeUint(j.theme, 8)
                .storeUint(j.seed, 19).storeUint(j.query,64).storeRef(finish(j,state.pages.mustGet(227 + light(j.seed)))).endCell();
            sendTo(j.buyer, answer);
            return;
        }
        val ordinal=j.theme>=18 ? j.theme-3 : (j.theme as int);
        val index=20*(ordinal/15)+82*(j.seed>>18);
        if (j.phase==4) {
            // Prepend the pose features to the reversed 16-lane context chain.
            j.context=pose(j.context,state.pages.mustGet(index+3),8,mask);
            j.phase=0;
        } else if (j.phase==0) {
            repeat(2) {
                var src=dense16(j.context,state.pages.mustGet(index+4+j.site),4,mask).beginParse();
                val offset=src.loadUint(20);
                src=src.loadRef().beginParse();
                val d=src.loadUint(246);
                src=src.loadRef().beginParse();
                val c=src.loadUint(246);
                src=src.loadRef().beginParse();
                val b=src.loadUint(246);
                src=src.loadRef().beginParse();
                val a=src.loadUint(246);
                j.grid.set(j.site,beginCell().storeUint(offset,20).storeUint(a,246)
                    .storeUint(b,246).storeUint(c,246).storeUint(d,246).endCell());
                j.site+=1;
            }
            if (j.site==16) {
                j.site=0;
                j.phase=1;
                j.context=beginCell().endCell();
            }
        } else if (j.phase==1 || j.phase==2) {
            val first=j.phase==1;
            val n=first ? 4 : 8;
            val weights=state.pages.mustGet(index+(first ? 20 : 21));
            repeat(first ? 1 : 4) {
                val k=j.site;
                val row=k/n;
                val col=k%n;
                val right=first ? min(col+1,n-1) : max(col-1,0);
                val down=first ? min(row+1,n-1) : max(row-1,0);
                val p0=j.grid.mustGet(k);
                val p1=j.grid.mustGet(row*n+right);
                val p2=j.grid.mustGet(down*n+col);
                val p3=j.grid.mustGet(down*n+right);
                val y=first ? conv16(p0,p1,p2,p3,weights,mask) : conv8(p0,p1,p2,p3,weights,mask);
                var channel=0;
                repeat(4) {
                    val dst=(2*row+(channel>>1))*2*n+2*col+(channel&1);
                    j.nextGrid.set(dst,y.get(first ? channel : 3-channel));
                    channel+=1;
                }
                j.site+=1;
            }
            if (j.site==n*n) {
                j.grid=j.nextGrid;
                j.nextGrid=[];
                j.phase+=1;
                j.site=0;
            }
        } else if (j.site<16) {
            val weights=state.pages.mustGet(index+22);
            val row=j.row>>3;
            var col=j.site;
            var left=j.grid.mustGet(row*16+col);
            var below=j.grid.mustGet(min(15,row+1)*16+col);
            val next=min(15,row+1)*16;
            repeat(4) {
                val k=min(15,col+2);
                val mid=j.grid.mustGet(row*16+col+1);
                val bottom=j.grid.mustGet(next+col+1);
                val right=j.grid.mustGet(row*16+k);
                val diagonal=j.grid.mustGet(next+k);
                val (a,b)=pair(left,mid,right,below,bottom,diagonal,weights,mask);
                j.nextGrid.set(col,a);
                j.nextGrid.set(col+1,b);
                if(slot==0){
                    j.grid.delete(row*16+col);
                    j.grid.delete(row*16+col+1);
                }
                left=right;
                below=diagonal;
                col+=2;
            }
            j.site=col;
        } else {
            restoreBand(mutate j,state.pages.mustGet(167+ordinal),state.pages.mustGet(165),state.pages.mustGet(166),mask);
        }
    }
    if (slot!=0) {
        state.pages.set(slot,j.toCell());
        contract.setData(state.toCell());
        sendTo(contract.getAddress(),beginCell().storeUint(0x534c4f54,32).storeUint(slot,8).endCell());
    } else {
        sendTo(contract.getAddress(),beginCell().storeUint(0x434f4e54,32).storeRef(j.toCell()).endCell());
    }
}
fun onBouncedMessage(_in: InMessageBounced) {}