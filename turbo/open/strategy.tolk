import "lanes"
import "shared"
import "layers"
import "digest"

const PAGE_COUNT = 213
const HEADERS = 209
const INPUT_MIN = 960000000

fun routing(cls:cell,slot:int):cell {
    return child(child(cls.beginParse(),slot>>2).beginParse(),slot&3);
}

fun suffix(pose:cell,seed:int):cell? {
    if(WEBP){return beginCell().endCell();}
    var linked=pose.beginParse();
    linked.skipBits(891);
    if(linked.preloadUint(1)==0) { return null; }
    linked=pose.beginParse();
    repeat(4) {
        if(linked.preloadUint(19)==seed) {
            linked.skipBits(892);
            return beginCell().storeUint(linked.loadUint(64),64)
                .storeUint(0x0000000049454e44ae426082,96).endCell();
        }
        if(linked.remainingRefsCount()==1) {return null;}
        linked=child(linked,1).beginParse();
    }
    return null;
}

fun start(mutate req:slice,owner:address,pages:Model):Job {
    val theme=req.loadUint(8);
    assert(theme<63 && (theme<15 || theme>17)) throw 404;
    random.initialize();
    val seed=req.isEmpty()?random.range(524288):req.loadUint(19);
    val query=req.isEmpty()?0:req.loadUint(64);
    req.assertEnd();
    val cls=pages.mustGet(ordinal(theme));
    val pose=routing(cls,seed>>15);
    var info=pose.beginParse();
    info.skipBits(19);
    val origin=info.loadUint(8);
    val tail=suffix(pose,seed);
    return {buyer:owner,theme,seed,query,step:10,remaining:16,origin,
        image:tail ?? beginCell().endCell(),grid:[],pair:null,aux:null,dynamic:tail==null};
}

// Each of the four quarter planes contains 32 channels, one register per
// channel. Turn those into four groups of two interleaved eight-pixel rows.
fun split4(raw:cell):cell {
    val x=read128(raw);
    var a:array<int> = [];
    var b:array<int> = [];
    var c:array<int> = [];
    var d:array<int> = [];
    var j=0;
    repeat(32) {
        val (p0,p1)=mix16(x.get(j),x.get(j+64));
        val (p2,p3)=mix16(x.get(j+32),x.get(j+96));
        val (lo,third)=mix32(p0,p2);
        val (next,hi)=mix32(p1,p3);
        a.push(lo);
        b.push(next);
        c.push(third);
        d.push(hi);
        j+=1;
    }
    val tail=beginCell().endCell();
    return beginCell().storeRef(save32(a,tail)).storeRef(save32(b,tail))
        .storeRef(save32(c,tail)).storeRef(save32(d,tail)).endCell();
}

fun advance(mutate j:Job,pages:Model):bool {
    val o=ordinal(j.theme);
    val bank=(j.seed>>15)&1;
    val base=61+9*(bank*8+4*(j.seed>>18)+o/15);
    if(j.step>=10 && j.step<=12) {
        // 2 + 3 + 3 groups of 128 outputs. The first transaction also
        // computes the class and noise context. Keep two groups per upload.
        var xs:array<int>;
        var cls:slice;
        var input:cell;
        if(j.step==10) {
            cls=routing(pages.mustGet(o),j.seed>>15).beginParse().preloadRef().beginParse();
            xs=context(mutate cls,pages.mustGet(60),j.seed,pages.mustGet(base));
            var padded=xs;
            padded.push(0);
            padded.push(0);
            input=save12(padded,beginCell().endCell());
            j.pair=beginCell().endCell();
        } else {
            var saved=j.aux!.beginParse();
            input=saved.loadRef();
            cls=saved.loadRef().beginParse();
            xs=cut10(read12(input));
        }
        var part=j.step==10 ? 7 : j.step==11 ? 5 : 2;
        repeat(j.step==10 ? 2 : 3) {
            val prog=child(pages.mustGet(base+1+(part>>1)).beginParse(),part&1);
            j.pair=save8(mat10(xs,prog,8,mutate cls),j.pair!);
            part-=1;
        }
        if(j.step==12) {
            j.aux=beginCell().endCell();
            j.step=15;
        } else {
            j.aux=beginCell().storeRef(input).storeRef(beginCell().storeSlice(cls).endCell()).endCell();
            j.step+=1;
        }
        return false;
    }
    if(j.step==15 || j.step==16) {
        val y=wide(read64(j.pair!),pages.mustGet(base+21-j.step));
        j.aux=save64(y,j.aux!);
        j.step+=1;
        if(j.step==17) {
            j.pair=null;
            j.step=0;
        }
        return false;
    }
    if(!TABLE && j.step==6){return finishChunk(mutate j,128);}
    val program=pages.mustGet(base+8);
    if(j.step<4) {
        if(j.step==0){ j.aux=split4(j.aux!); }
        val src=j.aux!.beginParse();
        val y=3-j.step;
        val xs=read32(child(src,y));
        val prev=y==0 ? xs : read32(child(src,y-1));
        val patch=neighborInput(xs,prev,y);
        storeRows(mutate j.grid,y,runLayer(patch,pages.mustGet(base+7)));
        renderBands(mutate j,program,j.step==0 ? 1 : 2);
        j.step+=1;
        if(j.step==4) { j.aux=null; }
        return false;
    }
    flushBand(mutate j);
    if(canEnhance(j)) {
        val pose=routing(pages.mustGet(o),j.seed>>15);
        finishTriplet(mutate j,pose,pages.mustGet(205+2*bank),pages.mustGet(206+2*bank),program);
    } else {
        renderBands(mutate j,program,4);
    }
    if(j.remaining>0 || j.pair!=null) {return false;}
    if(TABLE){assert(!j.dynamic) throw 408;return true;}
    if(startChunk(mutate j)){return true;}
    // Leave headroom for the four-band case. Six scanlines here make
    // room for the rest of the digest and the PNG trailer in one step.
    return finishChunk(mutate j,6);
}
