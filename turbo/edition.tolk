import "shared"
import "lanes"
const PAGE_COUNT = 137
const HEADERS = 133
const INPUT_MIN = 670000000

fun route(pages:Model,o:int,slot:int):cell {
    val pair=child(pages.mustGet(2*o+(slot>>3)).beginParse(),(slot>>1)&3);
    return child(pair.beginParse(),slot&1);
}

fun pick(pose:cell,seed:int):cell {
    var linked=pose.beginParse();
    repeat(4) {
        if(linked.preloadUint(19)==seed) { return linked.preloadRef(); }
        assert(linked.remainingRefsCount()>1) throw 404;
        linked=child(linked,1).beginParse();
    }
    throw 404;
}

fun start(mutate req:slice,owner:address,pages:Model):Job {
    val theme=req.loadUint(8);
    assert(theme<63 && (theme<15 || theme>17)) throw 404;
    val o=ordinal(theme);
    var seed=0;
    if(req.isEmpty()) {
        random.initialize();
        val index=random.range(64);
        var list=route(pages,o,index>>2).beginParse();
        repeat(index&3) { list=child(list,1).beginParse(); }
        seed=list.preloadUint(19);
    } else { seed=req.loadUint(19); }
    val query=req.isEmpty()?0:req.loadUint(64);
    req.assertEnd();
    val pose=route(pages,o,seed>>15);
    var info=pose.beginParse();
    info.skipBits(19);
    val origin=info.loadUint(8);
    val emb=pick(pose,seed);
    // PNG's two check words depend only on the deterministic edition input.
    // The image itself is generated below, from the compiled 8x8 projection.
    val tail=beginCell().storeUint(emb.beginParse().preloadUint(64),64)
        .storeUint(0x0000000049454e44ae426082,96).endCell();
    return {buyer:owner,theme,seed,query,step:0,remaining:16,origin,
        image:tail,grid:[],pair:null,aux:emb,dynamic:false};
}

fun advance(mutate j:Job,pages:Model):bool {
    val o=ordinal(j.theme);
    val bank=(j.seed>>15)&1;
    val group=8*bank+4*(j.seed>>18)+(o/15);
    val program=child(pages.mustGet(128+(group>>2)).beginParse(),group&3);
    if(j.step<4) {
        // Unpack once in the least expensive projection step. Preserve
        // the three remaining groups for the two-band steps below.
        val p=3-j.step;
        var x:array<int>;
        var previous:array<int>;
        if(p==3) {
            val emb=j.aux!;
            x=activations(emb,3);
            previous=activations(emb,2);
            val tail=beginCell().endCell();
            j.aux=beginCell().storeRef(save32(activations(emb,0),tail))
                .storeRef(save32(activations(emb,1),tail))
                .storeRef(save32(previous,tail)).endCell();
        } else {
            val saved=j.aux!.beginParse();
            x=read32(child(saved,p));
            previous=p==0 ? x : read32(child(saved,p-1));
            if(p==0){j.aux=null;}
        }
        val proj=child(pages.mustGet(120+(group>>1)).beginParse(),group&1);
        storeRows(mutate j.grid,p,runLayer(neighborInput(x,previous,p),proj));
        j.step+=1;
        renderBands(mutate j,program,j.step==1 ? 1 : 2);
        return false;
    }
    flushBand(mutate j);
    if(canEnhance(j)) {
        val face=pages.mustGet(132).beginParse();
        finishTriplet(mutate j,route(pages,o,j.seed>>15),child(face,2*bank),child(face,2*bank+1),program);
    } else {
        renderBands(mutate j,program,4);
    }
    return j.remaining==0 && j.pair==null;
}
