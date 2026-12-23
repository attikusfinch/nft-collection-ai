import "shared"
import "render"
import "lanes"

const PAGE_COUNT = 125
const HEADERS = 121

fun selectBank(pages:Model,o:int,seed:int):cell {
    val group=child(pages.mustGet(120).beginParse(),o/15);
    return child(group.beginParse(),((seed>>17)&2)|((seed>>15)&1));
}

fun selectPose(pages:Model,o:int,seed:int):cell {
    val slot=(seed>>15)&7;
    val group=(o+37*slot)%60;
    val poses=pages.mustGet(2*group+(seed>>18));
    return child(child(poses.beginParse(),slot>>2).beginParse(),slot&3);
}

fun assembleHeader(tail:cell,head:cell):cell asm
    "CTOS 3 PUSHINT <{ LDREF NEWC STSLICE s1 s2 XCHG STREF ENDC SWAP CTOS }>CONT REPEAT DROP"

// Use precisely the same selectors and scan generator for the batch
// verifier and collection getter as for orders in the sales contract.
fun start(mutate req:slice,owner:address,pages:Model):Job {
    val theme=req.loadUint(8);
    assert(theme<63 && (theme<15 || theme>17)) throw 404;
    val seed=req.loadUint(19);
    val query=req.isEmpty()?0:req.loadUint(64);
    req.assertEnd();
    val o=ordinal(theme);
    return {buyer:owner,theme,seed,query,step:0,remaining:0,origin:0,
        image:beginCell().endCell(),grid:[],pair:selectPose(pages,o,seed),aux:selectBank(pages,o,seed),dynamic:false};
}

fun advance(mutate j:Job,_pages:Model):bool {
    val light=(j.seed^(j.seed>>7)^(j.seed>>14))&3;
    j.image=jpegScans(j.seed,j.pair!,light,j.aux!);
    return true;
}
