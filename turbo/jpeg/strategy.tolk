import "shared"
import "kernel"
import "render"
import "lanes"

const PAGE_COUNT = 125
const HEADERS = 121

fun start(mutate req:slice,owner:address,pages:Model):Job {
    val theme=req.loadUint(8);
    assert(theme<63 && (theme<15 || theme>17)) throw 404;
    val seed=req.loadUint(19);
    val query=req.isEmpty()?0:req.loadUint(64);
    req.assertEnd();
    val slot=(seed>>15)&7;
    val group=(ordinal(theme)+37*slot)%60;
    val poses=pages.mustGet(2*group+(seed>>18));
    val pose=child(child(poses.beginParse(),slot>>2).beginParse(),slot&3);
    return {buyer:owner,theme,seed,query,step:0,remaining:0,origin:0,
        image:beginCell().endCell(),grid:[],pair:pose,aux:null,dynamic:false};
}

fun advance(mutate j:Job,pages:Model):bool {
    val z=latent(j.seed,pages.mustGet(120));
    val light=(j.seed^(j.seed>>7)^(j.seed>>14))&3;
    j.image=jpegScans(z,j.pair!,light);
    return true;
}
