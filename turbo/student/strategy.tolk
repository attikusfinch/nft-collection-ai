import "shared"
import "kernel"
import "render"
import "digest"
import "lanes"

const PAGE_COUNT = 129
const HEADERS = 125
const INPUT_MIN = 210000000

fun start(mutate req:slice,owner:address,pages:Model):Job {
    val theme=req.loadUint(8);
    assert(theme<63 && (theme<15 || theme>17)) throw 404;
    random.initialize();
    val seed=req.isEmpty()?random.range(524288):req.loadUint(19);
    val query=req.isEmpty()?0:req.loadUint(64);
    req.assertEnd();
    val o=ordinal(theme);
    val slot=(seed>>15)&7;
    val group=DELTA_HEADER ? (o+37*slot)%60 : o;
    val poses=pages.mustGet(2*group+(seed>>18));
    val pose=child(child(poses.beginParse(),slot>>2).beginParse(),slot&3);
    var s=pose.beginParse();
    var tail=beginCell().endCell();
    var dynamic=true;
    if(WEBP) {
        dynamic=false;
    } else if(GIF) {
        tail=beginCell().storeUint(0x0181003b,32).endCell();
        dynamic=false;
    } else if(s.loadUint(1)!=0) {
        repeat(4) {
            val same=s.loadUint(19)==seed;
            val words=s.loadUint(64);
            if(same) {
                dynamic=false;
                tail=beginCell().storeUint(words,64).storeUint(0x0000000049454e44ae426082,96).endCell();
            }
        }
    }
    return {buyer:owner,theme,seed,query,step:0,remaining:16,origin:0,
        image:tail,grid:[],pair:pose,aux:null,dynamic};
}

fun advance(mutate j:Job,pages:Model):bool {
    if(!SINGLE_STEP && j.step==6){return finishChunk(mutate j,128);}
    val z=latent(j.seed,pages.mustGet(124));
    val group=2*((j.seed>>15)&1)+(j.seed>>18);
    val net=child(pages.mustGet(120+group).beginParse(),ordinal(j.theme)/15);
    if(SINGLE_STEP){assert(!j.dynamic) throw 408;}
    j.image=render(z,j.pair!,net,j.image,SINGLE_STEP || !j.dynamic);
    if(SINGLE_STEP){return true;}
    j.pair=null;
    if(startChunk(mutate j)){return true;}
    return finishChunk(mutate j,23);
}
