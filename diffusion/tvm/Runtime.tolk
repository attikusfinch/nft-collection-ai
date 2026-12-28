import "raster"

type Pages = map<uint10,cell>
type Grid = map<uint8,cell>
struct Inference {
    attrs: uint18
    seed: uint64
    step: uint16
    source: Grid
    dest: Grid
    tail: cell?
}

fun initInference(attrs:int, seed:int):Inference {
    return {attrs, seed, step:0, source:[], dest:[], tail:null};
}

// Executable pages must belong to the immutable model.
fun applyWords(b:array<int>, x:array<int>, code:cell):array<int> asm "CTOS" "BLESS" "EXECUTE"
fun applyMatrix(x:array<int>, code:cell):array<int> asm "CTOS" "BLESS" "EXECUTE"
fun digest(s:slice):int asm "SHA256U"

fun phaseAt(g:Grid,m:int,r:int,c:int):cell {
    return refAt(g.mustGet((r>>1)*(m>>1)+(c>>1)),2*(r&1)+(c&1));
}

// Fold nibbles into bytes, then bytes into lanes. SHA256U returns a
// big-endian integer. The least significant lane is the top left site.
const REP = 0x0001000100010001000100010001000100010001000100010001000100010001
fun drawPlane(seed:int,draw:int,p:int,n:int,a:int,old:array<int>):array<int> {
    var xs:array<int> = [];
    var j=0;
    val prefix=beginCell().storeUint(seed,64).storeUint(draw,8).storeUint(p,8);
    repeat(n) {
        var input=prefix;
        val h=digest(input.storeUint(j,8).endCell().beginParse());
        val z=(h & (3855*REP))+((h>>4) & (3855*REP));
        var u=(z & (255*REP))+((z>>8) & (255*REP))+2*REP;
        if(a!=0) {
            u=((a*old.get(j)+(64-a)*u+32*REP)>>6) & (63*REP);
        }
        xs.push(u);
        j+=1;
    }
    return xs;
}
