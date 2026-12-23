import "raster"

type Pages = map<uint10,cell>
type Grid = map<uint8,cell>
struct Inference {
    attrs: uint16
    seed: uint64
    step: uint8
    hidden: cell?
    source: Grid
    dest: Grid
    bands: Bands
}

fun initInference(attrs:int,seed:int):Inference {
    return {attrs,seed,step:0,hidden:null,source:[],dest:[],bands:[]};
}

// Only executable cells in the immutable, hash-committed model are called.
fun applyWords(bias:array<int>,xs:array<int>,code:cell):array<int> asm "CTOS" "BLESS" "EXECUTE"
fun applyMatrix(xs:array<int>,code:cell):array<int> asm "CTOS" "BLESS" "EXECUTE"
fun digest(s:slice):int asm "SHA256U"

fun token(root:cell,id:int):cell {
    return refAt(refAt(root,id>>2),id&3);
}

fun quad(src:Grid,m:int,r:int,c:int):cell {
    return refAt(src.mustGet((r>>1)*(m>>1)+(c>>1)),((r&1)<<1)+(c&1));
}

fun advanceLayer(mutate job:Inference) {
    job.source=job.dest;
    job.dest=[];
}
