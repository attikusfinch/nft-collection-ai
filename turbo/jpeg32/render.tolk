import "kernel"

// This program comes exclusively from the hash-committed bank page.
// Never pass a cell from a mint body or a getter argument to BLESS.
fun projectBank(a:int,b:int,c:int,d:int,e:int,f:int,g:int,bank:cell):(int,int,int,int,int,int,int,int,int,int) asm
    "CTOS BLESS EXECUTE 7 10 BLKDROP2"

@inline
fun signedValue(table:slice,v:int):int {
    val flip=-(v>>7);
    table.skipBits(((v^flip)&127)*5);
    return (table.preloadUint(5)-32)^flip;
}

// u stores 32 signed differences with zero point 128. Propagate the
// highest set bit downwards without entering adjacent bytes. A category
// of k bits consumes an 8-k bit prefix and k amplitude bits.
@inline
fun encodeDC(u:int):int {
    val flag=u&(128*ONES);
    val positive=mulDivFloor(flag,255,128);
    val m=128*ONES-(u^positive)-(flag>>7);
    var k=m|((m>>1)&(63*ONES));
    k|=(k>>2)&(63*ONES);
    k|=(k>>4)&(15*ONES);
    return u-k-(k&positive)+126*ONES;
}

@inline
fun combine(a:int,c:int):int {
    return (a&(65280*REP))|((c>>8)&(255*REP));
}

// One cell per 32 output bytes. Bias is one signed packed integer. Only
// the final values have byte boundaries, intermediate sums can borrow
// from their neighbours. Census checks those boundaries on every seed.
@inline
fun coefficients(x:int,mutate n:cell,uv:bool,mutate left:int):int {
    var r=n.beginParse();
    val bias=r.loadInt(257);
    var word=0;
    if(uv){
        val sub=x&r.loadUint(256);
        word=((x>>1)&r.loadUint(255))+((x>>2)&r.loadUint(254))-sub+bias;
    }else{
        word=x-((x>>1)&r.loadUint(255))-((x>>2)&r.loadUint(254))+bias+((x>>3)&r.loadUint(253));
    }
    n=r.loadRef();
    word+=128*ONES;
    val diff=word-(word>>8)-(left<<248)+128*ONES;
    left=word&255;
    return encodeDC(diff);
}

fun jpegScans(seed:int,features:cell,light:int,bank:cell):cell {
    var s=features.beginParse();
    var next=s.loadRef();
    val tail=s.loadRef();
    s.skipBits(24*light);
    var left=128-s.loadInt(8);
    val (u,v,w,x,y,z,t)=latentInputs(seed);
    var (a,c,da,dc,qa,qc,cb0,cb1,cb2,cb3)=projectBank(u,v,w,x,y,z,t,bank);
    var words:array<int> = [];
    // Evaluate the quadratic by second differences. Stop the recurrence
    // at row pair seven, the last one inside the certified domain.
    repeat(7) {
        words.push(coefficients(combine(a,c),mutate next,false,mutate left));
        a+=da;
        c+=dc;
        da+=qa;
        dc+=qc;
    }
    val last=coefficients(combine(a,c),mutate next,false,mutate left);
    var first=beginCell().storeUint(words.get(0),256).storeUint(words.get(1),256).storeUint(words.get(2),256);
    var second=beginCell().storeUint(words.get(3),256).storeUint(words.get(4),256).storeUint(words.get(5),256);
    var third=beginCell().storeUint(words.get(6),256).storeUint(last,256).storeUint(0xffda0008010200000000,80);
    val e=combine(cb0,cb1);
    val f=combine(cb2,cb3);
    var chroma:array<int> = [];
    repeat(2) {
        left=128-s.loadInt(8);
        chroma.push(coefficients(e,mutate next,true,mutate left));
        chroma.push(coefficients(f,mutate next,true,mutate left));
    }
    third.storeUint(chroma.get(0),256);
    var fourth=beginCell().storeUint(chroma.get(1),256).storeUint(0xffda0008010300000000,80).storeUint(chroma.get(2),256).storeUint(chroma.get(3),256);
    return first.storeRef(second.storeRef(third.storeRef(fourth.storeRef(tail).endCell()).endCell()).endCell()).endCell();
}
