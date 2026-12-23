import "kernel"

// Signed projection on 16 sites in parallel. The first six weights take
// eight bits, the seventh takes six. Keep the differential DC intercepts
// in the low bytes of the last plane. Each cell occupies 1,022 bits.
@inline
fun projectDC(z:Latent,mutate n:cell):(int,int) {
    var r=n.beginParse();
    val x=r.loadUint(256);
    val y=r.loadUint(256);
    val u=r.loadUint(256);
    val v=r.loadUint(254);
    n=r.loadRef();
    val m=255*REP;
    val dot=z.base+(x&m)*z.a+((x>>8)&m)*z.b+(y&m)*z.c+((y>>8)&m)*z.d
        +(u&m)*z.e+((u>>8)&m)*z.f+((v>>8)&m)*z.g;
    return ((dot>>7)&(511*REP),v&m);
}

// For a signed difference v of category k, the prefix is 7-k ones and a
// zero. The k magnitude bits finish a byte. Abs(v) is at most 127. Expand
// the highest 1 into a run mask, then apply the signed amplitude rule to
// all 32 values at once. No byte can be the JPEG marker escape 0xff.
@inline
fun encodeDC(u:int):int {
    val flag=u&(128*ONES);
    val positive=mulDivFloor(flag,255,128);
    val m=(u^positive^(127*ONES))+ONES-(flag>>7);
    var k=m|((m>>1)&(63*ONES));
    k|=(k>>2)&(63*ONES);
    k|=(k>>4)&(15*ONES);
    return ((255*ONES)^m^(k&positive))-k-ONES;
}

fun writeRows(z:Latent,mutate n:cell,mutate left:int,count:int):builder {
    var b=beginCell();
    repeat(count) {
        val (a,even)=projectDC(z,mutate n);
        val (c,odd)=projectDC(z,mutate n);
        val x=even+a-(c>>16)-(left<<240);
        val y=odd+c-a;
        left=c&511;
        b.storeUint(encodeDC((x<<8)|y),256);
    }
    return b;
}

// latent() uses the zero point 18,440 and seven eight-bit planes. Here
// the zero point is 32,832 and the seventh plane has a bias of 32.
fun readjust(z:Latent):Latent {
    return {base:z.base+REP*(14392+96*z.g),a:z.a,b:z.b,c:z.c,d:z.d,e:z.e,f:z.f,g:z.g};
}

fun jpegScans(initial:Latent,features:cell,light:int):cell {
    val z=readjust(initial);
    var s=features.beginParse();
    var n=s.loadRef();
    val tail=s.loadRef();
    s.skipBits(24*light);
    var left=256-s.loadInt(8);
    var first=writeRows(z,mutate n,mutate left,3);
    var second=writeRows(z,mutate n,mutate left,3);
    var third=writeRows(z,mutate n,mutate left,2);
    left=256-s.loadInt(8);
    third.storeUint(0xffda0008010200000000,80).storeBuilder(writeRows(z,mutate n,mutate left,1));
    var fourth=writeRows(z,mutate n,mutate left,1);
    left=256-s.loadInt(8);
    fourth.storeUint(0xffda0008010300000000,80).storeBuilder(writeRows(z,mutate n,mutate left,2));
    return first.storeRef(second.storeRef(third.storeRef(fourth.storeRef(tail).endCell()).endCell()).endCell()).endCell();
}
