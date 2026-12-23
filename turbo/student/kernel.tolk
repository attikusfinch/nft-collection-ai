import "gif"

// Seven learned spatial projections in parallel at sixteen 4x4 sites.
const REP = 0x0001000100010001000100010001000100010001000100010001000100010001
const ALT = 0x0000ffff0000ffff0000ffff0000ffff0000ffff0000ffff0000ffff0000ffff

struct Latent {
    base: int
    a: int
    b: int
    c: int
    d: int
    e: int
    f: int
    g: int
}

fun latent(seed:int,table:cell):Latent {
    var m=table.beginParse();
    val lo=m.loadRef().beginParse();
    val hi=m.loadRef().beginParse();
    var rng=seed&65535;
    repeat(2) {rng=(1664525*rng+1013904223)&0xffffffff;}
    var xs:array<int> = [];
    var total=0;
    repeat(7) {
        rng=(1664525*rng+1013904223)&0xffffffff;
        var s=rng>>31==0 ? lo : hi;
        s.skipBits(6*((rng>>24)&127));
        val value=s.preloadUint(6)-32;
        xs.push(value);
        total+=value;
    }
    val offset=PACKED ? 64*total-56*xs.get(6) : 128*total;
    return {base:REP*(18440-offset),a:xs.get(0),b:xs.get(1),c:xs.get(2),
        d:xs.get(3),e:xs.get(4),f:xs.get(5),g:xs.get(6)};
}

@inline
fun spatial(z:Latent,mutate s:slice,last:int,odd:bool):int {
    var out=z.base+last*z.g+s.loadUint(248)*z.a+s.loadUint(248)*z.b;
    if(odd) {s=s.loadRef().beginParse();}
    out+=s.loadUint(248)*z.c+s.loadUint(248)*z.d;
    if(!odd) {s=s.loadRef().beginParse();}
    out+=s.loadUint(248)*z.e+s.loadUint(248)*z.f;
    if(odd) {s=s.loadRef().beginParse();}
    return saturate(out);
}

@inline
fun saturate(out:int):int {
    // Limit the hidden activation once per tile. The final display range is
    // enforced by the PNG palette, including headroom at black and white.
    val ok=mulDivFloor(out&(16384*REP),255,16384);
    val sat=mulDivFloor((out+12288*REP)&(32768*REP),255,32768);
    return ((out>>4)&ok)|sat;
}

@inline
fun packedField(z:Latent,mutate s:slice):int {
    if(s.remainingBitsCount()==0){s=s.loadRef().beginParse();}
    val x=s.loadUint(256);
    if(s.remainingBitsCount()==0){s=s.loadRef().beginParse();}
    val y=s.loadUint(256);
    if(s.remainingBitsCount()==0){s=s.loadRef().beginParse();}
    val w=s.loadUint(254);
    val mask=127*REP;
    val seventh=((x>>14)&(3*REP))|((y>>12)&(12*REP));
    val out=z.base+(x&mask)*z.a+((x>>7)&mask)*z.b
        +(y&mask)*z.c+((y>>7)&mask)*z.d+(w&mask)*z.e+((w>>7)&mask)*z.f+seventh*z.g;
    return saturate(out);
}

const ONES = 0x0101010101010101010101010101010101010101010101010101010101010101

// DC prepared as (129 + intercept - 8*gain)<<4. Lower and upper endpoints
// of a calibrated latent always give a valid unsigned 8-bit palette index.
@inline
fun shade(v:int,field:int):int {
    var shade=field&(((v>>12)&REP)*255);
    shade=(shade<<1)+(field&(((v>>11)&REP)*255));
    shade=(shade<<1)+(field&(((v>>10)&REP)*255));
    shade=(shade<<1)+(field&(((v>>9)&REP)*255));
    return ((v&(511*REP))<<4)+shade;
}

@inline
fun line(p:int,q:int,r:int,s:int):(int,int,int,int) {
    val u=(p^(q>>8))&(255*REP);
    val v=(r^(s>>8))&(255*REP);
    val a=p^u;
    val b=q^(u<<8);
    val c=r^v;
    val d=s^(v<<8);
    val g=(a^(c>>16))&ALT;
    val h=(b^(d>>16))&ALT;
    return (a^g,b^h,c^(g<<16),d^(h<<16));
}

@inline
fun slopes(v:int):(int,int) {
    val low=v&(31*ONES);
    val inner=low-16*ONES;
    // Fractional predictor for the outer slope and a signed 3-bit residual.
    val outer=(inner<<1)+((v>>1)&(15*ONES))+((v>>5)&(7*ONES))-12*ONES;
    return (outer,inner);
}

@inline
fun express(a:int,b:int,x:int,y:int):(int,int,int,int){
    if(GIF){return line(clamp7(a+x),clamp7(b+y),clamp7(b-y),clamp7(a-x));}
    return line(a+x,b+y,b-y,a-x);
}

// One octet per tile. The arithmetic is linear in the packed integers.
// Intermediate negative lanes may borrow. Every final lane lies in [0,255],
// so all borrows cancel before the first permutation.
fun draw32(dc:int,x:int,y:int,xx:int,xy:int,xyy:int,tail:cell,compact:bool):cell {
    val (a,b)=slopes(x);
    val (c,d)=slopes(y);
    val h=(xx&(15*ONES))-8*ONES;
    val v=((xx>>4)&(15*ONES))-8*ONES;
    val e=(xy&(31*ONES))-16*ONES;
    val f=((xy>>1)&(15*ONES))-8*ONES;
    val u=((xy>>5)&(7*ONES))-4*ONES;
    val j=xyy-2*ONES;
    val x0=a+(j<<1);
    val x1=a-(j<<1);
    val x2=b+j;
    val x3=b-j;
    val y0=c+(u<<1);
    val y1=c-(u<<1);
    val y2=d+u;
    val y3=d-u;
    val r=dc+v;
    val s=dc-v;
    val pp=r+h;
    val pq=r-h;
    val qp=s+h;
    val qq=s-h;
    val (m,n,o,p)=express(pp-y0,pq-y1,x0-(e<<1),x2-e);
    val (k,l,t,w)=express(qp-y2,qq-y3,x1-e,x3-f);
    val (i,j1,g,h1)=express(qp+y2,qq+y3,x1+e,x3+f);
    val (a0,b0,c0,d0)=express(pp+y0,pq+y1,x0+(e<<1),x2+e);
    if(GIF){
        val (hi,rest)=gifTail(m,n,o,p,tail);
        return gifRows(a0,b0,c0,d0,i,j1,g,h1,k,l,t,w,hi,rest);
    }
    if(compact){
        val (hi,rest)=rowTail(m,n,o,p,tail);
        return rows4(a0,b0,c0,d0,i,j1,g,h1,k,l,t,w,hi,rest);
    }
    return addRow(a0,b0,c0,d0,addRow(i,j1,g,h1,addRow(k,l,t,w,addRow(m,n,o,p,tail))));
}

fun stripe(z:Latent,features:cell,net:cell,tail:cell,compact:bool):(cell,cell) {
    var a=features.beginParse();
    var b=a.loadRef().beginParse();
    var c=a.loadRef().beginParse();
    val next=a.loadRef();
    var s=net.beginParse();
    var last=PACKED ? s : s.loadRef().beginParse();
    var result=tail;
    repeat(2) {
        val left=a.loadUint(255);
        val right=c.loadUint(255);
        val w0=shade(left,PACKED ? packedField(z,mutate s) : spatial(z,mutate s,last.loadUint(248),false));
        val w1=shade(right,PACKED ? packedField(z,mutate s) : spatial(z,mutate s,last.loadUint(248),true));
        val dc=((w0<<3)&(65280*REP))|((w1>>5)&(255*REP));
        val xyy=((left>>5)&(768*REP))|((right>>13)&(3*REP));
        val x=a.loadUint(256);
        val y=a.loadUint(256);
        val xx=a.loadUint(256);
        val xy=c.loadUint(256);
        a=b;
        result=draw32(dc,x,y,xx,xy,xyy,result,compact);
    }
    return (result,next);
}

fun addRow(a:int,b:int,c:int,d:int,tail:cell):cell asm (b a d c tail)
    "NEWC STREF 256 STU 256 STU ENDC NEWC STREF x{00} STSLICECONST 256 STU 256 STU ENDC"

// Four PNG scanlines in five cells instead of eight. Protect the filter
// bytes. Only one 32-byte word needs to be split across a cell boundary.
fun rowTail(m:int,n:int,o:int,p:int,tail:cell):(int,cell) asm (p o n tail m)
    "128 RSHIFT#MOD SWAP 5 ROLLREV SWAP NEWC STREF 128 STU 256 STU 256 STU 256 STU ENDC"

fun rows4(a:int,b:int,c:int,d:int,e:int,f:int,g:int,h:int,
    i:int,j:int,k:int,l:int,m:int,tail:cell):cell
    asm (c b a f e d i h g m l k j tail)
    "NEWC STREF 256 STU 256 STU 256 STU x{00} STSLICECONST 128 STU ENDC"
    "NEWC STREF 256 STU 256 STU x{00} STSLICECONST 256 STU ENDC"
    "NEWC STREF 256 STU x{00} STSLICECONST 256 STU 256 STU ENDC"
    "NEWC STREF x{00} STSLICECONST 256 STU 256 STU 256 STU ENDC"
