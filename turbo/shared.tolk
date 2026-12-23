import "lanes"
import "deltaHeader"

type Model = map<uint10, cell>
const FIRST_SLOT = 1020
const STORAGE_RESERVE = 1000000000

struct Store {
    count: uint16
    expected: uint256
    admin: address
    pages: Model
}

struct Job {
    buyer: address
    theme: uint8
    seed: uint19
    query: uint64
    step: uint8
    remaining: uint8
    origin: uint8
    image: cell
    grid: Rows
    pair: cell?
    aux: cell?
    dynamic: bool
}

fun ordinal(theme:int):int {
    return theme>=18 ? theme-3 : theme;
}

fun header(headers:cell,o:int):cell {
    val group=child(headers.beginParse(),o>>4);
    val sub=child(group.beginParse(),(o>>2)&3);
    return child(sub.beginParse(),o&3);
}

fun prefix(tail:cell,headers:cell,o:int):cell {
    return withHeader(tail,header(headers,o));
}

fun withHeader(tail:cell,h:cell):cell {
    if(DELTA_HEADER){return deltaHeader(tail,h);}
    var head=h.beginParse();
    var next=tail;
    repeat(HEADER_CELLS) {
        val bytes=head.loadBits(head.remainingBitsCount());
        next=beginCell().storeSlice(bytes).storeRef(next).endCell();
        head=head.loadRef().beginParse();
    }
    return next;
}

fun sendTo(dest:address,body:cell) {
    createMessage({bounce:BounceMode.NoBounce,value:0,dest,body})
        .send(SEND_MODE_CARRY_ALL_REMAINING_MESSAGE_VALUE);
}

fun emitBand(xs:array<int>,tail:cell):cell {
    if(PACK_ROWS){return compactBand(xs,tail);}
    return prepend(xs,tail);
}

// The first four projection steps produce 1 + 2 + 2 + 2 bands. One
// correction step draws one more. Two ordinary steps add four each.
// The two 3x6 corrections together cover the 6x6 face window.
// Buffer at most six bands. A first group of three leaves room for a
// second group of three in one further cell, without a linked list.
fun storeQueue(x:array<cell>,skip:int):cell? {
    val count=x.size()-skip;
    if(count==0){return null;}
    assert(count<=6) throw 410;
    var i=skip;
    var a=beginCell().storeUint(count,3);
    repeat(min(count,3)){a.storeRef(x.get(i));i+=1;}
    if(count>3) {
        var b=beginCell();
        repeat(count-3){b.storeRef(x.get(i));i+=1;}
        a.storeRef(b.endCell());
    }
    return a.endCell();
}

fun readQueue(q:cell?):array<cell> {
    var x:array<cell> = [];
    if(q!=null) {
        var a=q!.beginParse();
        val count=a.loadUint(3);
        repeat(min(count,3)){x.push(a.loadRef());}
        if(count>3) {
            a=a.loadRef().beginParse();
            repeat(count-3){x.push(a.loadRef());}
        }
    }
    return x;
}

fun renderBands(mutate j:Job,program:cell,limit:int) {
    val bottom=(j.origin>>4)+6;
    var q=readQueue(j.pair);
    repeat(limit) {
        val buffered=q.size()!=0 || (j.remaining>(j.origin>>4) && j.remaining<=bottom);
        j.remaining-=1;
        val row=draw(j.grid,j.remaining,program);
        if(buffered) {q.push(saveBand(row));}
        else {j.image=emitBand(row,j.image);}
    }
    j.pair=storeQueue(q,0);
}

fun canEnhance(j:Job):bool {
    if(j.pair==null){return false;}
    val n=j.pair!.beginParse().preloadUint(3);
    return n>=3 || (n==2 && j.remaining+n==(j.origin>>4)+6);
}

fun flushBand(mutate j:Job) {
    if(j.aux!=null) {
        j.image=emitBand(loadBand(j.aux!),j.image);
        j.aux=null;
    }
}

// The first correction consumes three buffered bands, or draws the
// missing third one. It always draws exactly one new band in this step.
// Deferring one emission to the next step keeps the peak below 1M gas.
fun finishTriplet(mutate j:Job,pose:cell,first:cell,second:cell,program:cell) {
    var q=readQueue(j.pair);
    val n=q.size();
    val p=(j.remaining+n-(j.origin>>4)-3)/3;
    val lower=loadBand(q.get(0));
    val middle=loadBand(q.get(1));
    var upper:array<int>;
    if(n==2) {
        j.remaining-=1;
        upper=draw(j.grid,j.remaining,program);
    } else {
        upper=loadBand(q.get(2));
    }
    val (a,b,c)=enhance18(upper,middle,lower,j.origin&15,pose,p,first,second);
    j.image=emitBand(b,emitBand(c,j.image));
    if(p==1){j.aux=saveBand(a);}
    else{j.image=emitBand(a,j.image);}
    if(p==0){
        var i=3;
        repeat(n-3){j.image=emitBand(loadBand(q.get(i)),j.image);i+=1;}
        j.pair=null;
    } else if(n==2) {j.pair=null;}
    else {
        j.remaining-=1;
        q.push(saveBand(draw(j.grid,j.remaining,program)));
        j.pair=storeQueue(q,3);
    }
}
