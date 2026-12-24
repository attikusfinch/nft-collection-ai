// Each combination of the six visible traits is issued at most once.
// 4*12*8*5*8*2 = 30720 = 128 words of 240 bits. A word appears in the
// dictionary with its first order, so an empty edition stores nothing.

const PROBES=24

struct Taken {
    words: map<uint7,uint240>
}

fun slotOf(attrs:int):int {
    val gear=((attrs>>3)&7)|((attrs>>12)&8);
    return ((((((attrs>>6)&3)*12+gear)*8+(attrs&7))*5+((attrs>>8)&7))*8+((attrs>>11)&7))*2+((attrs>>14)&1);
}

fun isTaken(taken:Taken,attrs:int):bool {
    val slot=slotOf(attrs);
    val word=taken.words.get((slot/240) as uint7);
    return word.isFound && ((word.loadValue()>>(slot%240))&1)!=0;
}

// Fill every trait the buyer left open and reserve the result. All open
// traits are drawn together, uniformly over their combinations. A taken one
// moves on by a prime stride. No trait has a factor of 7919, so the probes
// never repeat and a request with up to 24 options is searched completely.
// Returns -1 when nothing free was found. The caller then refunds.
fun claim(mutate taken:Taken,request:int):int {
    val style=(request>>20)&3;
    val neck=(request>>16)&15;
    val view=(request>>12)&15;
    val coat=(request>>8)&15;
    val gear=(request>>4)&15;
    val world=request&15;
    val options=(coat==4?4:1)*(gear==15?12:1)*(world==8?8:1)*(view==5?5:1)*(neck==15?8:1)*(style==3?2:1);
    var at=random.range(options);
    repeat(min(options,PROBES)) {
        var rest=at;
        var c=coat;
        var g=gear;
        var w=world;
        var v=view;
        var n=neck;
        var s=style;
        if(c==4) {c=rest&3;rest=rest>>2;}
        if(w==8) {w=rest&7;rest=rest>>3;}
        if(n==15) {n=rest&7;rest=rest>>3;}
        if(s==3) {s=rest&1;rest=rest>>1;}
        if(v==5) {v=rest%5;rest=rest/5;}
        if(g==15) {g=rest;}
        val attrs=(s<<14)|((g&8)<<12)|(n<<11)|(v<<8)|(c<<6)|((g&7)<<3)|w;
        val slot=slotOf(attrs);
        val key=(slot/240) as uint7;
        val found=taken.words.get(key);
        val word=found.isFound?(found.loadValue() as int):0;
        val bit=1<<(slot%240);
        if((word&bit)==0) {
            taken.words.set(key,(word|bit) as uint240);
            return attrs;
        }
        at=(at+7919)%options;
    }
    return -1;
}
