// Keep only the output band in Job. Codes stay in the read-only model pages.
fun restorePatch(tile: cell, codes: slice, first: cell, last: cell, mask: int): cell {
    var pix=tile.beginParse();
    var tail=beginCell().endCell();
    var sum=0;
    repeat(4) {
        var word=0;
        repeat(16) {
            val v=pix.loadUint(8)>>2;
            word=(word<<16)|v;
            sum+=v;
        }
        tail=beginCell().storeUint(word,246).storeRef(tail).endCell();
    }
    var word=0;
    repeat(16) {
        val v=codes.loadUint(6);
        word=(word<<16)|v;
        sum+=v;
    }
    tail=beginCell().storeUint(word,246).storeRef(tail).endCell();
    val input=beginCell().storeUint(sum<<5,20).storeRef(tail).endCell();
    val hidden=dense5(input,first,4,mask);
    return correct(hidden,last,4,mask,tile.beginParse());
}

fun restoreBand(mutate j: Job, route: cell, first: cell, last: cell, mask: int) {
    val poses=createMapFromLowLevelDict<uint8,cell>(route.beginParse().loadDict());
    val key=2*((j.seed>>16)&3)+(j.seed>>18);
    var codes=poses.mustGet(key).beginParse();
    val origin=codes.loadUint(8);
    val row=(j.row>>3)-(origin>>4);
    if(row<0 || row>=6 || j.site==22) {
        writeBand(mutate j);
        j.nextGrid=[];
        j.site=0;
        return;
    }
    repeat(row) { codes=codes.loadRef().beginParse(); }
    codes.skipBits((j.site-16)*96);
    repeat(2) {
        val col=(origin&15)+j.site-16;
        val tile=j.nextGrid.mustGet(col);
        j.nextGrid.set(col,restorePatch(tile,codes,first,last,mask));
        codes.skipBits(96);
        j.site+=1;
    }
}