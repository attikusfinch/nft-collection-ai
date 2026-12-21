// Two horizontally adjacent 2x2 neighborhoods share the middle column.
// Weight groups arrive in the order lower-right, lower-left, upper-right, upper-left.
fun pair(p0:cell,p1:cell,p2:cell,p3:cell,p4:cell,p5:cell,weights:cell,mask:int):(cell,cell) {
    var s0=p0.beginParse(); var s1=p1.beginParse(); var s2=p2.beginParse();
    var s3=p3.beginParse(); var s4=p4.beginParse(); var s5=p5.beginParse();
    val mid=s1.loadUint(20)+s4.loadUint(20);
    val lo= -mid-s0.loadUint(20)-s3.loadUint(20);
    val hi= -mid-s2.loadUint(20)-s5.loadUint(20);
    val x0=s0.loadUint(246); val x1=s1.loadUint(246); val x2=s2.loadUint(246);
    val x3=s3.loadUint(246); val x4=s4.loadUint(246); val x5=s5.loadUint(246);
    var cursor=weights.beginParse();
    var left=beginCell();
    var right=beginCell();
    repeat(4) {
        var coeff=cursor;
        var page=cursor.loadRef();
        cursor=cursor.loadRef().beginParse();
        repeat(8) {
            var a=lo; var b=lo; var c=hi; var d=hi;
            var s=page.beginParse();
            // DOTS
            page=s.loadRef();
            val m=coeff.loadUint(20);
            val bias=coeff.loadInt(40);
            val n=coeff.loadUint(20);
            val plus=coeff.loadInt(40);
            left.storeUint(max(0,min(255,(a*m+bias)>>18)),8).storeUint(max(0,min(255,(b*n+plus)>>18)),8);
            right.storeUint(max(0,min(255,(c*m+bias)>>18)),8).storeUint(max(0,min(255,(d*n+plus)>>18)),8);
        }
    }
    return (left.endCell(),right.endCell());
}