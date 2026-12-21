const {emit,dot}=require("./unpack.cjs");
const correction=[
  // x3..x0 neg pixels builder coeff page
  "16 PUSHINT REPEAT:<{",dot(4),
  "s0 s4 XCHG 8 LDU s0 s5 XCHG ADD 128 PUSHINT SUB",
  "0 PUSHINT MAX 255 PUSHINT MIN",
  "s0 s3 XCHG s1 s3 XCHG 8 STU s0 s2 XCHG",
  "}> 2DROP s6 POP s4 POP 3 BLKDROP SWAP"
];
module.exports=emit(5)+`
fun correctChunk(x3:int,x2:int,x1:int,x0:int,neg:int,pixels:slice,out:builder,coeff:slice,page:cell):(slice,builder)
    asm "${correction.join(" ")}"

fun restoreNet(xs:array<int>,neg:int,first:cell,last:cell,pixels:slice):cell {
    var cursor=first.beginParse();
    var sum=0;
    var hidden:array<int> = [];
    repeat(4){
        val coeff=cursor;
        val page=cursor.loadRef();
        cursor=cursor.loadRef().beginParse();
        val (part,word)=chunk5(neg,coeff,page,xs);
        sum+=part;
        hidden.push(word);
    }
    var out=beginCell();
    cursor=last.beginParse();
    repeat(4) {
        val coeff=cursor;
        val page=cursor.loadRef();
        cursor=cursor.loadRef().beginParse();
        (pixels,out)=correctChunk(hidden.get(0),hidden.get(1),hidden.get(2),hidden.get(3),-(sum<<5),pixels,out,coeff,page);
    }
    return out.endCell();
}
`;
