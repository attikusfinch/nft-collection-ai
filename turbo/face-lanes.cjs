// Pack three horizontal groups of six pixels. The source and destination
// of the patch use 16-bit lanes. The two residual layers use 14-bit lanes.
// Each group is split into two triples. A triple at offsets 0,16,32 fits
// in 42 bits, and shifting the second and third bytes gives 0,14,28.
const R=(bits,width,count)=>((1n<<BigInt(bits))-1n)*((1n<<BigInt(width*count))-1n)/((1n<<BigInt(width))-1n);
const masks=[0n,1n,2n].map(i=>R(8,42,6)<<(i*14n));
const split=[0n,1n,2n].map(i=>R(8,42,6)<<(i*16n));
const genM=m=>m.map(a=>a+' PUSHINT').join(' ');
const field=R(6,14,18);
const piece=(idx,extra)=>(idx+extra)+' s() PUSH s'+(4+extra)+' PUSH RSHIFT 88 MODPOW2# 48 RSHIFT#MOD SWAP 42 LSHIFT# OR';
// During the reverse pass consume the last corrected register first.
// Replacing the matching positions in the three input tuples in place
// keeps their relative stack depths constant for all 64 iterations.
const row=(index,tail)=>{
 const n=index+(tail?2:1)+5+63;
 return (tail?'84 RSHIFT#MOD ':'')+'42 RSHIFT#MOD SWAP 48 LSHIFT# OR s'+(tail?6:5)+' PUSH LSHIFT '+
 n+' s() PUSH s'+(tail?6:5)+' PUSH AND OR '+n+' s() POP';
};
const read='108 LDU '.repeat(8)+'DROP';
const src=`
// Two cells of eight 108-bit words. Split each word into six triples,
// then spread 6-bit features in three mask stages.
fun face18(extra:slice,head:slice):array<int> asm
    "${read} 8 ROLL ${read}"
    "${genM([R(18,42,6),R(12,42,6)|(R(6,42,6)<<28n),field])}"
    "16 PUSHINT <{ 18 s() PUSH 36 RSHIFT#MOD SWAP 36 RSHIFT#MOD SWAP 84 LSHIFT# OR 84 LSHIFT# OR"
    "DUP 24 LSHIFT# OR s3 PUSH AND DUP 16 LSHIFT# OR s2 PUSH AND DUP 8 LSHIFT# OR OVER AND 3 ROLLREV }>CONT REPEAT"
    "3 BLKDROP 16 PUSHINT 16 PUSHINT BLKSWX 16 PUSHINT DROPX 16 PUSHINT TUPLEVAR"

fun patch18(codes:array<int>,shift:int,lower:array<int>,middle:array<int>,upper:array<int>):(array<int>,array<int>) asm
    "64 PUSHINT UNTUPLEVAR 64 PUSHINT ROLLX 64 PUSHINT UNTUPLEVAR 128 PUSHINT ROLLX 64 PUSHINT UNTUPLEVAR"
    "192 PUSHINT ROLLX ${genM(masks)}"
    "64 PUSHINT <{ ${piece(195,0)} 84 LSHIFT# ${piece(131,1)} OR 84 LSHIFT# ${piece(67,1)} OR"
    "s0 s3 PUSH2 AND OVER 2 RSHIFT# s4 PUSH AND OR SWAP 4 RSHIFT# s2 PUSH AND OR 4 ROLLREV }>CONT REPEAT"
    "4 BLKDROP 192 PUSHINT 64 PUSHINT BLKSWX 192 PUSHINT DROPX"
    "${field} PUSHINT 64 PUSHINT <{ 64 s() PUSH 2 RSHIFT# OVER AND SWAP }>CONT REPEAT DROP"
    "128 PUSHINT ROLLX 16 PUSHINT UNTUPLEVAR 80 PUSHINT TUPLEVAR"
    "64 PUSHINT ROLLREVX 64 PUSHINT TUPLEVAR"

fun result18(keep:int,shift:int,corrected:array<int>,lower:array<int>,middle:array<int>,upper:array<int>):(array<int>,array<int>,array<int>) asm
    "64 PUSHINT UNTUPLEVAR 64 PUSHINT ROLLX 64 PUSHINT UNTUPLEVAR 128 PUSHINT ROLLX 64 PUSHINT UNTUPLEVAR"
    "192 PUSHINT ROLLX 64 PUSHINT UNTUPLEVAR 256 PUSHINT ROLLX 257 PUSHINT ROLLX ${genM(split)}"
    "64 PUSHINT <{ 5 ROLL s0 s3 PUSH2 AND OVER 2 LSHIFT# s4 PUSH AND OR SWAP 4 LSHIFT# s2 PUSH AND OR"
    "${row(0,true)} ${row(64,true)} ${row(128,false)} }>CONT REPEAT 5 BLKDROP"
    "64 PUSHINT TUPLEVAR 64 PUSHINT ROLLREVX 64 PUSHINT TUPLEVAR 64 PUSHINT 2 PUSHINT BLKSWX 64 PUSHINT TUPLEVAR s0 s2 XCHG"

fun enhance18(upper:array<int>,middle:array<int>,lower:array<int>,col:int,pose:cell,p:int,first:cell,last:cell)
    :(array<int>,array<int>,array<int>) {
    var head=pose.beginParse();
    repeat(2*p) {head=child(head,1).beginParse();}
    var aux=child(head,1).beginParse();
    head.skipBits(27);
    aux.skipBits(27);
    val shift=16*(10-col);
    val (input,orig)=patch18(face18(aux,head),shift,lower,middle,upper);
    val h=runLayer(input,first);
    val d=runLayer(residual(orig,h),last);
    return result18(~(((1<<96)-1)<<shift),shift,d,lower,middle,upper);
}
`;
module.exports=src;
