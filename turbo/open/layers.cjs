// Two six-bit weights in each 16-bit lane. Accumulate all high products
// before taking the low 16 bits once. Fewer than 16 products of width 246
// are summed, so the high parts cannot overflow the TVM integer.
function matrix(n) {
  // Keep the ten input words within reach of PUSH3. The two masks and
  // two accumulators occupy four more registers adjacent to the slice.
  const ops=[];
  const reg=i=>i<16?'s'+i:i+' s()';
  const affine=i=>'10 LDI s0 s'+i+' XCHG SWAP 63 MULCONST ADD 16 MODPOW2# '+
    'SWAP 12 LDU 28 LDI 3 ROLLREV 18 MULADDRSHIFT#MOD DROP 0 PUSHINT MAX 63 PUSHINT MIN '+
    's0 s2 XCHG 16 LSHIFT# s1 s2 XCHG OR';
  for(let p=0;p<2;p++){
    ops.push((n+2)+' 4 BLKSWAP '+(n+2)+' ROLL '+reg(n+6)+' PUSH '+reg(n+7)+' PUSH ROT');
    for(let k=0;k<n;k++){
      const x=reg(5+n-k);
      // A B slice -> A slice word B -> B' slice A word hi -> B' A' slice.
      // Swap accumulators instead of routing each product back to its slot.
      const first=k%2===1;
      ops.push('252 LDU s0 s2 XCHG '+x+' s1 s'+(first?5:4)+' PUSH3 AND '+
        (first?240:246)+' MULRSHIFT# ADD s3 s3 s'+(first?4:5)+' XC2PU AND '+
        x+' PUSH '+(first?246:240)+' MULRSHIFT# ADD SWAP');
      if((n*p+k)%4===3)ops.push('PLDREF CTOS');
    }
    // Accumulators a,b and the next weight cursor precede word, coeff, cls.
    ops.push('3 '+(n+5)+' BLKSWAP',affine(6),'SWAP 4 ROLL',affine(5),'4 0 REVERSE SWAP');
  }
  return `
fun dots${n}(offset:int,xs:array<int>,lo:int,hi:int,coeff:slice,mutate cls:slice,s:slice):int asm
    "5 ROLL ${n} PUSHINT UNTUPLEVAR 5 ${n} BLKSWAP 0 PUSHINT 3 ROLLREV"
    "4 PUSHINT <{"
    "${ops.join('"\n    "')}"
    "}>CONT REPEAT DROP NIP SWAP ${n+3} 2 BLKDROP2"
fun mat${n}(xs:array<int>,page:cell,blocks:int,mutate cls:slice):array<int> {
    val lo=${'0x'+'003f'.repeat(16)};
    val hi=lo<<6;
    val offset=32768-(sum16(${Array.from({length:n},(_,i)=>'xs.get('+i+')').join('+')})<<5);
    var out:array<int> = [];
    var step=page;
    repeat(blocks) {
        if(cls.remainingBitsCount()==0){ cls=cls.loadRef().beginParse(); }
        var coeff=step.beginParse();
        var s=coeff.loadRef().beginParse();
        step=coeff.loadRef();
        val packed=dots${n}(offset,xs,lo,hi,coeff,mutate cls,s);
        out.push(packed);
    }
    return out;
}
`;
}
const {vectors}=require('../vectors.cjs');
module.exports=`
import "lanes"
fun low16(x:int):int asm "16 MODPOW2#"
fun cut10(xs:array<int>):array<int> asm "12 PUSHINT UNTUPLEVAR 2DROP 10 PUSHINT TUPLEVAR"
fun sum16(x:int):int {
    return low16(mulDivFloor(x,${'0x'+'0001'.repeat(16)},1<<240));
}
fun inputs(normal:cell,seed:int):array<int> {
    var xs:array<int> = [];
    var table=normal.beginParse();
    val a=table.loadRef().beginParse();
    val b=table.loadRef().beginParse();
    var z=seed&65535;
    repeat(2){z=(1664525*z+1013904223)&0xffffffff;}
    repeat(2){
        var word=0;
        repeat(xs.size()==0 ? 16 : 14) {
            z=(1664525*z+1013904223)&0xffffffff;
            var s=z>>31==0?a:b;
            s.skipBits(((z>>24)&127)*6);
            word=(word<<16)|s.preloadUint(6);
        }
        if(xs.size()==1){ word=(word<<32)|(32<<16)|32; }
        xs.push(word);
    }
    return xs;
}
${matrix(2)}
${matrix(10)}
fun context(mutate cls:slice,normal:cell,seed:int,pose:cell):array<int> {
    var xs=inputs(normal,seed);
    val v=mat2(xs,pose,8,mutate cls);
    var i=0;
    repeat(8){xs.push(v.get(i));i+=1;}
    return xs;
}
${[8,12,16,64,128].map(vectors).join('')}
// Build both 128-column halves on the stack. Replicate the last row
// in each column, then replicate the last column at the right edge.
fun wide(x:array<int>,program:cell):array<int> asm(program x)
    "64 PUSHINT UNTUPLEVAR"
    "64 PUSHINT <{ 63 s() PUSH DUP 64 MODPOW2# SWAP 192 MODPOW2# 64 LSHIFT# OR }>CONT REPEAT"
    "0x000000000000ffff000000000000ffff000000000000ffff000000000000ffff PUSHINT"
    "0x0000ffffffffffff0000ffffffffffff0000ffffffffffff0000ffffffffffff PUSHINT"
    "128 PUSHINT <{ 129 s() PUSH OVER AND 16 LSHIFT# 130 s() PUSH s3 PUSH AND OR 2 ROLLREV }>CONT REPEAT"
    "2DROP 128 PUSHINT TUPLEVAR 128 PUSHINT ROLLREVX 128 PUSHINT TUPLEVAR SWAP"
    "ROT CTOS BLESS EXECUTE"
`;
