// The input words are reversed relative to the original matrix. A word
// carries 16 six-bit values with 10 vacant bits between them.
const range = n => Array.from({length:n}, (_,i)=>i);
const reg = i => i>15 ? i+" s()" : "s"+i;
function dot(k) {
  // ... x0 neg sum packed coeff page. Copy the offset once per output.
  const code=["s4 PUSH SWAP"];
  for(let j=0; j<k; j+=4) {
    const len=Math.min(k-j,4);
    // acc page -> nextPage acc w0 ... w3
    code.push("CTOS LDREF s1 s2 XCHG", "246 LDU ".repeat(len-1)+"246 PLDU");
    for(let i=len-1;i>=0;i--){
      if(i<len-1) code.push("SWAP");
      const depth=6+i+1+(i<len-1?1:0)+j+i;
      code.push(reg(depth)+" PUSH 240 MULRSHIFT# 16 MODPOW2#");
      if(i<len-1)code.push("ADD");
    }
    code.push("ADD");
    if(j+4<k)code.push("SWAP");
  }
  // ... coeff page acc -> coeff page ((acc * scale + bias) >> 18)
  code.push("s0 s2 XCHG 20 LDU s0 s3 XCHG MUL s0 s2 XCHG 40 LDI s0 s3 XCHG ADD 18 RSHIFT#");
  return code.join(" ");
}

function emit(k) {
  const params="xs:array<int>";
  const pop=reg(k+2)+" POP "+reg(k)+" POP "+(k-1)+" BLKDROP SWAP";
  const code=[
    // x... neg coeff page -> x... neg sum packed coeff page
    k+" PUSHINT UNTUPLEVAR 3 "+k+" BLKSWAP 0 PUSHINT 0 PUSHINT 2SWAP 16 PUSHINT REPEAT:<{",dot(k),
    "0 PUSHINT MAX 63 PUSHINT MIN",
    "s0 s3 XCHG 16 LSHIFT# s3 PUSH OR s0 s3 XCHG",
    "s1 s4 XCHG ADD s0 s3 XCHG",
    "}> 2DROP",pop
  ];
  return `fun chunk${k}(neg:int,coeff:slice,page:cell,${params}):(int,int) asm "${code.join(" ")}"\n`;
}
function call(k) {
  return "chunk"+k+"(-offset,coeff,page,xs)";
}
function conv(k) {
  const inputs=[];
  for(let j=0;j<k;j++){
    const p=Math.floor(j/(k/4));
    if(j%(k/4)===0)inputs.push(`var v${p}=p${p}.beginParse(); offset+=v${p}.loadUint(20);`);
    inputs.push(`val x${k-1-j}=v${p}.loadUint(246);`);
  }
  return `
fun conv${k}(p0:cell,p1:cell,p2:cell,p3:cell,weights:cell,mask:int):array<cell> {
    var offset=0;
    ${inputs.join("\n")}
    val xs=array<int> [${range(k).reverse().map(i=>"x"+i).join(",")}];
    var cursor=weights.beginParse();
    var result:array<cell> = [];
    repeat(4){
        var block=beginCell();
        var sum=0;
        repeat(${k/8}){
            val coeff=cursor;
            val page=cursor.loadRef();
            cursor=cursor.loadRef().beginParse();
            val (part,packed)=${call(k)};
            block.storeUint(packed,246);
            sum+=part;
        }
        result.push(beginCell().storeUint(sum<<5,20).storeSlice(block.endCell().beginParse()).endCell());
    }
    return result;
}`;
}
module.exports={emit,call,conv,dot,reg};