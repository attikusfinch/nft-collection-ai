// Constants are computed here to document the lane widths. All math in
// the emitted Tolk runs on TVM's signed 257-bit stack integers.
const pattern=(width,ones)=>'0x'+(((1n<<BigInt(ones))-1n)*((1n<<256n)-1n)/((1n<<BigInt(width))-1n)).toString(16);
const rowInput=`
    CTOS 4 PUSHINT <{ 246 LDU 246 LDU 246 LDU 246 LDU PLDREF CTOS }>CONT REPEAT DROP
    16 PUSHINT <{ s15 s15 PUSH2 16 MODPOW2# SWAP 240 MODPOW2# 16 LSHIFT# OR }>CONT REPEAT
`.trim().split('\n').map(s=>'"'+s.trim()+'"').join('\n    ');
const strides=[16,32,64,128];
const transposeMasks=strides.map(n=>pattern(n*2,n)+' PUSHINT').join(' ');
// Exchange alternating blocks of n bits. t=(x^(y>>n))&mask,
// x'=x^t, y'=y^(t<<n). Four stages transpose the two-byte channels
// directly into four full-width row words in PNG order.
const transpose=(extra=0)=>strides.map((n,i)=>{
  const pair='DUP '+n+' RSHIFT# s2 PUSH XOR s'+(9-i+extra)+' PUSH AND s2 s2 XCPU XOR s0 s2 XCHG '+n+' LSHIFT# XOR';
  return '"'+pair+' 2SWAP '+pair+(i%2?' s1 s2 XCHG':' s0 s3 XCHG')+'"';
}).join('\n    ');
function spread(count) {
  const groups=[[128,48,80],[64,24,40],[32,12,20],[16,6,10]];
  // Copies overlap in discarded positions. OR keeps those bits from
  // carrying into a neighboring lane. Hoist all four masks out of the loop.
  const masks=groups.map(([width,bits])=>pattern(width,bits)+' PUSHINT');
  const ops=groups.map(([,,step],i)=>'DUP '+step+' LSHIFT# OR s'+(4-i)+' PUSH AND');
  return `"${masks.join(' ')}"
    "${count} PUSHINT <{ ${count+3} s() PUSH ${ops.join(' ')} 4 ROLLREV }>CONT REPEAT"
    "4 BLKDROP ${count} PUSHINT ${count} PUSHINT BLKSWX ${count} PUSHINT DROPX ${count} PUSHINT TUPLEVAR"`;
}
const left32='"0xffffffff PUSHINT 224 LSHIFT# 32 PUSHINT <{ 32 s() PUSH 32 RSHIFT# 33 s() PUSH s2 PUSH AND OR SWAP }>CONT REPEAT DROP"';
const loadWords=(n,b)=>Array(n).fill(b+' LDU').join(' ');
// Consume four groups of 16 channels once. Keep the registers in place
// while writing the rows, avoiding tuple indexing and per-pixel loop state.
function shuffle() {
  const lines=['64 PUSHINT UNTUPLEVAR '+pattern(32,16)+' PUSHINT DUP 16 LSHIFT#'];
  for(let row=0;row<4;row++){
    lines.push('NEWC ENDC');
    for(let block=3;block>=0;block--){
      for(let j=3;j>=0;j--){
        const offset=3+row+3-j;
        const left=63-(16*(3-(row&1)*2)+block*4+j)+offset;
        const right=left+16;
        // stack: ..., lo, hi, earlier rows, tail, partially written channels
        const pick=i=>i<16?'s'+i+' PUSH':i+' s() PUSH';
        const ops=row<2?
          [pick(left),pick(offset-1),'AND',pick(right+1),'16 RSHIFT#',pick(offset+1),'AND OR']:
          [pick(left),pick(offset),'AND 16 LSHIFT#',pick(right+1),pick(offset+1),'AND OR'];
        lines.push(ops.join(' '));
      }
      lines.push('NEWC 246 STU 246 STU 246 STU 246 STU STREF ENDC');
    }
  }
  lines.push('66 PUSHINT 4 PUSHINT BLKSWX 66 PUSHINT DROPX');
  return lines.map(line=>'"'+line+'"').join('\n    ');
}
// Four scanlines in five byte-aligned cells. The first pass leaves half
// a word on the stack, the next two passes leave one and two whole words.
// This saves six cells per eight rows without changing any image bytes.
const finishRow=[
  '4 0 REVERSE 128 RSHIFT#MOD SWAP 5 ROLLREV NEWC 128 STU 256 STU 256 STU 256 STU STREF ENDC',
  's3 s5 XCHG 3 0 REVERSE NEWC 256 STU 256 STU 256 STU x{00} STSLICECONST 128 STU STREF ENDC',
  '4 2 REVERSE SWAP NEWC 256 STU 256 STU x{00} STSLICECONST 256 STU STREF ENDC',
  '6 1 REVERSE s1 s2 XCHG NEWC 256 STU x{00} STSLICECONST 256 STU 256 STU STREF ENDC NEWC STREF x{00} STSLICECONST 256 STU 256 STU 256 STU ENDC'
];
const packPairs='"s6 s7 XCHG2 8 LSHIFT# OR s3 s4 XCHG2 8 LSHIFT# OR"\n    "-ROT 8 LSHIFT# OR 2 3 BLKSWAP 8 LSHIFT# OR"';
function tightScanlines(){
  return [0,1,1,2].map((n,i)=>['"8 '+(5+n)+' BLKSWAP"',packPairs,transpose(n),'"'+finishRow[i]+'"'].join('\n    ')).join('\n    ');
}
module.exports=`
type Rows=map<uint4,cell>
${require('./vectors.cjs').vectors(32)}

// Only wave programs committed by the upload chain are passed to runLayer.
// The external request contains no program or cell reference.
fun runLayer(xs:array<int>,code:cell):array<int> asm "CTOS" "BLESS" "EXECUTE"
fun child(s:slice,i:int):cell asm "PLDREFVAR"

fun gridChannels(group:cell,head:slice):array<int> asm
    "96 LDU 96 LDU DROP ROT CTOS"
    "2 PUSHINT <{ ${loadWords(10,96)} PLDREF CTOS }>CONT REPEAT"
    "${loadWords(10,96)} DROP"
    ${spread(32)}

fun activations(emb:cell,p:int):array<int> {
    var head=emb.beginParse();
    var group=child(head,p);
    head.skipBits(64+192*p);
    return gridChannels(group,head);
}
const LOW = ${pattern(32,16)}

fun upInput(emb:cell,p:int):array<int> {
    var x=activations(emb,p);
    var previous=p==0 ? x : activations(emb,p-1);
    return neighborInput(x,previous,p);
}
// Keep the 32-channel planes on the stack throughout the stencil.
// The first row replicates the upper site of each interleaved pair.
fun neighborInput(values:array<int>,previous:array<int>,p:int):array<int> asm(p values previous)
    "32 PUSHINT UNTUPLEVAR 32 PUSHINT ROLLX 32 PUSHINT UNTUPLEVAR"
    ${left32}
    "${pattern(32,16)} PUSHINT 97 PUSHINT ROLLX"
    "<{ 32 PUSHINT <{ 64 s() PUSH 16 RSHIFT# OVER AND 97 s() PUSH s2 PUSH AND 16 LSHIFT# OR SWAP }>CONT REPEAT }>CONT"
    "<{ 32 PUSHINT <{ 64 s() PUSH 16 RSHIFT# OVER AND 65537 PUSHINT MUL SWAP }>CONT REPEAT }>CONT IFELSE DROP"
    ${left32}
    "32 PUSHINT 128 PUSHINT BLKSWX 32 PUSHINT DROPX 128 PUSHINT TUPLEVAR"
// Pixel shuffle with neighboring rows interleaved in alternating lanes.
fun shuffle(xs:array<int>):(cell,cell,cell,cell) asm
    ${shuffle()}
fun project(mutate grid:Rows,emb:cell,p:int,program:cell) {
    val out=runLayer(upInput(emb,p),program);
    storeRows(mutate grid,p,out);
}
fun storeRows(mutate grid:Rows,p:int,out:array<int>) {
    val (a,c,b,d)=shuffle(out);
    grid.set(4*p,a);
    grid.set(4*p+1,c);
    grid.set(4*p+2,b);
    grid.set(4*p+3,d);
}

// One decode per source row. After loading sixteen channels, s15 always
// selects the next input as we push the sixteen right-neighbor channels.
fun neighborhood(below:cell,row:cell):array<int> asm
    ${rowInput}
    "32 PUSHINT ROLLX"
    ${rowInput}
    "64 PUSHINT TUPLEVAR"
fun draw(grid:Rows,y:int,program:cell):array<int> {
    val xs=neighborhood(grid.mustGet(min(15,y+1)),grid.mustGet(y));
    return runLayer(xs,program);
}
fun saveBand(xs:array<int>):cell asm
    "64 PUSHINT UNTUPLEVAR NEWC ENDC"
    "16 PUSHINT <{ 4 1 REVERSE NEWC STREF 248 STU 248 STU 248 STU 248 STU ENDC }>CONT REPEAT"
fun loadBand(b:cell):array<int> asm
    "CTOS 16 PUSHINT <{ 248 LDU 248 LDU 248 LDU 248 LDU PLDREF CTOS }>CONT REPEAT DROP"
    "64 PUSHINT TUPLEVAR"
fun residual(original:array<int>,features:array<int>):array<int> asm
    "64 PUSHINT UNTUPLEVAR 64 PUSHINT ROLLX 64 PUSHINT UNTUPLEVAR 128 PUSHINT TUPLEVAR"
${require('./face-lanes.cjs')}
// Transpose 4 channels of 16-bit words by swapping submatrices of order
// 1 and 2. The four resulting registers have columns 0/4/8/12, 1/5/9/13, ...
@inline
fun mix16(a:int,b:int):(int,int) {
    val t=(a^(b>>16))&LOW;
    return (a^t,b^(t<<16));
}
@inline
fun mix32(a:int,b:int):(int,int) {
    val t=(a^(b>>32))&${pattern(64,32)};
    return (a^t,b^(t<<32));
}
// A scanline comprises a zero filter byte plus four 256-bit words.
// Carry the four masks and the head through each iteration.
fun prepend(xs:array<int>,tail:cell):cell asm(tail xs)
    "64 PUSHINT UNTUPLEVAR ${transposeMasks} 68 PUSHINT ROLLX"
    "8 PUSHINT <{ 8 5 BLKSWAP"
    ${packPairs}
    ${transpose()}
    "SWAP NEWC 256 STU 256 STU s1 s3 XCHG STREF ENDC"
    "NEWC STREF x{00} STSLICECONST 256 STU 256 STU ENDC }>CONT REPEAT 4 1 BLKDROP2"
fun compactBand(xs:array<int>,tail:cell):cell asm(tail xs)
    "64 PUSHINT UNTUPLEVAR ${transposeMasks} 68 PUSHINT ROLLX"
    "2 PUSHINT <{"
    ${tightScanlines()}
    "}>CONT REPEAT 4 1 BLKDROP2"
`;
