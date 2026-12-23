// From a 16x16 tensor in 4x4 spatial phases to progressive JPEG scans.
// Each of the K channels is produced by the network on the current order.
// No pose-specific data, static image regions or raster templates.
const {jpegLayout}=require('./spectral.cjs');
const {scans}=require('./scan-writer.cjs');
const {seq}=require('./kernel.cjs');
const {asm,read,store}=require('./grid.cjs');
const assert=require('node:assert/strict');
const pick=i=>i<16?'s'+i+' PUSH':i+' s() PUSH';
const mask=bits=>'0x'+(((1n<<256n)-1n)/((1n<<BigInt(bits))+1n)).toString(16)+' PUSHINT';
const hex=bytes=>'"'+Buffer.from(bytes).toString('hex')+'".hexToSlice()';

function transpose() {
  // Begin with a 16-element tuple of phase tuples, and the band index.
  // Form 8 words of 16 pairs by adjoining adjacent horizontal phases.
  const lines=[];
  const at=(i,phase)=>pick(i+1)+' '+phase+' INDEX '+pick(i+1)+' INDEXVAR';
  for(let j=0;j<8;j++)lines.push(at(j,2*j)+' 8 LSHIFT# '+at(j+1,2*j+1)+' OR');
  lines.push('2 8 BLKDROP2');
  // Input register bits (high to low): row phase 1, row phase 0,
  // column phase 1. Lane bits: row 1, inverted column 1 and 0, row 0.
  // Only two pairs of bit positions must be interchanged.
  const locations=seq(8,j=>7-j);
  const reg=j=>'s'+j;
  const swap=(i,j)=>{[locations[i],locations[j]]=[locations[j],locations[i]];};
  for(const [bit,lane] of [[1,0],[2,3]]) {
    const bits=16<<lane;
    lines.push(mask(bits)+' 8 ROLLREV');
    const todo=new Set(seq(8,i=>i).filter(i=>!(i&bit)));
    while(todo.size) {
      const ready=[locations[0],locations[1]].map(v=>v&~bit).find(k=>todo.has(k));
      const a=ready??todo.values().next().value,b=a|bit;
      const i=locations.indexOf(a);
      swap(1,i);
      const j=locations.indexOf(b);
      swap(0,j);
      assert(locations[0]===b&&locations[1]===a);
      if(i!==1&&j!==0)lines.push(reg(i)+' '+reg(j)+' XCHG2');
      else if(i!==1)lines.push('s1 '+reg(i)+' XCHG');
      else if(j!==0)lines.push('s0 '+reg(j)+' XCHG');
      lines.push('DUP '+bits+' RSHIFT# s2 PUSH XOR s9 PUSH AND '+
        's2 s2 XCPU XOR s0 s2 XCHG '+bits+' LSHIFT# XOR');
      todo.delete(a);
    }
    lines.push('8 ROLL DROP');
  }
  const target=seq(8,j=>3-(j>>1)+4*(j&1)).reverse();
  for(let i=7;i>0;i--) {
    const k=locations.indexOf(target[i]);
    if(i!==k)lines.push(reg(k)+' '+reg(i)+' XCHG');
    swap(i,k);
  }
  assert.deepEqual(locations,target);
  return lines;
}
function codecMath() {
  return `const ONES=0x${'01'.repeat(32)}
// Each Huffman prefix uses 8-k bits. Signed amplitudes occupy the
// remaining k bits. The byte 0xff is never used by a generated value.
@inline
fun coded(u:int):int {
    // Convert offset binary to signed 8-bit lanes and take absolute
    // values without any borrows. After the bit spread, run=2^k-1.
    // A negative amplitude costs one run, a nonnegative one costs two.
    // Each subtrahend fits a byte. The subsequent addition restores
    // every lane into 0..254, including the all-negative DC case.
    val delta=u^(128*ONES);
    val neg=(delta>>7)&ONES;
    val mask=neg*255;
    val mag=(delta^mask)+neg;
    var run=mag|((mag>>1)&(63*ONES));
    run|=(run>>2)&(63*ONES);
    run|=(run>>4)&(15*ONES);
    return u-((run&(~mask))+run)+126*ONES;
}
@inline
fun differ(v:int,mutate last:int):int {
    // Adjacent values are in 0..127. Bias by 128 to prevent byte borrows.
    val out=(v|(128*ONES))-(v>>8)-(last<<248);
    last=v&255;
    return out;
}
`;
}
function spectralRaster(spec,modes=null) {
  const {K,header,end}=jpegLayout(spec);
  const [y,c]=spec;
  assert(K>3 && K<=128 && header.length<254 && end.length<128);
  const chunks=[header.slice(0,120),header.slice(120)];
  const loads=seq(16,i=>'reloadBands(grid.mustGet('+i+'))').join(',\n        ');
  const words=seq(8,i=>'a'+i);
  const writer=scans(8,undefined,words,modes);
  return `
type Bands=map<uint4,cell>
type Frequencies=array<array<int>>
fun refAt(root:cell,i:int):cell asm "SWAP" "CTOS" "SWAP" "PLDREFVAR"

fun packBands(xs:array<int>):cell asm "${K} PUSHINT UNTUPLEVAR ${store(K,false,247)}"
fun reloadBands(root:cell):array<int> asm "${read(K,247)} ${K} PUSHINT TUPLEVAR"
fun frequencies(grid:map<uint8,cell>):Frequencies {
    return [${loads}];
}
fun ordered(input:Frequencies,j:int):(${words.map(()=>'int').join(',')}) asm
${asm(transpose())}

${codecMath()}
${writer.code}
fun frequencyScan(input:Frequencies,j:int,tail:cell):cell {
    var (${words.join(',')})=ordered(input,j);
    val dc=j<3;
    val id=dc?j+1:(j<${y+2}?1:(j<${y+c+1}?2:3));
    val k=dc?0:j-(id==1?2:(id==2?${y+1}:${y+c}));
    val marker=0xffda0008010000000000|(id<<32)|(k*0x10100);
    if (dc) {
        var last=64;
        ${words.map(v=>v+'=differ('+v+',mutate last);').join('\n        ')}
    }
    ${writer.emit}
}
fun jpegEnd():cell {
    return beginCell().storeSlice(${hex(end)}).endCell();
}
fun jpegHeader(body:cell):cell {
    val tail=beginCell().storeSlice(${hex(chunks[1])}).storeRef(body).endCell();
    return beginCell().storeSlice(${hex(chunks[0])}).storeRef(tail).endCell();
}
`;
}
module.exports={spectralRaster,transpose,codecMath};
