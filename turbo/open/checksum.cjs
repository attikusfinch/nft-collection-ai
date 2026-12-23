// PNG IDAT integrity words for arbitrary seeds. Keep the CRC-32 remainder
// in a redundant 256-bit representation between rows. This avoids a table
// lookup per byte. A single final reduction gives the standard PNG checksum.
const assert=require('node:assert/strict');
const {stream}=require('../edition.cjs');
const {crc32}=require('node:zlib');
const {repeat}=require('../weights.cjs');
const POLY=0xedb88320;
const step=x=>(x>>>1)^((x&1)?POLY:0);
const lift=x=>((x^((x>>>31)?POLY:0))<<1)|(x>>>31);
function iterate(f,v,n) {
  for(let i=0;i<n;i++)v=f(v);
  return v;
}
// In reflected order, the residue of 1<<k is lift^k(1). Each set of
// shifts represents step^width(1), so by linearity the same identity
// consumes a whole word. Check it on every basis bit at compile time.
const shifts={
  128:[1,10,22,41,55,84],
  136:[13,15,18,50,104,111],
  192:[0,2,19,22,27,36,46,52]
};
function fold(width) {
  const taps=shifts[width],words=width>>6,pad=width%64;
  assert(width+Math.max(...taps)<=256);
  for(let j=0;j<width;j++)assert.equal(
    taps.reduce((x,s)=>x^iterate(lift,1,j+s),0),iterate(step,1,width-j));
  // c slice -> slice c'. A 136-bit fold includes the zero PNG filter byte.
  const ops=repeat(words,()=> 'LDULE8');
  ops.push('s0 s'+(1+words)+' XCHG');
  for(let i=words-1;i>=0;i--){
    const n=i*64+pad;
    if(n)ops.push('SWAP '+n+' LSHIFT#');
    ops.push('XOR');
  }
  ops.push(width+' RSHIFT#MOD');
  // Evaluate in descending powers. BLKPUSH supplies all copies of the
  // low word once, so each subsequent tap takes only a shift and XOR.
  ops.push((taps.length-1)+' 0 BLKPUSH');
  for(let i=taps.length-1;i>0;i--)ops.push((taps[i]-taps[i-1])+' LSHIFT# XOR');
  if(taps[0])ops.push(taps[0]+' LSHIFT#');
  return ops.join(' ')+' XOR';
}
const asm64=first=>[fold(first?136:128),fold(192),fold(192)].join(' SWAP ')+' NIP';
const reduce=repeat(16,i=>(BigInt(iterate(lift,i<<28,4)>>>0)<<224n)+' PUSHINT').join(' ');
const src=`
const CRC_START = ${~crc32(stream)>>>0}
fun front64(c:int,s:slice):int asm "${asm64(true)}"
fun back64(c:int,s:slice):int asm "${asm64(false)}"
fun reduceTable():array<int> asm "${reduce} 16 PUSHINT TUPLEVAR"
fun reduceCRC(c:int):int {
    val tab=reduceTable();
    var r=c;
    repeat(56) {
        r=(((r&((1<<252)-1))<<4)^tab.get(r>>252));
    }
    return r>>224;
}
// Sum the four 32-byte words first. With radix R=2^32-1,
// sum(x[i]*(1+R)^i) mod R^2 gives both the total and first moment.
// Grouping two adjacent lanes permits moments larger than 65535.
// In a white row the block index contribution is only 6*8160=48960.
fun moments(word:int): (int,int) asm
    "18446744065119617025 PUSHINT MOD 32 PUSHPOW2DEC DIVMOD"
@inline
fun adlerRow(w:int,x:int,y:int,z:int,mask:int,pairs:int,mutate a:int,mutate b:int) {
    val w1=(w>>8)&mask;
    val x1=(x>>8)&mask;
    val y1=(y>>8)&mask;
    val z1=(z>>8)&mask;
    val i=w1+(w&mask);
    val j=x1+(x&mask);
    val k=y1+(y&mask);
    val m=i+j+k+z1+(z&mask);
    val hi=(m>>16)&pairs;
    val (moment,total)=moments(hi+(m&pairs));
    b+=129*a+(((i*3+j*2+k)%65535)<<5)+(moment<<2)+((hi%65535)<<1)+total+(w1+x1+y1+z1)%65535;
    a+=total;
}
fun digest(head:cell,count:int,c:int,a:int,b:int):(cell,int,int,int) {
    val mask=${'0x'+'00ff'.repeat(16)};
    val pairs=0x0000ffff0000ffff0000ffff0000ffff0000ffff0000ffff0000ffff0000ffff;
    var cursor=head;
    var crc=c;
    var s1=a;
    var s2=b;
    repeat(count){
        var front=cursor.beginParse();
        front.skipBits(8);
        crc=front64(crc,front);
        val w=front.loadUint(256);
        val x=front.loadUint(256);
        var back=front.loadRef().beginParse();
        crc=back64(crc,back);
        val y=back.loadUint(256);
        val z=back.loadUint(256);
        adlerRow(w,x,y,z,mask,pairs,mutate s1,mutate s2);
        cursor=back.loadRef();
    }
    return (cursor,crc,s1%65521,s2%65521);
}
fun little(s:slice):int asm "PLDULE4"
fun endChunk(c:int,a:int,b:int):cell {
    val adler=(b<<16)|a;
    val trailer=beginCell().storeUint(adler,32).endCell();
    var crc=reduceCRC(c)^little(trailer.beginParse());
    repeat(32) { crc=(crc>>1)^((-(crc&1))&0xedb88320); }
    return beginCell().storeUint(adler,32).storeUint(crc^0xffffffff,32)
        .storeUint(0x0000000049454e44ae426082,96).endCell();
}
`;
module.exports=src;
