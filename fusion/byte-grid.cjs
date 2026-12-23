// The Python exporter optionally rounds selected word differences. The
// compiler does no rounding. Prove that the stored deltas are multiples
// of the declared unit and that even the sum of the maxima fits a byte.
const assert=require('node:assert/strict');
const {Code}=require('../turbo/asm.cjs');
const {roll,asm}=require('./grid.cjs');
const unit=0x0001000100010001000100010001000100010001000100010001000100010001n;
const mask=unit*255n;

function byteGrid(groups,n,shift) {
  const adaptive=Array.isArray(shift);
  assert(n>0&&n%2===0&&n<=248);
  if(adaptive)assert(shift.length===n&&shift.every(x=>Number.isInteger(x)&&x>0&&x<=256));
  else assert(Number.isInteger(shift)&&shift>=1&&shift<=8);
  const units=adaptive?shift.map(BigInt):Array(n).fill(1n<<BigInt(shift));
  const peaks=new Uint16Array(n*16);
  const out=groups.map(({key,columns})=>{
    const max=new Uint8Array(n*16);
    const packed=columns.map(row=>{
      assert.equal(row.length,n);
      const values=[];
      for(let j=0;j<n;j++) {
        const v=row[j];
        const a=v/units[j];
        assert((a&mask)===a&&a*units[j]===v,'grid contains a non-byte term');
        for(let k=0;k<16;k++){
          const i=j*16+k;
          max[i]=Math.max(max[i],Number(a>>BigInt(k*16)&255n));
        }
        if(j&1)values[j>>1]|=a<<8n;
        else values.push(a);
      }
      return values;
    });
    for(let j=0;j<max.length;j++)peaks[j]+=max[j];
    return {key,columns:packed};
  });
  assert(peaks.every(v=>v<=255),'packed byte carry');
  return out;
}

function unpackGrid(n,shift,name) {
  const adaptive=Array.isArray(shift);
  const packed=n/2;
  const ops=['SWAP '+packed+' PUSHINT UNTUPLEVAR '+roll(packed),
    '0x'+mask.toString(16)+' PUSHINT SWAP'];
  if(!adaptive)ops.push('0x'+(mask<<BigInt(shift)).toString(16)+' PUSHINT SWAP');
  const scale=u=>u===1?'':u<=127?' '+u+' MULCONST':u===256?' 8 LSHIFT#':' '+u+' PUSHINT MUL';
  const pick=i=>i<16?'s'+i+' PUSH':i+' s() PUSH';
  for(let i=0;i<n;i++){
    // Above the old rows are the masks, the remaining slice of the
    // full-width column and the next full value. With adaptive units a
    // single mask is sufficient. Each multiply fits the 16-bit lanes.
    const q=packed+(adaptive?2:3)+i-(i>>1);
    const extract=adaptive?((i%2?'8 RSHIFT# ':'')+'s3 PUSH AND'+scale(shift[i])):
      i%2===0?'s4 PUSH AND '+shift+' LSHIFT#':
      (shift===8?'':(8-shift)+' RSHIFT# ')+'s3 PUSH AND';
    ops.push((i%3===0?'CTOS ':'')+'256 LDU SWAP '+pick(q)+' '+extract+
      ' ADD '+(adaptive?2:3)+' ROLLREV'+(i%3===2&&i+1<n?' PLDREF':''));
  }
  ops.push((adaptive?2:3)+' BLKDROP '+n+' PUSHINT TUPLEVAR '+packed+' s() POP '+(packed-1)+' PUSHINT DROPX');
  return 'fun '+name+'(compressed:array<int>,base:cell):array<int> asm\n'+asm(ops);
}
// Fixed-width PUSHINT. Five bits of length, three zero sign bits, then
// exactly 256 bits of data. A zero literal has the same gas and length
// as any other value and cannot swallow following instructions.
function literal(a,b) {
  assert(b>=0n&&b<1n<<256n);
  return a.put([0x82,0xf0,...Buffer.from(b.toString(16).padStart(64,'0'),'hex')]);
}

// The full-width anchor can itself be a straight-line program. Read the
// packed deltas once, then add one literal per row. All columns of an
// anchor have the same instruction boundaries and stack depth. Their data
// come exclusively from the hash-committed model, never from a buyer.
function anchorCode(values,shift) {
  const n=values.length, packed=n/2;
  const units=Array.isArray(shift)?shift:Array(n).fill(1<<shift);
  assert(n>0 && n<=248 && !(n&1) && units.length===n);
  const a=new Code();
  a.int(packed).op('untuple').int(mask);
  for(let i=0;i<n;i++) {
    const index=packed+i-(i>>1);
    if(i&1)a.push(index).shr(8).push(i+1);
    else a.push2(index,i);
    a.op('and');
    const u=units[i];
    assert(Number.isInteger(u)&&u>0&&u<=256);
    if(u===256)a.shl(8);else a.mul(u);
    literal(a,values[i]).op('add');
  }
  a.int(n).op('tuple').keep(packed+1);
  return a.finish();
}
function deltaCode(values,add) {
  const n=values.length;
  assert(n>0&&n<=124);
  const a=new Code();
  for(const v of values){
    if(add)a.push(n-1);
    literal(a,v);
    if(add)a.op('add');
  }
  return a.finish();
}
function readDeltas(n,cols,name) {
  assert(n>0&&n<=124&&cols>=1&&cols<=5);
  const names=Array.from({length:cols},(_,i)=>String.fromCharCode(97+i));
  const lines=['CTOS BLESS EXECUTE'];
  for(let i=1;i<cols;i++){
    // Adding a column pushes exactly n new rows over the old ones.
    // Drop each old group before calling the next routine. The height
    // stays bounded even with the widest supported embedding tables.
    lines.push(roll(n)+' CTOS BLESS EXECUTE '+n+' PUSHINT '+n+' PUSHINT BLKSWX '+n+' PUSHINT DROPX');
  }
  lines.push(n+' PUSHINT TUPLEVAR');
  return 'fun '+name+'('+names.map(s=>s+':cell').join(',')+'):array<int> asm('+names.reverse().join(' ')+')\n'+asm(lines);
}
module.exports={byteGrid,unpackGrid,anchorCode,deltaCode,readDeltas};
