// A 16 x 16 transpose in the TVM short stack window. Operate on the
// top matrix in place, moving the last two results into slots just freed
// by the following pair. All 16 registers stay directly addressable.
// The three matrices in one scanline use the same instruction stream.
const assert=require('node:assert/strict');
const {seq}=require('./kernel.cjs');
const {roll}=require('./grid.cjs');

// Consume 6 RGB registers into three GRB word pairs. The final 48
// words are in reverse order. Adjusting the register labels below
// eliminates the need for a separate permutation.
function pairColumns() {
  const triple='ROT 8 LSHIFT# OR s0 s2 XCHG 8 LSHIFT# OR 2SWAP 8 LSHIFT# OR';
  return seq(8,j=>roll(6*j)+' 12 PUSHINT UNTUPLEVAR '+triple+' 6 3 BLKSWAP '+triple);
}

function transpose16(destination,reversed=false) {
  const lines=[];
  // Labels are positions in the matrix. The array is in stack-depth
  // order, with the final input at depth zero.
  const at=seq(16,j=>reversed?j:15-j);
  const swap=(a,b)=>{[at[a],at[b]]=[at[b],at[a]];};
  const reg=j=>'s'+j;
  lines.push('3 PUSHINT <{ 16 PUSHINT 32 PUSHINT BLKSWX');
  for(const stride of [1,2,4,8]) {
    const bits=16*stride;
    const mask=((1n<<256n)-1n)/((1n<<BigInt(bits))+1n);
    lines.push('0x'+mask.toString(16)+' PUSHINT 16 ROLLREV');
    const todo=new Set(seq(16,i=>i).filter(i=>!(i&stride)));
    while(todo.size) {
      // Prefer the pair containing either of the current stack tops.
      const ready=[at[0],at[1]].map(x=>x&~stride).find(i=>todo.has(i));
      const a=ready??todo.values().next().value;
      const b=a|stride;
      const i=at.indexOf(a);
      swap(1,i);
      const j=at.indexOf(b);
      swap(0,j);
      assert(at[0]===b&&at[1]===a);
      if(i!==1&&j!==0)lines.push(reg(i)+' '+reg(j)+' XCHG2');
      else if(i!==1)lines.push('s1 '+reg(i)+' XCHG');
      else if(j!==0)lines.push('s0 '+reg(j)+' XCHG');
      // t=((b>>bits)^a)&mask; then output a^t and b^(t<<bits).
      lines.push('DUP '+bits+' RSHIFT# s2 PUSH XOR 17 s() PUSH AND '+
        's2 s2 XCPU XOR s0 s2 XCHG '+bits+' LSHIFT# XOR');
      todo.delete(a);
    }
    lines.push('16 ROLL DROP');
  }
  lines.push('}>CONT REPEAT');
  destination.push(lines.join(' '));
  const labels=at.reverse();
  return seq(48,j=>((reversed?47-j:j)&~15)+labels[j&15]);
}
module.exports={transpose16,pairColumns};
