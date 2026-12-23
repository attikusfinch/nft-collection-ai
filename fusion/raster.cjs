// One block of 2 scanlines in each of four coarse rows for native RGB64.
// No scalar per-pixel loops in TVM. Pack channel pairs, reverse the bit
// order inside every byte and transpose three 16x16 matrices in registers.
const assert=require('node:assert/strict');
const {asm,roll,work}=require('./grid.cjs');
const {seq}=require('./kernel.cjs');
const {header}=require('./codec.cjs');
const pick=i=>i<16?'s'+i+' PUSH':i+' s() PUSH';
const mask=n=>'0x'+(((1n<<256n)-1n)/((1n<<BigInt(n))+1n)).toString(16)+' PUSHINT';
function pairWords(wide=false) {
  const slots=[];
  if(wide) {
    for(let col=0;col<8;col++) for(let x=0;x<4;x++) {
      const q=12*col+11-3*x;
      slots.push(q-1,q,q-2);
    }
  } else for (let r=0;r<2;r++) for (let col=0;col<8;col++) {
    const q=12*col+11-6*r; // depth of R0 under the highest tuple
    slots.push(q-1,q,q-2,q-4,q-3,q-5);
  }
  const lines=seq(8,i=>roll(12*i)+' 12 PUSHINT UNTUPLEVAR');
  for(let j=0;j<48;j++)
    lines.push(pick(slots[2*j]+j)+' 8 LSHIFT# '+pick(slots[2*j+1]+j+1)+' OR');
  lines.push('96 PUSHINT 48 PUSHINT BLKSWX 96 PUSHINT DROPX');
  return lines;
}
function reverseBytes(group=8) {
  // Move a short group over the bit masks, then rotate the group in
  // place. All three masks stay in the 4-bit stack window. The high and
  // low halves of every field are independent, so no XOR temporary is needed.
  assert(48%group===0 && group<=11);
  const lines=[mask(1)+' '+mask(2)+' '+mask(4)];
  for(let i=0;i<48;i+=group) {
    // Move the bottom group above the three masks.
    const move=group+' PUSHINT '+(48-group+3)+' PUSHINT BLKSWX';
    const loop=[move+' '+group+' PUSHINT <{'];
    [1,2,4].forEach((k,j)=>{
      const m=group+3-j;
      loop.push('DUP '+k+' RSHIFT# s'+m+' PUSH AND s1 s'+m+' XCPU AND '+k+' LSHIFT# OR');
    });
    loop.push((group-1)+' ROLLREV }>CONT REPEAT 3 '+group+' BLKSWAP');
    lines.push(loop.join(' '));
  }
  lines.push('3 BLKDROP');
  return lines;
}
function transpose(lines) {
  let index=seq(48,i=>i);
  for(const stride of [1,2,4,8]) {
    const bits=16*stride, next=[];
    lines.push(mask(bits));
    for(let j=0;j<48;j++) {
      if (j&stride) continue;
      const a=48-index.indexOf(j)+next.length, b=49-index.indexOf(j+stride)+next.length;
      lines.push(pick(a)+' '+pick(b)+' DUP '+bits+' RSHIFT# s2 PUSH XOR '+pick(3+next.length)+
        ' AND s2 s2 XCPU XOR s0 s2 XCHG '+bits+' LSHIFT# XOR');
      next.push(j,j+stride);
    }
    lines.push('49 PUSHINT 48 PUSHINT BLKSWX 49 PUSHINT DROPX');
    index=next;
  }
  return index;
}
function finish(lines,index) {
  let made=0;
  for(let row=3;row>=0;row--) {
    for(let j=3;j>=0;j--) {
      // Each leaf has two adjacent 48-byte segments. The middle matrix
      // carries the tail of row 0 and the head of row 1, 128 bits each.
      const high=j<2;
      const pickWord=(g,lane,temp)=>pick(47-index.indexOf(g*16+15-lane)+made+temp);
      for(const t of [1,0]) {
        const l=row*4+2*(j%2)+t, base=(1-t)*2;
        if (high) {
          lines.push(pickWord(1,l,base)+' 128 RSHIFT# '+pickWord(0,l,base+1));
        } else {
          lines.push(pickWord(2,l,base)+' '+pickWord(1,l,base+1)+' 128 MODPOW2#');
        }
      }
      lines.push('NEWC '+work(2,high?'256 STU 128 STU':'128 STU 256 STU')+' ENDC');
      made++;
    }
    lines.push('NEWC STREF STREF STREF STREF ENDC');
    made-=3;
  }
  assert.equal(made,4);
  lines.push('NEWC STREF STREF STREF STREF ENDC 48 PUSHINT ROLLREVX 48 PUSHINT DROPX');
}
function raster() {
  const lines=pairWords();
  lines.push(...reverseBytes());
  const index=transpose(lines);
  finish(lines,index);
  const row=seq(4,j=>'OVER '+(3-j)+' PLDREFIDX CTOS NEWC ROT SWAP STREF STSLICE ENDC');
  return `
fun raster(a:array<int>,b:array<int>,c:array<int>,d:array<int>,e:array<int>,f:array<int>,g:array<int>,h:array<int>):cell asm
${asm(lines)}
fun refAt(root:cell,i:int):cell asm "SWAP" "CTOS" "SWAP" "PLDREFVAR"
fun prependRow(block:cell,tail:cell):cell asm
    "SWAP CTOS SWAP"
${asm(row)}
    "NIP"
type Bands = map<uint4,cell>
fun joinImage(bands:Bands):cell {
    var tail=refAt(refAt(bands.mustGet(7),3),3);
    var i=31;
    repeat(32) {
        val group=refAt(bands.mustGet(i&7),i>>3);
        if (i==31) {
            var j=2;
            repeat(3) {
                tail=beginCell().storeSlice(refAt(group,j).beginParse()).storeRef(tail).endCell();
                j-=1;
            }
        } else {
            tail=prependRow(group,tail);
        }
        i-=1;
    }
    return beginCell().storeSlice("${header(64).toString('hex')}".hexToSlice()).storeRef(tail).endCell();
}
`;
}
module.exports={raster,reverseBytes,pairWords,transpose};
