// A deliberately small, byte-aligned subset of TVM codepage 0. Encodings
// follow ton-blockchain/ton crypto/fift/lib/Asm.fif. One instruction must fit
// a cell. If code continues through a ref, TVM's implicit JMPREF handles it.
const assert = require('node:assert/strict');
const {beginCell} = require('@ton/core');
const OPS = {
  swap:0x01, dup:0x20, over:0x21, drop:0x30, nip:0x31, rot:0x58, rotRev:0x59,swap2:0x5a,
  add:0xa0, sub:0xa1, rsub:0xa2, neg:0xa3, mul:0xa8, and:0xb0, or:0xb1, xor:0xb2,
  untuple:0x6f82, tuple:0x6f80, empty:0x6f00, append:0x6f8c, dropx:0x65, tuck:0x66,
  execute:0xd8, pushCont:0x8a, pop0:0x30
};
class Code {
  constructor() {this.parts=[{bytes:[],refs:[]}];this.gas=0;this.bytes=0;this.ops=0;}
  put(bytes,ref) {
    let p=this.parts.at(-1);
    if (p.bytes.length+bytes.length>127 || (ref && p.refs.length===3)) {
      p={bytes:[],refs:[]};
      this.parts.push(p);
      this.gas+=110;
    }
    for(const b of bytes) {assert(Number.isInteger(b)&&b>=0&&b<256);p.bytes.push(b);}
    if(ref)p.refs.push(ref);
    this.bytes+=bytes.length;
    this.gas+=10+8*bytes.length;
    this.ops++;
    return this;
  }
  op(...names) {
    for(const name of names) {
      const b=OPS[name];
      assert(b!==undefined,name);
      this.put(b>255?[b>>>8,b&255]:[b]);
    }
    return this;
  }
  push(i) {
    assert(i>=0 && i<512 && Number.isInteger(i), 'PUSH '+i);
    if(i>=256)return this.int(i).put([0x60]);
    return this.put(i<16?[0x20+i]:[0x56,i]);
  }
  push2(i,j) {
    if(i<16 && j<16)return this.put([0x53,16*i+j]);
    // When possible, leave the shorter PUSH as the second instruction.
    return this.push(i).push(j+1);
  }
  xcpu(i,j) {
    assert(i>=0&&i<16&&j>=0&&j<16);
    return this.put([0x51,16*i+j]);
  }
  xc2pu(i,j,k) {
    assert([i,j,k].every(x=>x>=0&&x<16));
    return this.put([0x54,0x10+i,j*16+k]);
  }
  int(x) {
    x=BigInt(x);
    if(x>=-5n&&x<=10n)return this.put([0x70+Number(x&15n)]);
    if(x>=-128n&&x<=127n)return this.put([0x80,Number(x&255n)]);
    if(x>=-32768n&&x<=32767n)return this.put([0x81,Number(x>>8n&255n),Number(x&255n)]);
    let width=19n;
    while (BigInt.asIntN(Number(width), x)!==x) width+=8n;
    assert(width<=259n && x>=-(1n<<256n) && x<1n<<256n);
    const bits=((width-19n)/8n<<width)|BigInt.asUintN(Number(width),x);
    const tail=bits.toString(16).padStart(Number((width+5n)/4n),'0');
    return this.put([0x82,...Buffer.from(tail,'hex')]);
  }
  mul(s) {
    if(s===1)return this;
    if(s===-1)return this.op('neg');
    return s>=-128&&s<=127?this.put([0xa7,s&255]):this.int(s).op('mul');
  }
  shr(n) {return this.put([0xab,n-1]);}
  shl(n) {return this.put([0xaa,n-1]);}
  // Drop n items under one live result, leaving the caller's other stack intact.
  keep(n) {
    assert(n>0 && n<512);
    if(n>=256)return this.int(n).put([0x62]).int(n).op('dropx');
    if(n<=15)return this.put([0x6c,16*n+1]);
    return this.put([0x57,n]).int(n-1).op('dropx');
  }
  finish() {
    // A long JMPREF chain is legal but stresses recursive BOC readers.
    // Group blocks under shallow continuations without changing the stack.
    const blocks=[];
    for(let k=0;k<this.parts.length;k+=48){
      let tail;
      for(let i=Math.min(k+48,this.parts.length)-1;i>=k;i--){
        const {bytes,refs}=this.parts[i];
        const b=beginCell().storeBuffer(Buffer.from(bytes));
        for(const r of refs)b.storeRef(r);
        if(tail)b.storeRef(tail);
        tail=b.endCell();
      }
      blocks.push(tail);
    }
    if(blocks.length===1)return blocks[0];
    let next;
    for(let k=blocks.length;k>0;k-=3){
      const b=beginCell();
      for(let j=Math.max(k-3,0);j<k;j++) {
        b.storeUint(0x8ad8,16).storeRef(blocks[j]);  // PUSHREFCONT EXECUTE
      }
      if(next)b.storeRef(next);
      next=b.endCell();
    }
    return next;
  }
}
module.exports={Code};
