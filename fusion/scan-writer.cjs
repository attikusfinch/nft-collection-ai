// Encode one progressive JPEG scan in a single stack pass. Keep the
// repeated 256-bit masks in the short register window throughout. A high
// scan consists of 32 words of 32 coefficients, a small scan has 8.
const assert=require('node:assert/strict');
const {asm}=require('./grid.cjs');

function scanWriter(n,order=Array.from({length:n},(_,i)=>i),mode='mixed') {
  assert.equal(order.length,n);
  const slots=Array.from({length:n},(_,j)=>order.indexOf(j));
  assert(slots.every(i=>i>=0));
  assert(n===8||n===32);
  const types=Array(n).fill('int');
  assert(['mixed','dc','ac','ac15','ac3','ac1'].includes(mode));
  const mixed=mode==='mixed',ac=mode.startsWith('ac');
  const constants=mode==='ac1'?[3,1,127,63,15,254]:ac?[64,1,127,63,15,190]:[128,1,255,63,15,126];
  const mask=(k,i)=>i===2?(ac?'7':'8')+' PUSHPOW2DEC':'0x'+k.toString(16).padStart(2,'0').repeat(32)+' PUSHINT';
  const ops=constants.map((k,i)=>mask(k,i)+' SWAP');
  const pick=i=>i<16?'s'+i+' PUSH':i+' s() PUSH';
  // Entry: words, marker, bias, six constants, up to two partial words,
  // and a builder or tail. Value references move with the partial words.
  function encode(j,h) {
    const s=i=>'s'+(i+h);
    const input=pick(8+Number(mixed)+h+n-1-slots[j]);
    if(mode==='ac1') {
      // For the three possible amplitudes (-1,0,1), u&3 is (3,0,1).
      // Subtract (2,0,1) from 254 to form the three codewords.
      ops.push(input+' '+s(7)+' PUSH AND DUP 1 RSHIFT# '+s(7)+' PUSH AND XOR '+s(2)+' PUSH SWAP SUB');
      return;
    }
    // u = encoded DC difference or AC value + 64 per lane.
    // delta = u ^ 0x80, neg = (delta>>7) & 1,
    // mask = neg*255, mag = (delta ^ mask) + neg.
    // AC is already in offset binary with zero at 64. Treat the
    // difference as seven signed bits and adjust the final add.
    ops.push(input+(mixed?' '+s(8)+' PUSH ADD':'')+' s0 '+s(7)+' PUSH2 XOR DUP '+(ac?6:7)+' RSHIFT# '+s(8)+' PUSH AND',
      's0 '+s(7)+' PUSH2 MUL s2 s2 XCPU XOR ADD',
      'DUP 1 RSHIFT# '+s(7)+' PUSH AND OR'+
      (mode==='ac3'?'':' DUP 2 RSHIFT# '+s(7)+' PUSH AND OR')+
      (mode==='ac3'||mode==='ac15'?'':' DUP 4 RSHIFT# '+s(6)+' PUSH AND OR'),
      // u - (run + (run & ~mask)) + 126. The intermediate can be
      // negative. The full sum is in 0..254 in each byte.
      'SWAP NOT OVER AND ADD SUB '+s(2)+' PUSH ADD');
  }
  // Three full words per cell, with an optional prefix and suffix.
  // A cut specifies how many low bits of the boundary word belong to
  // the cell on its right. Hold the rest until the next builder. Each
  // word is Huffman-coded just once and no encoded data is reloaded.
  function region(start,count,cuts) {
    for(let i=cuts.length;i>=0;i--){
      const next=i<cuts.length;
      const first=start+4*i;
      if(i) {
        encode(first-1,Number(next));
        ops.push('DUP '+cuts[i-1]+' MODPOW2# ROT NEWC STREF '+cuts[i-1]+' STU');
      } else {
        ops.push('NEWC STREF');
        if(!start)ops.push(pick(7+Number(mixed)+Number(next))+' SWAP 80 STU');
      }
      for(let j=first;j<Math.min(start+count,first+3);j++){
        encode(j,Number(next)+Number(i>0));
        ops.push('256 STUR');
      }
      if(next)ops.push((i?'ROT ':'SWAP ')+cuts[i]+' RSHIFT# '+(256-cuts[i])+' STUR');
      ops.push('ENDC');
    }
  }
  if(n===32){
    // 1034 bytes in nine cells, the minimum for a byte-aligned snake.
    // Each eleven-word group takes 120, 120 and 112 bytes. The seven
    // remaining words occupy two 112-byte cells.
    region(25,7,[128]);
    region(14,11,[64,128]);
    region(3,11,[64,128]);
  } else {
    region(6,2,[]);
    region(3,3,[]);
  }
  region(0,3,[]);
  const extra=n+7+Number(mixed);
  ops.push(extra+' s() POP '+(extra-1)+' PUSHINT DROPX');
  return 'fun writeScan'+(mixed?'':mode)+'(words:('+types.join(',')+'),marker:int,'+
    (mixed?'bias:int,':'')+'tail:cell):cell asm\n'+asm(ops);
}
// Decide once from certified extrema over the full input domain.
// No data-dependent fast path or assumptions about a typical JPEG.
function scanModes(l) {
  const {certify}=require('./kernel.cjs');
  const rows=[];
  certify(l,rows);
  assert(l.spectrum&&!l.shuffle&&!l.words&&l.levels===127);
  return rows.map(([lo,hi],j)=>{
    if(j<3)return 'dc';
    const cap=x=>Math.min(127,Math.max(0,x>>l.k[j]))-64;
    const limit=Math.max(Math.abs(cap(lo)),Math.abs(cap(hi)));
    return limit<=1?'ac1':limit<=3?'ac3':limit<=15?'ac15':'ac';
  });
}
function scans(n,order,words,modes) {
  const args='(('+words.join(',')+'),marker,';
  if(!modes)return {code:scanWriter(n,order),emit:'return writeScan'+args+'dc?0:64*ONES,tail);'};
  assert(modes.slice(0,3).every(v=>v==='dc')&&modes.slice(3).every(v=>v.startsWith('ac')));
  const set=[...new Set(modes)];
  const code=set.map(mode=>scanWriter(n,order,mode)).join('\n');
  const take=k=>'return writeScan'+k+args+'tail);';
  const cases=set.map(mode=>{
    const mask=modes.reduce((bits,key,j)=>mode===key?bits|(1n<<BigInt(j)):bits,0n);
    return {mask,mode,count:modes.filter(v=>v===mode).length};
  }).sort((a,b)=>a.count-b.count);
  const last=cases.pop();
  const lines=cases.map(({mask,mode})=>'if('+(mode==='dc'?'dc':'(('+mask+'>>j)&1)!=0')+'){'+take(mode)+'}');
  lines.push(take(last.mode));
  return {code,emit:lines.join('\n    ')};
}
module.exports={scanWriter,scanModes,scans};
