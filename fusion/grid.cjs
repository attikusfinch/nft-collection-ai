// Generate static stack shuffles for the model shape. Each coarse spatial
// site has a 16-bit lane. A subpixel position across all sites is a phase.
// A phase has five groups of channels: four directions and local features.
const assert=require('node:assert/strict');
const {seq,tile}=require('./kernel.cjs');
const {beginCell}=require('@ton/core');
const roll=n=>n<1?'':n<17?n+' ROLL':n+' PUSHINT ROLLX';
const rev=n=>n<1?'':n<17?n+' ROLLREV':n+' PUSHINT ROLLREVX';
const asm=lines=>lines.map(line=>'    "'+line.trim()+'"').join('\n');
const work=(n,op)=>Array(n).fill(op).join(' ');
const blocks=n=>seq(Math.ceil(n/4),i=>Math.min(n-4*i,4));
function store(n,tail=false,bits=246) {
  const ops=[];
  for (const b of blocks(n).reverse()) {
    ops.push((b>1?b+' '+Number(tail)+' REVERSE ':'')+'NEWC '+(tail?'STREF ':'')+work(b,bits+' STU')+' ENDC');
    tail=true;
  }
  return ops.join(' ');
}
function read(n,bits=246) {
  return 'CTOS '+blocks(n).map(b=>work(b,bits+' LDU')).join(' PLDREF CTOS ')+' DROP';
}
// A phase already needs a root to hold its four references. Use the
// available 1023 data bits for up to four *first* direction registers.
// Small directions leave room for a direct reference to local features.
// Otherwise the last direction carries the pointer to those features.
function phaseIO(d,q,inline=true) {
  const u=d-4*q;
  assert(u>0 && q>0);
  const direct=inline && q<=4;
  const put=[store(u)];
  if(direct)put.push(rev(4*q));
  else put.push(store(q,true),rev(3*q));
  put.push(store(q),rev(2*q),store(q),rev(q));
  let width=0;
  if(direct) {
    // [locals, first, fourth, third, second] -> [locals, fourth, third, second, first]
    put.push(store(q),q+' 3 BLKSWAP');
    width=q;
  } else if(inline) {
    put.push(store(q-4),rev(4));
    width=4;
  } else put.push(store(q));
  if(width>1)put.push(width+' 0 REVERSE');
  put.push('NEWC',work(width,'246 STU'),'STREF STREF STREF STREF ENDC');
  const dir=i=>{
    if(inline && i===0)
      return 'CTOS '+work(width,'246 LDU')+(direct?' DROP':' PLDREF '+read(q-width));
    return 'CTOS '+(direct?i-1:i)+' PLDREFIDX '+read(q);
  };
  const local='CTOS 3 PLDREFIDX '+(direct?'':work(blocks(q).length,'CTOS PLDREF'))+' '+read(u);
  return {put:put.join(' '),dir,local};
}
const name=(d,q)=>d+'x'+q;
// Group surviving lanes by distance from their destination. Most
// boundaries need a single shift. In the 128px JPEG layout the row bits
// straddle the column bits, so a vertical step needs two disjoint masks.
function boundary(layout,i,q) {
  const [dr,dc]=[[0,1],[0,-1],[1,0],[-1,0]][i];
  const xy=seq(16,t=>tile(t,layout));
  const shifts=new Map();
  for(const [t,[r,c]] of xy.entries()) {
    const pos=xy.findIndex(([x,y])=>x===r+dr&&y===c+dc);
    if(pos<0)continue;
    const k=pos-t;
    shifts.set(k,(shifts.get(k)??0n)|(65535n<<BigInt(t*16)));
  }
  const masks=[...shifts.values()].map(v=>'0x'+v.toString(16)+' PUSHINT').join(' ');
  const ops=[...shifts.keys()].map(k=>Math.abs(k)*16+(k>0?' LSHIFT#':' RSHIFT#'));
  assert(ops.length===1||ops.length===2);
  if(ops.length===1)return masks+' '+work(q,roll(q)+' OVER AND '+ops[0]+' SWAP')+' DROP';
  return masks+' '+work(q,roll(q+1)+' DUP s3 PUSH AND '+ops[0]+
    ' SWAP s2 PUSH AND '+ops[1]+' OR 2 ROLLREV')+' 2DROP';
}
function grid(l,inline=true) {
  const d=l.input,q=Math.floor(d/l.shift), key=name(d,q);
  assert(d%4===0 && d<=128 && q>0 && q<=16);
  const io=phaseIO(d,q,inline);
  const dir=seq(4,i=>[
    roll(i*q)+' '+io.dir(i),
    roll((i+1)*q)+' <{ '+boundary(l.laneOrder,i,q)+' }>CONT IF'
  ]).flat();
  dir.push(roll(4*q)+' '+io.local);
  const put=io.put;
  return `
fun phase${key}(xs:array<int>):cell asm
    "${d} PUSHINT UNTUPLEVAR ${put}"
fun gather${key}(a:cell,fa:bool,b:cell,fb:bool,c:cell,fc:bool,e:cell,fe:bool,local:cell):array<int>
    asm(local fe e fc c fb b fa a)
${asm(dir)}
    "${d} PUSHINT TUPLEVAR"
`;
}
function packGroup(l,count,inline=true) {
  const d=l.input,q=Math.floor(d/l.shift);
  assert(d*count<=255);
  // Each phase is already grouped by the compiler. Keep the remaining
  // stack entries in place, roll the finished cells below the next phase.
  const parts=[d*count+' PUSHINT UNTUPLEVAR'];
  const {put}=phaseIO(d,q,inline);
  for(let i=count-1;i>=0;i--) parts.push(put+' '+rev(i*d));
  parts.push('NEWC '+work(count,'STREF')+' ENDC');
  return `
fun save${name(d,q)}n${count}(xs:array<int>):cell asm
${asm(parts)}
`;
}
// Four wide registers take 1024 bits. The cell permits 1023. Only
// the high bit of every fourth register must be zero. For each affected
// output, move a constant between two independent token groups. Every
// choice in those groups receives the same opposite adjustment, so all
// combinations (including the withheld ones) are exactly preserved.
function fitFour(groups) {
  const n=groups[0].columns[0].length;
  const moves=[];
  for(let j=3;j<n;j+=4) {
    const msb=groups.map(({columns})=>columns.map(xs=>Number(xs[j]>>240n)));
    const hi=msb.map(xs=>Math.max(...xs));
    const src=hi.findIndex(h=>h>=32768);
    if(src<0)continue;
    assert(hi.reduce((s,h)=>s+h,0)<=65535);
    const excess=hi[src]-32767;
    if(Math.min(...msb[src])<excess)return false;
    const dest=hi.findIndex((h,i)=>i!==src && h+excess<=32767);
    if(dest<0)return false;
    moves.push([j,src,dest,BigInt(excess)<<240n]);
  }
  for(const [j,src,dest,delta] of moves) {
    for(const col of groups[src].columns)col[j]-=delta;
    for(const col of groups[dest].columns)col[j]+=delta;
  }
  return true;
}
function widthAt(group,i) {return group===4&&i===3?255:256;}
function storeBias(values,group=3) {
  let tail=beginCell().endCell();
  for (let j=Math.ceil(values.length/group)-1;j>=0;j--) {
    const b=beginCell();
    for(let i=0;i<group;i++)b.storeUint(values[group*j+i]??0n,widthAt(group,i));
    tail=b.storeRef(tail).endCell();
  }
  return tail;
}
function biasLoader(n,views=false,extra=false,cols=extra?6:views?4:3,fn="biases"+n,group=3) {
  // Only column pointers and two groups of data live in the short stack
  // window. Sum horizontally before proceeding to the next group of rows.
  assert(Number.isInteger(cols) && cols>=1 && cols<=6);
  assert(group===3||group===4);
  const names=seq(cols,i=>String.fromCharCode(97+i));
  const count=Math.ceil(n/group);
  const load=' CTOS '+seq(group,i=>widthAt(group,i)+' LDU').join(' ')+' PLDREF ';
  const add=roll(group)+' ADD '+work(group-1,'s0 s'+group+' XCHG ADD')+' '+rev(group-1);
  const step=[load+rev(cols+group-1),...seq(cols-1,()=>roll(group)+load+rev(cols+2*group-2)+' '+add),
    cols+' '+group+' BLKSWAP'];
  return `
fun ${fn}(${names.map(x=>x+':cell').join(',')}):array<int> asm(${names.reverse().join(' ')})
    "${count} PUSHINT <{"
${asm(step)}
    "}>CONT REPEAT ${cols+count*group-n} BLKDROP ${n} PUSHINT TUPLEVAR"
`;
}
function stitch(n) {
  return `
fun retain${n}(xs:array<int>):cell asm "${n} PUSHINT UNTUPLEVAR ${store(n)}"
fun reload${n}(root:cell):array<int> asm "${read(n)} ${n} PUSHINT TUPLEVAR"
`;
}
module.exports={grid,packGroup,storeBias,biasLoader,fitFour,stitch,rev,roll,asm,work,store,read};
