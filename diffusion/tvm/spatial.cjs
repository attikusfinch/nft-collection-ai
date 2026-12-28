'use strict';
const {asm,work,read,store,rev,roll,grid,packGroup}=require('../../fusion/grid.cjs');
const {seq}=require('../../fusion/kernel.cjs');
const {pack}=require('../../turbo/simd.cjs');
const assert=require('node:assert/strict');

// Each D phase is a chain of four registers per cell. A concatenation is
// virtual, even if a direction straddles the two tensors.
function range(start,n) {
  const skip=start%4;
  return work(Math.floor(start/4),'CTOS PLDREF')+' '+read(n+skip)+
    (skip?' '+skip+' PUSHINT '+n+' PUSHINT BLKSWX '+skip+' BLKDROP':'');
}
function boundary(dir) {
  const [dy,dx]=[[0,1],[0,-1],[1,0],[-1,0]][dir];
  const mask=pack(seq(16,i=>{
    const r=(i>>2)+dy,c=i%4+dx;
    return r>=0&&r<4&&c>=0&&c<4?65535:0;
  }));
  const k=4*dy+dx;
  return ['0x'+mask.toString(16)+' PUSHINT',Math.abs(k)*16+(k>0?' LSHIFT#':' RSHIFT#')];
}
function move(dir,n) {
  const [mask,op]=boundary(dir);
  return mask+' '+work(n,roll(n)+' OVER AND '+op+' SWAP')+' DROP';
}
// Only phases on a grid boundary enter this branch. Their inner lanes
// still come from the neighboring phase. The missing outer row/column
// comes from the same channel in the current phase, before the shift.
function replicate(dir,q,readLocal) {
  const [mask,op]=boundary(dir);
  const edge=pack(seq(16,i=>[i%4===0,i%4===3,i<4,i>=12][dir]?65535:0));
  // The local cell is below the channels read so far and the remaining
  // (neighbor cell, boundary flag) pairs. Each source here is one grid.
  const localDepth=(dir+1)*q+2*(3-dir);
  const lines=[localDepth+' s() PUSH',readLocal,mask,'0x'+edge.toString(16)+' PUSHINT'];
  // Neighbors, locals, results, two masks. Consume one pair at a time.
  for(let i=0;i<q;i++)
    lines.push(roll(2*q+1-i)+' s2 PUSH AND '+op+' '+roll(q+2)+' s2 PUSH AND OR 2 ROLLREV');
  return lines.join(' ')+' 2DROP';
}
const width=l=>l.shift?Math.floor(l.input/l.shift):0;
function middle(l,from=0,to=l.input,suffix='') {
  const d=l.input,q=width(l),u=d/4;
  const lines=seq(4,i=>roll(i*u)+' '+read(u));
  for(let i=from;i<to;i++) {
    // pixel_unshuffle: input index 4*j + 2*dy + dx. Pick from
    // phase-major h1, then shift on the 4x4 grid (always crosses lanes).
    const pos=d-1+i-from-((i%4)*u+(i>>2));
    const pick=pos<256?pos+' s() PUSH':pos+' PUSHINT PICK';
    const [mask,op]=i<4*q?boundary(Math.floor(i/q)):[];
    lines.push(pick+(mask?' '+mask+' AND '+op:''));
  }
  lines.push((to-from)+' PUSHINT TUPLEVAR '+rev(d)+' '+d+' PUSHINT DROPX');
  return `
fun unshuffle${suffix}(a:cell,b:cell,c:cell,d:cell):array<int> asm(d c b a)
${asm(lines)}
fun inputMID${suffix}(g:Grid):array<int> {
    return unshuffle${suffix}(${seq(4,i=>'g.mustGet('+(4+i)+')').join(',')});
}`;
}
// Build a reader for a list of [base grid key, channels] sources. The
// decoder has one source with 2x2 subphases grouped under each grid key.
function gather(l,sources,decoder=false,from=0,to=l.input,suffix='') {
  const d=l.input,q=width(l),m=l.side/4;
  const repeat=l.edge==='repeat'&&q>0;
  if(repeat)assert.equal(sources.length,1);
  const params=[],args=[],names=[],lines=[];
  const arg=(type,expr)=>{
    const name='v'+names.length;
    params.push(name+':'+type);names.push(name);args.push(expr);
  };
  const coords=['r,(c-1)&'+(m-1),'r,(c+1)&'+(m-1),'(r-1)&'+(m-1)+',c','(r+1)&'+(m-1)+',c','r,c'];
  const check=['c==0','c=='+(m-1),'r==0','r=='+(m-1)];
  for(let dir=0;dir<=4;dir++) {
    const start=Math.max(from,dir*q),end=Math.min(to,dir===4?d:(dir+1)*q);
    if(start>=end)continue;
    let base=0;
    for(const [key,n] of sources) {
      const first=Math.max(base,start),last=Math.min(base+n,end);
      if(last>first) {
        const pos=dir===4?'p':dir<2?'(p^1)':'(p^2)';
        const [r,c]=coords[dir].split(',');
        arg('cell',decoder==='flat'?'g.mustGet(('+r+')*'+m+'+('+c+'))':
          decoder?'phaseAt(g,'+m+','+coords[dir]+')':'g.mustGet('+key+'+'+pos+')');
        lines.push(roll(first-from)+' '+range(first-base,last-first));
      }
      base+=n;
    }
    assert.equal(base,d);
    if(dir<4) {
      arg('bool',check[dir]);
      const fix=repeat?replicate(dir,q,range(start,q)):move(dir,end-start);
      lines.push(roll(end-from)+' <{ '+fix+' }>CONT IF');
    }
  }
  if(repeat&&4*q===d) {
    arg('cell',decoder==='flat'?'g.mustGet(p)':decoder?'phaseAt(g,'+m+',r,c)':'g.mustGet('+sources[0][0]+'+p)');
    lines.push(roll(d)+' DROP');
  }
  return `
fun read${l.name}${suffix}(${params.join(',')}):array<int> asm(${names.reverse().join(' ')})
${asm(lines)}
    "${to-from} PUSHINT TUPLEVAR"
fun input${l.name}${suffix}(g:Grid,p:int):array<int> {
    val r=p/${m};
    val c=p&${m-1};
    return read${l.name}${suffix}(${args.join(',')});
}`;
}
// Read the direction-indexed format written by Fusion's inline packGroup.
// Up to four registers of group 0 live in the root. When q>4, the
// fourth directional chain links to the local group.
function repeatGrid(d,q) {
  const dir=i=>i===0?'CTOS '+work(Math.min(q,4),'246 LDU')+
    (q<=4?' DROP':' PLDREF '+read(q-4)):
    'CTOS '+(q<=4?i-1:i)+' PLDREFIDX '+read(q);
  const lines=[];
  for(let i=0;i<4;i++) {
    const end=(i+1)*q;
    lines.push(roll(i*q)+' '+dir(i),roll(end)+' <{ '+replicate(i,q,dir(i))+' }>CONT IF');
  }
  lines.push(roll(4*q)+' CTOS 3 PLDREFIDX '+(q<=4?'':work(Math.ceil(q/4),'CTOS PLDREF'))+
    ' '+read(d-4*q)+' '+d+' PUSHINT TUPLEVAR');
  return `
fun gatherRepeat${d}x${q}(a:cell,fa:bool,b:cell,fb:bool,c:cell,fc:bool,e:cell,fe:bool,local:cell):array<int>
    asm(local fe e fc c fb b fa a)
${asm(lines)}
`;
}
function saveGroup(d,n) {
  const ops=[d*n+' PUSHINT UNTUPLEVAR'];
  for(let i=n-1;i>=0;i--)ops.push(store(d)+' '+rev(i*d));
  ops.push('NEWC '+work(n,'STREF')+' ENDC');
  return `fun save${d}n${n}(x:array<int>):cell asm\n${asm(ops)}`;
}
// Use Fusion's direction-indexed storage for the two high-resolution
// inputs when possible. A plain chain also supports q=0 and odd widths.
function indexed(d,q) {
  return q>0&&q<=16&&4*q!==d&&d%4===0&&d<=128;
}
function decoderIO(l,count,defs,flat=false) {
  const d=l.input,q=width(l),m=l.side/4;
  if(!indexed(d,q)) {
    defs.add(saveGroup(d,count));
    defs.add(gather(l,[[0,d]],true));
    return 'save'+d+'n'+count;
  }
  const key=d+'x'+q,repeat=l.edge==='repeat';
  defs.add(repeat?repeatGrid(d,q):grid(l)); defs.add(packGroup(l,count));
  if(flat){
    assert(count===1);
    defs.add(`
fun input${l.name}(g:Grid,p:int):array<int> {
    val r=p/${m};
    val c=p&${m-1};
    return gather${repeat?'Repeat':''}${key}(
        g.mustGet(r*${m}+((c-1)&${m-1})),c==0,g.mustGet(r*${m}+((c+1)&${m-1})),c==${m-1},
        g.mustGet((p-${m})&${m*m-1}),r==0,g.mustGet((p+${m})&${m*m-1}),r==${m-1},g.mustGet(p));
}`);
    return 'save'+key+'n1';
  }
  defs.add(`
fun input${l.name}(g:Grid,p:int):array<int> {
    val r=p/${m};
    val c=p&${m-1};
    val root=g.mustGet((r>>1)*${m>>1}+(c>>1));
    val slot=2*(r&1)+(c&1);
    val x=refAt(root,slot^1);
    val y=refAt(root,slot^2);
    val x2=phaseAt(g,${m},r,(c+2*(c&1)-1)&${m-1});
    val y2=phaseAt(g,${m},(r+2*(r&1)-1)&${m-1},c);
    return gather${repeat?'Repeat':''}${key}((c&1)!=0?x:x2,c==0,(c&1)!=0?x2:x,c==${m-1},
        (r&1)!=0?y:y2,r==0,(r&1)!=0?y2:y,r==${m-1},refAt(root,slot));
}`);
  return 'save'+key+'n'+count;
}
// The eight RGB phases of a stripe share four parents in each of two
// grid rows. Keep the eight current subphases for all horizontal reads.
function stripe(l,defs,share) {
  const d=l.input,q=width(l);
  if(!share||!indexed(d,q))return `
        val row=(7-p)*8;
        val heads=raster(job.tail,${seq(8,i=>'rowParts(applyMatrix(inputRGB(job.source,row+'+i+'),mat))').join(',\n            ')});`;
  const gather='gather'+(l.edge==='repeat'?'Repeat':'')+d+'x'+q;
  defs.add(`
fun pixelPhase(left:cell,right:cell,up:cell,down:cell,here:cell,r:int,c:int,mat:cell):QuadRow {
    val x=${gather}(left,c==0,right,c==7,up,r==0,down,r==7,here);
    return rowParts(applyMatrix(x,mat));
}
fun colorStripe(g:Grid,r:int,mat:cell,tail:cell?):cell {
    val upper=((r-1)&7)>>1;
    val lower=((r+1)&7)>>1;
    val slot=2*(r&1);
    ${seq(4,i=>`val a${i}=g.mustGet(4*upper+${i});
    val b${i}=g.mustGet(4*lower+${i});
    val root${i}=slot==0?b${i}:a${i};
    val x${2*i}=refAt(root${i},slot);
    val x${2*i+1}=refAt(root${i},slot+1);`).join('\n    ')}
    return raster(tail,${seq(8,c=>{
      const vertical='slot^'+(2+c%2);
      return `pixelPhase(x${(c+7)%8},x${(c+1)%8},refAt(a${c>>1},${vertical}),refAt(b${c>>1},${vertical}),x${c},r,${c},mat)`;
    }).join(',\n        ')});
}`);
  return 'val heads=colorStripe(job.source,7-p,mat,job.tail);';
}
module.exports={middle,gather,saveGroup,decoderIO,stripe,indexed};
