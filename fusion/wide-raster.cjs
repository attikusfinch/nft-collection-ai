// Four 32-row stripes, each a TEP-64 chunk. Build all four backwards
// during inference so completed scanlines never need to be copied.
// One 96-byte cell holds 32 RGB pixels. Maximum stripe depth is 129.
const assert=require('node:assert/strict');
const {asm}=require('./grid.cjs');
const {seq}=require('./kernel.cjs');
const {header}=require('./codec.cjs');
const {transpose16,pairColumns}=require('./transpose.cjs');
const {pairWords,reverseBytes,transpose}=require('./raster.cjs');

function finish(lines,index) {
  let made=0;
  const pick=(plane,lane,extra)=>(47-index.indexOf(plane*16+15-lane)+made+extra)+' s() PUSH';
  for(let row=3;row>=0;row--){
    for(let c=3;c>=0;c--){
      const lane=4*row+c;
      // At the start of a row link to the corresponding previous head.
      // Each stripe ends with a zero-length SnakeData tail.
      const next=c===3?(51+made)+' s() PUSH CTOS '+row+' PLDREFIDX NEWC STREF':'3 ROLL NEWC STREF';
      lines.push(pick(2,lane,0)+' '+pick(1,lane,1)+' '+pick(0,lane,2)+' '+next+
        ' 256 STU 256 STU 256 STU ENDC');
      if(c===3)made++;
    }
  }
  assert.equal(made,4);
  lines.push('NEWC STREF STREF STREF STREF ENDC 49 PUSHINT ROLLREVX 49 PUSHINT DROPX');
}
function wideRaster(options={}) {
  const tight=!!options.inPlace&&options.columns!==false;
  const lines=tight?pairColumns():pairWords(true);
  lines.push(...reverseBytes());
  const index=(options.inPlace?transpose16:transpose)(lines,tight);
  finish(lines,index);
  const vars=seq(8,i=>'a'+i);
  const signature=(t)=>vars.map(name=>name+':'+t).join(',');
  const fourRows=seq(4,i=>'    val b'+i+'=oneRow('+(i?'b'+(i-1):'heads')+','+
    vars.map(x=>x+'.get('+i+')').join(',')+');');
  return `
type Bands = map<uint4,cell>
type QuadRow = array<array<int>>
fun refAt(root:cell,i:int):cell asm "SWAP" "CTOS" "SWAP" "PLDREFVAR"
fun rowParts(x:array<int>):QuadRow asm
    "48 PUSHINT UNTUPLEVAR 12 TUPLE 36 PUSHINT ROLLREVX 12 TUPLE 24 PUSHINT ROLLREVX 12 TUPLE 12 ROLLREV 12 TUPLE 4 TUPLE"
fun oneRow(tail:cell,${signature('array<int>')}):cell asm
${asm(lines)}
fun raster(tail:cell?,${signature('QuadRow')}):cell {
    val end=beginCell().endCell();
    val heads=tail==null?beginCell().storeRef(end).storeRef(end).storeRef(end).storeRef(end).endCell():tail;
${fourRows.join('\n')}
    return b3;
}
fun finishImage(stripes:cell):cell {
    var parts:map<uint32,cell> = [];
    parts.set(0,beginCell().storeSlice("${header(128).toString('hex')}".hexToSlice())
        .storeRef(refAt(stripes,0)).endCell());
    parts.set(1,refAt(stripes,1));
    parts.set(2,refAt(stripes,2));
    parts.set(3,refAt(stripes,3));
    return beginCell().storeUint(1,8).storeDict(parts.toLowLevelDict()).endCell();
}
`;
}
module.exports={wideRaster};
