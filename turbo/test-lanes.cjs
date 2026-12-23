const {probe}=require('./vm.cjs');
const {buildParts}=require('./model.cjs');
const {select,forward,repeat}=require('./weights.cjs');
const {scanlines}=require('./edition.cjs');
const assert=require('node:assert/strict');
const src=`import "lanes"
get fun check(emb:cell,prog:cell,p:int):cell {
    var grid:Rows=[];
    project(mutate grid,emb,p,prog);
    return beginCell().storeDict(grid.toLowLevelDict()).endCell();
}
get fun band(ref:cell,p:int,prog:cell):cell {
    val grid=createMapFromLowLevelDict<uint4,cell>(ref.beginParse().loadDict());
    return saveBand(draw(grid,p,prog));
}
get fun pack(x:cell):cell {return prepend(loadBand(x),beginCell().endCell());}
get fun packTight(x:cell):cell {return compactBand(loadBand(x),beginCell().endCell());}
get fun correct(a:cell,b:cell,c:cell,col:int,pose:cell,step:int,h:cell,d:cell):cell {
    val (u,v,w)=enhance18(loadBand(a),loadBand(b),loadBand(c),col,pose,step,h,d);
    return prepend(u,prepend(v,prepend(w,beginCell().endCell())));
}
fun onInternalMessage() {}
`;
const {beginCell,Dictionary}=require('@ton/core');
function snake(cell){
  const bytes=[];
  while(cell) {
    const s=cell.beginParse();
    bytes.push(s.loadBuffer(s.remainingBits/8));
    cell=s.remainingRefs?s.loadRef():null;
  }
  return Buffer.concat(bytes);
}
async function main() {
  const m=select(20,5490),{g16,raw,pixels}=forward(m);
  const {run}=await probe(src,{'lanes.tolk':require('./lanes.cjs')});
  const pages=buildParts({cache:true,subset:[m.o]});
  const pose=pages[m.o*8+(m.seed>>>16)].refs[m.k];
  let cur=pose;
  while(cur.beginParse().loadUint(19)!==m.seed)cur=cur.refs[1];
  const emb=cur.refs[0];
  const key=8*m.k+4*m.mode+m.g;
  const dict=Dictionary.empty(Dictionary.Keys.Uint(4),Dictionary.Values.Cell());
  for(let p=0;p<4;p++){
    const r=await run('check',[emb,pages[480+key],p]);
    console.log('up',p,r.gas);
    const rows=r.reader.readCell().beginParse().loadDict(Dictionary.Keys.Uint(4),Dictionary.Values.Cell());
    for(const [y,row] of rows) {
      dict.set(y,row);
      let s=row.beginParse();
      for(let i=0;i<16;i++) {
        const v=s.loadUintBig(246);
        for(let t=0;t<16;t++){
          const val=Number(v>>BigInt((15-t)*16)&65535n);
          assert.equal(val,g16[(y*16+t)*16+i],'row '+y+' col '+t+' channel '+i+' '+val+' vs '+g16[(y*16+t)*16+i]);
        }
        if(i%4===3)s=s.loadRef().beginParse();
      }
    }
  }
  const ref=beginCell().storeDict(dict).endCell(),bands=[];
  for(let y=0;y<16;y++){
    const r=await run('band',[ref,y,pages[496+key]]);
    const band=r.reader.readCell();
    bands.push(band);
    const p=await run('pack',[band]);
    if(!y)console.log('pixel + save',r.gas,'load + png',p.gas);
    const full=p.reader.readCell();
    const tight=await run('packTight',[band]);
    const small=tight.reader.readCell();
    assert.deepEqual(snake(full),scanlines(raw).subarray(1032*y,1032*(y+1)));
    assert.deepEqual(snake(small),snake(full));
    assert.equal(small.depth(),10);
    assert.equal(full.depth(),16);
    assert(tight.gas<p.gas);
  }
  for(let p=0;p<2;p++){
    const y=(m.origin>>>4)+3*p;
    const r=await run('correct',[bands[y],bands[y+1],bands[y+2],m.origin&15,pose,p,pages[512+2*m.k],pages[513+2*m.k]]);
    console.log('enhance + png',r.gas);
    assert.deepEqual(snake(r.reader.readCell()),scanlines(pixels).subarray(1032*y,1032*(y+3)));
  }
}
if(require.main===module)main().catch(e=>{console.error(e.stack.slice(0,1400));process.exitCode=1;});
module.exports={snake};
