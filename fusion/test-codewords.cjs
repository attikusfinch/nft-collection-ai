// Exercise each coefficient in each byte lane of the TVM scan writer.
// Include every possible pair of neighboring DC values, and changes
// across word boundaries. The oracle uses scalar JPEG categories.
const assert=require('node:assert/strict');
const {Cell}=require('@ton/core');
const {codecMath}=require('./spectral-raster.cjs');
const {scanWriter}=require('./scan-writer.cjs');
const {magnitudeByte}=require('./spectral.cjs');
const {snake}=require('./content.cjs');
const {probe}=require('../turbo/vm.cjs');

const marker=Buffer.from('ffda0008010100000000','hex');
const val=buf=>BigInt('0x'+buf.toString('hex'));
const bytes=x=>Buffer.from(x.toString(16).padStart(64,'0'),'hex');
async function check(size) {
  const names=Array.from({length:size},(_,i)=>'a'+i);
  const params=names.map(k=>k+':int').join(',');
  const code=codecMath()+scanWriter(size)+`
get fun one(u:int):int{return coded(u);}
get fun frame(mode:int,last:int,tail:cell,${params}):cell {
    var previous=last;
    if(mode==2){
        ${names.map(k=>k+'=differ('+k+',mutate previous);').join('\n        ')}
    }
    return writeScan((${names.join(',')}),${val(marker)},mode==1?64*ONES:0,tail);
}
fun onInternalMessage(){}
`;
  const {run}=await probe(code);
  for(const mode of [0,1,2]) {
    const chunk=32*size;
    const total=[255*32,128*32,128*128*2][mode];
    let previous=64;
    for(let offset=0;offset<total;offset+=chunk){
      const start=previous;
      const input=Buffer.alloc(chunk),ref=Buffer.alloc(chunk);
      for(let i=0;i<chunk;i++){
        const j=offset+i,lane=j%32;
        if(mode===2){
          // An even byte selects the predictor of the following odd
          // one. Other transitions are checked as well.
          const pair=j>>1;
          input[i]=(j&1)?pair&127:(pair>>7)&127;
          ref[i]=magnitudeByte(input[i]-previous);
          previous=input[i];
        } else {
          // Different phases force simultaneous positive, negative,
          // zero and maximal magnitudes across lane boundaries.
          const u=((j>>5)+lane*127)%(mode===0?255:128);
          input[i]=u+(mode===0?1:0);
          ref[i]=magnitudeByte(input[i]-(mode===0?128:64));
        }
      }
      const words=names.map((_,j)=>val(input.subarray(j*32,j*32+32)));
      if(mode===0 && size===8){
        for(let j=0;j<size;j++){
          const got=bytes((await run('one',[words[j]])).reader.readBigNumber());
          assert.deepEqual(got,ref.subarray(j*32,j*32+32));
        }
      }
      const {reader}=await run('frame',[mode,start,Cell.EMPTY,...words]);
      assert.deepEqual(snake(reader.readCell()),Buffer.concat([marker,ref]));
    }
  }
  console.log(size,'words per scan, 255 DC differences and 128 AC values per lane, 16384 DC pairs verified');
}
async function bounded(size) {
  const modes=['dc','ac','ac15','ac3','ac1'];
  const ids=Array.from({length:size},(_,i)=>'v'+i);
  const decl=modes.map((mode,i)=>scanWriter(size,undefined,mode)+'\n'+
    'get fun part'+i+'(tail:cell,'+ids.map(v=>v+':int').join(',')+'):cell{\n'+
    '    return writeScan'+mode+'(('+ids.join(',')+'),'+val(marker)+',tail);\n}').join('\n');
  const {run}=await probe(decl+'\nfun onInternalMessage(){}');
  for(const [i,mode] of modes.entries()){
    const top=[127,63,15,3,1][i],base=i?64:128;
    const low=mode==='ac'?-64:-top;
    const span=top-low+1;
    for(let frame=0;frame*size<span;frame++){
      const values=Array.from({length:size*32},(_,j)=>
        (Math.floor(j/32)+size*frame+127*(j%32))%span+low);
      const words=ids.map((_,j)=>val(Buffer.from(values.slice(j*32,j*32+32).map(v=>base+v))));
      const {reader}=await run('part'+i,[Cell.EMPTY,...words]);
      assert.deepEqual(snake(reader.readCell()),Buffer.concat([marker,Buffer.from(values.map(magnitudeByte))]));
    }
  }
  console.log(size,'words per scan, all bounded DC and AC amplitudes in every byte lane');
}
async function test() {for(const size of [8,32]){await check(size);await bounded(size);}}
if(require.main===module)test().catch(e=>{console.error(e.stack.slice(0,1600));process.exitCode=1;});
module.exports={test};
