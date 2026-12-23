// RFC 9649 VP8L, predictor 12 after colour indexing. The seven static
// scanlines in every band are already entropy coded when uploaded. The
// TVM only needs to insert 16 new symbols into the remaining scanline.
const assert=require('node:assert/strict');
const {reverse8,header}=require('../webp.cjs');
const {repeat}=require('../weights.cjs');
const reversed=repeat(256,reverse8);

function canonical(lengths){
  const count=Array(16).fill(0),start=count.slice();
  for(const length of lengths){
    assert(Number.isInteger(length)&&length>=0&&length<=15);
    if(length)count[length]++;
  }
  for(let n=1;n<16;n++)start[n]=2*(start[n-1]+count[n-1]);
  assert.equal(start[15]+count[15],32768,'Incomplete prefix tree');
  return lengths.map(n=>n?(start[n]++).toString(2).padStart(n,'0'):null);
}

// The first four predictor residuals in the second scanline are zero.
// Every entry encodes exactly those four zeros. Combine literals and
// ordinary overlapping LZ copies from distances 1, 2 and 3 (image plane
// codes 2, 6 and 14). Choose the shortest encoding per length mod 16.
// Thus no nonstandard padding or end marker is needed anywhere in VP8L.
function alignments(codes,dist){
  const back=[dist[1],dist[4]+'1',dist[7]+'10'];
  const out=[];
  function add(count,bits){
    if(count===4){
      const i=bits.length%16;
      if(!out[i]||bits.length<out[i].length)out[i]=bits;
      return;
    }
    add(count+1,bits+codes[0]);
    for(const d of back.slice(0,count)){
      for(let n=1;n<=4-count;n++)add(count+n,bits+codes[255+n]+d);
    }
  }
  add(0,'');
  for(let i=0;i<16;i++)assert.equal(out[i].length%16,i);
  return out;
}
function bytes(bits){
  assert.equal(bits.length%8,0);
  const result=Buffer.alloc(bits.length/8);
  for(let i=0;i<result.length;i++)result[i]=reversed[parseInt(bits.slice(8*i,8*i+8),2)];
  return result;
}
function codec(raw){
  const lengths=Array.from(raw);
  assert.equal(lengths.length,259);
  assert(lengths.every(n=>n>0&&n<=14));
  assert.equal(lengths[0],2);
  assert.deepEqual(lengths.slice(256),[6,7,6]);
  const green=lengths.concat(Array(21).fill(0));
  const distance=Array(40).fill(0);
  distance[1]=1;distance[4]=distance[7]=2;
  const code=canonical(green);
  const align=alignments(code,canonical(distance));
  const text=values=>Array.from(values,x=>code[x]).join('');
  const prefix=(lut,size=0)=>header(lut,{green,distance},size);
  // Scalar reference deliberately encodes all pixels again, independent
  // of the cell layout, packed dot products and TVM assembly.
  function image(index,lut){
    assert.equal(index.length,16384);
    const values=Buffer.alloc(16384);
    for(let i=0;i<16384;i++){
      const y=i>=128,x=(i&127)!==0;
      const pred=(x?index[i-1]:0)+(y?index[i-128]:0)-(x&&y?index[i-129]:0);
      assert(pred>=0&&pred<=255);
      values[i]=index[i]-pred;
    }
    const body=Buffer.concat(repeat(16,i=>{
      const run=values.subarray(1024*i,1024*i+1024);
      assert.equal(run.readUInt32LE(128),0);
      const top=text(run.subarray(0,128));
      const rest=text(run.subarray(132));
      return bytes(top+align[(-top.length-rest.length)&15]+rest);
    }));
    return Buffer.concat([prefix(lut,body.length),body]);
  }
  return {code,align,text,prefix,image};
}
module.exports={bytes,codec};
