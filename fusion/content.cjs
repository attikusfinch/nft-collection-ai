// TEP-64 ContentData. The 128x128 RGB path has four independently
// readable SnakeData chunks. Only the enclosing value has a tag.
const assert=require('node:assert/strict');
const {Dictionary}=require('@ton/core');
function snake(root) {
  const parts=[];
  while(root) {
    const s=root.beginParse();
    assert(s.remainingRefs<2 && s.remainingBits%8===0);
    parts.push(s.loadBuffer(s.remainingBits/8));
    root=root.refs[0];
  }
  return Buffer.concat(parts);
}
function layout(net) {
  if(net.spectrum&&net.size===256)return net.spectrum;
  return !net.spectrum&&net.size===128;
}
function imageData(cell,chunked) {
  const s=cell.beginParse();
  assert.equal(s.loadUint(8),Number(!!chunked));
  if(!chunked)return snake(s.asCell());
  const map=s.loadDict(Dictionary.Keys.Uint(32),Dictionary.Values.Cell());
  s.endParse();
  if(Array.isArray(chunked)) {
    const {header,end,K,blocks}=require('./spectral.cjs').jpegLayout(chunked);
    assert(map.size>=2 && map.size<=K);
    const parts=Array.from({length:map.size},(_,i)=>{
      const chunk=map.get(i);
      assert(chunk && chunk.depth()<=160);
      const bytes=snake(chunk);
      const n=bytes.length-(i===0?header.length:0)-(i===map.size-1?end.length:0);
      assert(n>0&&n%(10+blocks)===0);
      return bytes;
    });
    const file=Buffer.concat(parts);
    assert.equal(file.length,header.length+K*(blocks+10)+end.length);
    return file;
  }
  assert.equal(map.size,4);
  return Buffer.concat([0,1,2,3].map(i=>{
    const chunk=map.get(i);
    assert(chunk && chunk.depth()<=129);
    const bytes=snake(chunk);
    assert.equal(bytes.length,12288+(i?0:48));
    return bytes;
  }));
}
module.exports={snake,imageData,layout};
