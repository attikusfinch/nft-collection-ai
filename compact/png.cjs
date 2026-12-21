// The byte table needs 256 entries while a TVM tuple holds at most 255.
// Compute the last constant as a separate branch.
const table=Array.from({length:256},(_,b)=>{
  let crc=b;
  for(let i=0;i<8;i++)crc=(crc>>>1)^((crc&1)?0xedb88320:0);
  return crc>>>0;
});
module.exports=function band(g){
  const fn=`
fun crcTable():array<int> asm "${table.slice(0,255).map(x=>x+' PUSHINT').join(' ')} 255 PUSHINT TUPLEVAR"
fun byteIndex(x:int):int asm "8 MODPOW2#"
@inline
fun crcStep(tab:array<int>,crc:int,v:int):int {
    val i=byteIndex(crc^v);
    return (crc>>8) ^ (i==255 ? ${table[255]} : tab.get(i));
}
`;
  const start=g.indexOf("fun writeBand("),end=g.indexOf("fun finish(");
  let code=g.slice(start,end);
  code=code.replace(/    val lo = array<int>[\s\S]*?(?=    var a=j.a;)/,
    "    val tab=crcTable();\n");
  code=code.replaceAll("crcByte(lo,hi,","crcStep(tab,");
  return g.slice(0,start)+fn+code+g.slice(end);
};