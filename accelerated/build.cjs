// Rebuild from the verified Focus artifact. Its JS, Python truth, weights and palette stay unchanged.
const fs=require("node:fs"),path=require("node:path"),assert=require("node:assert/strict");
const source=path.join(__dirname,"../focus/sandbox"), dest=path.join(__dirname,"fast");
fs.mkdirSync(dest,{recursive:true});
for (const f of fs.readdirSync(source)) {
  if (/\.(cjs|tolk|bin|boc)$/.test(f)||["keys.json","palettes.json"].includes(f))
    fs.copyFileSync(path.join(source,f),path.join(dest,f));
}
const read=name=>fs.readFileSync(path.join(dest,name),"utf8");
const save=(name,str)=>fs.writeFileSync(path.join(dest,name),str);
let g=read("Generate.tolk").replaceAll("\r","");
function change(from,to) {
  const next=g.replace(from,()=>to);
  assert(g!==next,String(from));
  g=next;
}
const dots=[4,3,1,0].map(i=>`{
    val word=s.loadUint(252);
    val u=word&mask;
    val v=(word>>6)&mask;
    a+=mulDivFloor(x${i},u,1<<240)&65535;
    b+=mulDivFloor(x${i},v,1<<240)&65535;
    c+=mulDivFloor(x${i+1},u,1<<240)&65535;
    d+=mulDivFloor(x${i+1},v,1<<240)&65535;
}`).join("\n");
const pair=fs.readFileSync(path.join(__dirname,"pair.tolk"),"utf8").replace("// DOTS",dots);
change("fun onInternalMessage",pair+"\nfun onInternalMessage");
change(/            repeat\(8\) \{\s+val k=min\(15,col\+1\);[\s\S]*?j.site=col;/,`            val next=min(15,row+1)*16;
            repeat(4) {
                val k=min(15,col+2);
                val mid=j.grid.mustGet(row*16+col+1);
                val bottom=j.grid.mustGet(next+col+1);
                val right=j.grid.mustGet(row*16+k);
                val diagonal=j.grid.mustGet(next+k);
                val (a,b)=pair(left,mid,right,below,bottom,diagonal,weights,mask);
                j.nextGrid.set(col,a);
                j.nextGrid.set(col+1,b);
                j.grid.delete(row*16+col);
                j.grid.delete(row*16+col+1);
                left=right;
                below=diagonal;
                col+=2;
            }
            j.site=col;`);
// Reuse 16 tile slices, consume them top-to-bottom. No repeated dictionary lookups.
change("var y=0;\n    repeat(8) {",`var pieces:array<slice> = [];
    var i=0;
    repeat(16) {
        pieces.push(j.nextGrid.mustGet(i).beginParse());
        i+=1;
    }
    repeat(8) {`);
change("var tile=j.nextGrid.mustGet(col).beginParse();\n                tile.skipBits(y*64);\n                var piece=tile.loadBits(64);",`var tile=pieces.get(col);
                var piece=tile.loadBits(64);
                pieces.set(tile,col);`);
change("        y+=1;","");
change(/repeat\(8\) \{\s+val v=piece.loadUint\(8\);[\s\S]*?b\+=a;\s+\}/, Array.from({length:8},(_,i)=>`val v${i}=piece.loadUint(8); crc=crcByte(lo,hi,crc,v${i}); a+=v${i}; b+=a;`).join("\n"));
// Process three patches per message instead of two.
change("repeat(2) {\n        val col=(origin", "repeat(3) {\n        val col=(origin");
save("mint.cjs",read("mint.cjs").replace("gas.length === 109","gas.length === 103"));
// The product is nonnegative. MODPOW2 extracts bits 240..255 after MULRSHIFT.
const lower=src=>src.replace(/mulDivFloor\(([^;\n]*?)\)\s*&\s*65535/g,"low16(mulDivFloor($1))");
const kernels=read("kernels.cjs")+`
module.exports='fun low16(x:int):int asm "16 MODPOW2#"\\n'+(${lower.toString()})(module.exports);
`;
save("kernels.cjs",kernels);
save("Generate.tolk",lower(g));