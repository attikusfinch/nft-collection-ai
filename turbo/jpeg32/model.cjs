// One bank of polynomial coefficients serves 60 poses. Page 120 holds
// all 16 compiled banks, so the deployment pays for each exactly once.
// The only input to the code generator is the pinned SC32 weight file.
const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path');
const {createHash}=require('node:crypto'),{inflateSync}=require('node:zlib');
const {beginCell,Cell}=require('@ton/core');
const {tree}=require('../model.cjs');
const {Code}=require('../asm.cjs');
const {repeat,banks}=require('../weights.cjs');
const {parse,decode}=require('./infer.cjs');
const raw=inflateSync(fs.readFileSync(path.join(__dirname,'jpeg32.bin')),{maxOutputLength:8000000});
assert.equal(createHash('sha256').update(raw).digest('hex'),require('../fixtures.json').jpeg32Model);
const model=parse(raw),table=banks[0].bytes.subarray(0,256);
const oracle=(theme,seed)=>Buffer.from(decode(model,table,theme,seed));
const page=(o,seed)=>2*((o+37*((seed>>>15)&7))%60)+(seed>>>18);

function pack(n,width,read){
  let v=0n;
  for(let i=0;i<n;i++)v=(v<<BigInt(width))+BigInt(read(i));
  return v;
}

// On entry the seven signed inputs are on the stack. Leave ten 16-lane
// words above them. Even and odd DC values are projected separately.
// A whole packed word represents a signed integer, not a list of unsigned
// slices. Carries cancel algebraically when the zero point is added.
function compileBank(index){
  const a=new Code(),offset=pack(16,16,()=>32896);
  const weight=(m,x,k)=>model.basis[((5*index+m)*32+x)*7+k];
  for(let x=0;x<32;x++){
    for(let i=0;i<10;i++){
      const w=repeat(7,j=>i<8?weight(0,x,j)+i*weight(1,x,j)+i*(i-1)/2*weight(2,x,j):weight(i-5,x,j));
      assert(w.reduce((s,v)=>s+Math.abs(v),0)<=1015,'16-bit projection margin');
    }
    for(const m of [1,2]){
      const norm=repeat(7,j=>Math.abs(weight(m,x,j))).reduce((s,v)=>s+v,0);
      assert(norm<=(m===1?300:64),'Derivative margin');
    }
  }
  for(let i=0;i<10;i++){
    let sum=false;
    for(let j=0;j<7;j++){
      const w=pack(16,16,x=>weight(i>>1,2*x+(i&1),6-j));
      if(!w)continue;
      a.push(i+j+Number(sum)).int(w).op('mul');
      if(sum)a.op('add');
      sum=true;
    }
    if(!sum)a.int(0);
    if(i<2||i>=6)a.int(offset).op('add');
  }
  return a.finish();
}

function pose(p){
  const {base,masks,ends,adjust}=model;
  let node=Cell.EMPTY;
  for(let i=11;i>=0;i--){
    const bias=pack(32,8,j=>base[p*384+i*32+j]);
    const b=beginCell().storeInt(bias,257);
    for(let k=0;k<3;k++){
      const shift=k+Number(i<8);
      const word=pack(32,8,j=>{
        const v=masks[(3*p+k)*384+i*32+j];
        assert(v<=(255>>shift));
        return v;
      });
      b.storeUint(word,256-shift);
    }
    assert.equal(b.bits,i<8?1019:1022);
    node=b.storeRef(node).endCell();
  }
  const ac=ends[p];
  assert(ac[0]===255&&ac[1]===218&&ac.at(-1)===217);
  let suffix;
  for(let end=ac.length;end>0;end-=127){
    const b=beginCell().storeBuffer(ac.subarray(Math.max(0,end-127),end));
    if(suffix)b.storeRef(suffix);
    suffix=b.endCell();
  }
  const b=beginCell();
  for(const n of adjust.subarray(12*p,12*p+12))b.storeInt(n,8);
  return b.storeRef(node).storeRef(suffix).endCell();
}

function header(o,light){
  const offset=model.width*(4*o+light);
  const head=Buffer.from(model.headers.subarray(offset,offset+model.width));
  assert.equal(head.readUInt16BE(0),0xffd8);
  let h=Cell.EMPTY;
  for(let i=0;i<head.length;i+=127)
    h=beginCell().storeBuffer(head.subarray(i,i+127)).storeRef(h).endCell();
  return h;
}

function buildPages({subset}={}){
  const pages=new Array(125);
  const groups=repeat(120,()=>Array(8).fill(Cell.EMPTY));
  for(let o=0;o<60;o++){
    if(subset&&!subset.includes(o))continue;
    for(let slot=0;slot<16;slot++)groups[page(o,slot<<15)][slot&7]=pose(16*o+slot);
  }
  groups.forEach((xs,i)=>{if(xs.some(c=>c!==Cell.EMPTY))pages[i]=tree(xs);});
  pages[120]=tree(repeat(16,compileBank));
  for(let l=0;l<4;l++)pages[121+l]=tree(repeat(60,o=>header(o,l)));
  return pages;
}

// The quantile table is antisymmetric around -0.5. Mirror the high
// half with XOR. Fold the generator's first two discarded steps into
// the seven affine expressions at compile time.
function latentSource(){
  const b=beginCell();
  for(let i=0;i<128;i++){
    assert.equal(table[i]+table[255-i],63);
    b.storeUint(table[i],5);
  }
  const hex=b.endCell().bits.toString().toLowerCase();
  const terms=[];
  let a=1,offset=0;
  for(let i=0;i<9;i++){
    a=Math.imul(a,1664525)>>>0;
    offset=(Math.imul(offset,1664525)+1013904223)>>>0;
    if(i>=2)terms.push('signedValue(table,(('+a+'*state+'+offset+')>>24)&255)');
  }
  return 'fun latentInputs(seed:int):(int,int,int,int,int,int,int) {\n'+
    '    val table="'+hex+'".hexToSlice();\n    val state=seed&65535;\n    return ('+terms.join(',\n        ')+');\n}\n';
}
module.exports={buildPages,model,raw,table,oracle,page,pose,compileBank,latentSource};
