// Storage format for a fixed edition. The four grid leaves of an embedding
// contain the 8x8x32 projection. The decoder still runs in TVM on every mint.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {Address,Cell,beginCell,Dictionary,contractAddress}=require('@ton/core');
const {select,queue,themeId,repeat,banks}=require('./weights.cjs');
const {prefix,grids:loadGrids,verifyInputs}=require('./edition.cjs');
const {compile}=require('./simd.cjs');
const {compileFace,storeFace}=require('./face.cjs');
const {compileTolk}=require('./vm.cjs');
const {policy,saleData,studioFiles}=require('./collection.cjs');
const PAGES=137;
const tree=xs=>{
  assert(xs.length>0 && xs.length<=64);
  while(xs.length>1){
    const level=[];
    for(let i=0;i<xs.length;i+=4){
      const b=beginCell();
      for(const c of xs.slice(i,i+4))b.storeRef(c);
      level.push(b.endCell());
    }
    xs=level;
  }
  return xs[0];
};
function palettePage(light,palettes){
  return tree(repeat(60,o=>{
    const bytes=prefix(themeId(o),light,palettes);
    let tail=Cell.EMPTY;
    for(let i=0;i<bytes.length;i+=120)
      tail=beginCell().storeBuffer(bytes.subarray(i,i+120)).storeRef(tail).endCell();
    return tail;
  }));
}
function embedding(grid,checksum) {
  const b=beginCell().storeBuffer(checksum);
  // Interleave two neighboring scanlines in each SIMD register. A whole
  // register is 16 six-bit channels. The first two registers per pair fit
  // next to the checksum. The remaining 30 fit into three cells.
  for(let p=0;p<4;p++){
    const put=(dst,c)=>{
      for(let j=0;j<8;j++){
        dst.storeUint(grid[(16*p+j)*32+c],6);
        dst.storeUint(grid[(16*p+j+8)*32+c],6);
      }
    };
    put(b,0);put(b,1);
    let tail;
    for(let k=22;k>=2;k-=10){
      const leaf=beginCell();
      for(let j=k;j<k+10;j++)put(leaf,j);
      if(tail)leaf.storeRef(tail);
      tail=leaf.endCell();
    }
    b.storeRef(tail);
  }
  return b.endCell();
}
function pose(o,slot,cache) {
  const row=queue[o], ids=repeat(64,i=>i).filter(j=>(row[j]>>>15)===slot);
  assert.equal(ids.length,4);
  const {codes,origin}=select(themeId(o),row[ids[0]]);
  assert((origin>>>4)>=1&&(origin>>>4)<=9&&(origin&15)<=10);
  let next;
  for(let i=3;i>=0;i--){
    const id=ids[i], seed=row[id];
    const entry=cache.subarray(id*7176,(id+1)*7176);
    assert.equal(entry.length,7176);
    const emb=embedding(entry.subarray(1024,3072),entry.subarray(7168));
    const cell=beginCell().storeUint(seed,19).storeUint(origin,8).storeRef(emb);
    storeFace(cell,codes,i);
    if(next)cell.storeRef(next);
    next=cell.endCell();
  }
  return next;
}
function buildParts({cache=false,subset}={}) {
  const files=loadGrids(cache);
  const pages=new Array(520);
  // A development probe can load just the requested themes, with the same
  // keys. Production measurements and uploads use the full dictionary.
  const use=o=>!subset||subset.includes(o);
  for(let o=0;o<60;o++){
    if(!use(o))continue;
    const grids=files[o];
    for(let j=0;j<8;j++){
      pages[o*8+j]=beginCell().storeRef(pose(o,j*2,grids)).storeRef(pose(o,j*2+1,grids)).endCell();
    }
  }
  for(let k=0;k<2;k++){
    const bank=banks[k];
    for(let mode=0;mode<2;mode++)for(let g=0;g<4;g++){
      if(subset&&!subset.some(o=>Math.floor(o/15)===g))continue;
      const i=8*k+4*mode+g;
      pages[480+i]=compile(bank.modes[mode].up8[g],{certified:true}).code;
      pages[496+i]=compile(bank.modes[mode].pixel[g]).code;
    }
    pages[512+2*k]=compileFace(bank.face).code;
    pages[513+2*k]=compileFace(bank.detail).code;
  }
  for(let i=0;i<4;i++)pages[516+i]=palettePage(i);
  return pages;
}
// Fit a full upload in 137 independent W5-compatible bodies. Page keys
// remain stable even when a local probe only materializes one class.
function buildPages(options={}) {
  const parts=buildParts(options);
  const pages=[];
  for(const [start,end,stride] of [[0,480,4],[480,496,2],[496,512,4],[512,516,4],[516,520,1]]){
    for(let i=start;i<end;i+=stride){
      const xs=repeat(stride,k=>parts[i+k]);
      if(xs.some(Boolean))pages.push(tree(xs.map(c=>c||Cell.EMPTY)));
      else pages.length++;
    }
  }
  assert.equal(pages.length,PAGES);
  return pages;
}
function dictionary(pages) {
  const dict=Dictionary.empty(Dictionary.Keys.Uint(10),Dictionary.Values.Cell());
  pages.forEach((c,i)=>{if(c)dict.set(i,c);});
  return dict;
}
function state(admin,pages,expected=0n,count=PAGES) {
  return beginCell().storeUint(count,16).storeUint(expected,256)
    .storeAddress(admin).storeDict(dictionary(pages)).endCell();
}
function studioState(sale,pages,expected,count) {
  return beginCell().storeUint(count,16).storeUint(expected,256)
    .storeUint(60,6).storeUint(((1n<<63n)-1n)^(7n<<15n),63)
    .storeRef(sale).storeDict(dictionary(pages)).storeBit(0).endCell();
}
function uploadsFor(pages) {
  let hash=0n;
  const uploads=[];
  for(let i=pages.length-1;i>=0;i--){
    const body=beginCell().storeUint(0x55504c44,32).storeUint(hash,256).storeRef(pages[i]||Cell.EMPTY).endCell();
    hash=BigInt('0x'+body.hash().toString('hex'));
    uploads[i]=body;
  }
  return {hash,uploads};
}
function stats(...roots) {
  const seen=new Set();
  let bits=0,depth=0;
  function visit(c) {
    const h=c.hash().toString('hex');
    if(seen.has(h))return;
    seen.add(h);
    bits+=c.bits.length;
    for(const child of c.refs)visit(child);
  }
  for(const root of roots){visit(root);depth=Math.max(depth,root.depth());}
  return {cells:seen.size,bits,depth};
}
async function build(admin,options={}) {
  verifyInputs();
  if(!Address.isAddress(admin)||admin.workChain!==0||!admin.hash.some(Boolean))throw Error('Missing admin');
  const open=!!options.open,student=!!options.student,studio=!!options.studio;
  assert(!(open&&student),"Choose one model");
  const delta=!!options.delta,jpeg=!!options.jpeg,jpeg32=!!options.jpeg32;
  assert(!jpeg32||jpeg,'JPEG32 requires its JPEG format flag');
  const gif=!!options.gif,webp=!!options.webp,freeSeeds=!!options.freeSeeds,onRead=!!options.onRead,portable=!!options.portable;
  assert(!(onRead&&portable));
  assert(!jpeg||student&&studio&&freeSeeds&&!webp&&!gif&&!options.checksums,'Invalid JPEG profile');
  assert(!delta||webp&&student,'Delta requires a compact lossless WebP profile');
  assert(!webp||studio&&(student||open)&&freeSeeds&&!gif&&!options.checksums,'WebP needs an open or compact Studio model and dynamic seeds');
  assert(!gif||(studio&&student&&freeSeeds&&!options.checksums),'GIF requires a compact decoder with dynamic seeds');
  assert(!(onRead||portable)||(studio&&student&&(gif||webp||jpeg||options.checksums&&!freeSeeds)),'On-read requires the compact edition');
  assert(!freeSeeds||(studio&&(open||student)&&!options.checksums),'Free seeds need a dynamic studio model');
  const src=fs.readFileSync(path.join(__dirname,studio?'Studio.tolk':'Generate.tolk'),'utf8');
  const budget=policy(options);
  if(options.budget?.item!==undefined){
    const funding=options.budget.item;
    assert(studio&&typeof funding==='bigint'&&funding>=budget.item,'Insufficient item funding');
    budget.price+=funding-budget.item;
    budget.item=funding;
  }
  if(options.budget?.price!==undefined){
    assert(typeof options.budget.price==='bigint'&&options.budget.price>=budget.price);
    budget.price=options.budget.price;
  }
  const files={
    'lanes.tolk':require('./lanes.cjs'),
    'deltaHeader.tolk':fs.readFileSync(path.join(__dirname,'delta/header.tolk'),'utf8'),
    'shared.tolk':'const DELTA_HEADER = '+delta+'\nconst PACK_ROWS = '+(!student&&(!open||webp||studio&&!!options.checksums))+'\nconst HEADER_CELLS = '+(jpeg32?3:gif||jpeg?4:7)+'\n'+fs.readFileSync(path.join(__dirname,'shared.tolk'),'utf8'),
    'strategy.tolk':fs.readFileSync(path.join(__dirname,jpeg32?'jpeg32/strategy.tolk':jpeg?'jpeg/strategy.tolk':student?'student/strategy.tolk':open?'open/strategy.tolk':'edition.tolk'),'utf8')
  };
  if(student&&!jpeg)files['strategy.tolk']='const SINGLE_STEP = '+(webp||gif||studio&&!!options.checksums)+'\n'+files['strategy.tolk'];
  if(open)files['strategy.tolk']='const WEBP = '+webp+'\nconst TABLE = '+(webp||studio&&!!options.checksums)+'\n'+files['strategy.tolk'];
  if(open)files['layers.tolk']=require('./open/layers.cjs');
  if(student)for(const name of ['kernel.tolk','render.tolk','gif.tolk'])
    files[name]=fs.readFileSync(path.join(__dirname,'student',name),'utf8');
  if(student)files['kernel.tolk']='const WEBP = '+webp+'\nconst GIF = '+gif+'\nconst PACKED = '+(!delta&&!jpeg&&(onRead||portable))+'\n'+files['kernel.tolk'];
  if(jpeg32){
    files['render.tolk']=fs.readFileSync(path.join(__dirname,'jpeg32/render.tolk'),'utf8')+
      '\n'+require('./jpeg32/model.cjs').latentSource();
  }else if(jpeg){
    files['render.tolk']=fs.readFileSync(path.join(__dirname,'jpeg/render.tolk'),'utf8');
  }else if(delta){
    files['codes.tolk']=require('./delta/model.cjs').codeTables();
    files['render.tolk']=fs.readFileSync(path.join(__dirname,'delta/render.tolk'),'utf8');
  }else if(webp){
    const {rawRows}=require('./webp.cjs');
    if(student)files['kernel.tolk']=rawRows(files['kernel.tolk'],'fun rowTail(');
    if(open)files['lanes.tolk']=rawRows(files['lanes.tolk'],'fun compactBand(');
  }
  if(open||student){
    files['digest.tolk']=fs.readFileSync(path.join(__dirname,'open/digest.tolk'),'utf8');
    files['checksum.tolk']=require('./open/checksum.cjs');
  }
  if(studio)Object.assign(files,studioFiles(budget));
  const {code,fift}=await compileTolk(src,files);
  const pages=(jpeg32?require('./jpeg32/model.cjs').buildPages:jpeg?require('./jpeg/model.cjs').buildPages:delta?require('./delta/model.cjs').buildPages:student?require('./student/model.cjs').buildPages:open?require('./open/model.cjs').buildPages:buildPages)(options);
  const {hash,uploads}=uploadsFor(pages);
  const metadata={
    name:'Studio Cats',image:'https://attikusfinch.github.io/nft-collection-ai/cats/20-2.png',
    description:'Studio Cats. 128x128 kitten portraits generated by the TON Virtual Machine.',
    ...options.metadata
  };
  assert(Buffer.byteLength(metadata.name)>0&&Buffer.byteLength(metadata.name)<=96);
  assert(/^(https|ipfs):\/\/.+/.test(metadata.image)&&Buffer.byteLength(metadata.image)<=500);
  assert(Buffer.byteLength(metadata.description)<=512);
  const sale=studio?await saleData(admin,code,budget,metadata,files):null;
  const data=(xs,expected,n)=>studio?studioState(sale,xs,expected,n):state(admin,xs,expected,n);
  const init={code,data:data([],hash,0)}, ready=data(pages,0n,pages.length);
  const size=stats(ready,code);
  assert(size.cells<65536 && size.depth<512,JSON.stringify(size));
  return {address:contractAddress(0,init),metadata,subset:options.subset,init,ready,pages,uploads,size,fift,files,open,student,studio,budget,sale,freeSeeds,onRead,portable,gif,webp,delta,jpeg,jpeg32,checksums:!!options.checksums};
}
module.exports={build,studioState,buildPages,buildParts,stats,uploadsFor,dictionary,state,palettePage,embedding,PAGES,tree};
