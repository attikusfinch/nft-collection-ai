const assert=require('node:assert/strict');
const {beginCell,Cell}=require('@ton/core');
const {prior,noiseTable,page,verifyDomain}=require('./dense.cjs');
const {banks,queue,select,themeId,repeat}=require('../weights.cjs');
const {compile}=require('../simd.cjs');
const {compileFace,storeFace}=require('../face.cjs');
const {palettePage,tree}=require('../model.cjs');
const {grids:loadGrids}=require('../edition.cjs');
const PAGES=213;
// 60 classes, 1 LCG table, 16 * (pose, 4 project, 2 wide, up8, pixel),
// 4 face networks, 4 palettes. The generator accepts all 19-bit seeds.
function codes(o,slot,compiled) {
  const row=queue[o],ids=repeat(64,i=>i).filter(i=>(row[i]>>>15)===slot);
  const m=select(themeId(o),slot<<15);
  assert((m.origin>>>4)>=1&&(m.origin>>>4)<=9&&(m.origin&15)<=10);
  let tail;
  for(let p=3;p>=0;p--){
    const i=ids[p],seed=row[i];
    const c=beginCell().storeUint(seed,19).storeUint(m.origin,8);
    storeFace(c,m.codes,p);
    c.storeBit(!!compiled);
    if(compiled)c.storeBuffer(compiled.subarray(7176*i+7168,7176*i+7176));
    c.storeRef(p===0?prior(o,slot):Cell.EMPTY);
    if(tail)c.storeRef(tail);
    tail=c.endCell();
  }
  return tail;
}
function buildPages({subset,checksums=false,cache=false,webp=false}={}) {
  verifyDomain();
  const files=checksums?loadGrids(cache):null;
  const pages=new Array(PAGES);
  for(let o=0;o<60;o++){
    if(subset&&!subset.includes(o))continue;
    const grids=checksums?files[o]:null;
    pages[o]=tree(repeat(16,s=>codes(o,s,grids)));
  }
  pages[60]=noiseTable();
  for(let k=0;k<2;k++) {
    const bank=banks[k];
    for(let mode=0;mode<2;mode++)for(let g=0;g<4;g++){
      if(subset&&!subset.some(o=>Math.floor(o/15)===g))continue;
      const l=bank.modes[mode],i=61+9*(8*k+4*mode+g);
      pages[i]=page(l.pose[g],0,128);
      for(let j=0;j<4;j++)pages[i+1+j]=tree([
        page(l.project[g],j*256,128),page(l.project[g],j*256+128,128)
      ]);
      for(let j=0;j<2;j++)pages[i+5+j]=compile(l.up4[g],{certified:true,first:j*64,count:64}).code;
      pages[i+7]=compile(l.up8[g],{certified:true}).code;
      pages[i+8]=compile(l.pixel[g]).code;
    }
    pages[205+2*k]=compileFace(bank.face).code;
    pages[206+2*k]=compileFace(bank.detail).code;
  }
  for(let i=0;i<4;i++)pages[209+i]=webp?require('../webp.cjs').headerPage(i):palettePage(i);
  return pages;
}
module.exports={buildPages,PAGES};
