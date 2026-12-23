// Exercise real compiled NFT and collection methods at a 1M gas limit.
// The on-read fixture preserves the 129-key dictionary and every branch on
// the read path. Replace unvisited leaves with empty cells to avoid copying
// 6 MB for every query. Full-state calls are separately checked in mint.cjs.
const assert=require('node:assert/strict');
const {beginCell,Cell,contractAddress,toNano}=require('@ton/core');
const {createShardAccount}=require('@ton/sandbox');
const {chain,LOCAL_ADMIN}=require('./vm.cjs');
const {select,queue}=require('./weights.cjs');
const {light}=require('./edition.cjs');
const {dictionary}=require('./model.cjs');
const {preload}=require('./boundary.cjs');
const {readAt}=require('./mint.cjs');

function branch(root,indices){
  let full=root;
  for(const i of indices)full=full.refs[i];
  function trim(c,n){
    if(n===indices.length)return c;
    const b=beginCell().storeBits(c.bits);
    for(const [i,ref] of c.refs.entries())b.storeRef(i===indices[n]?trim(ref,n+1):Cell.EMPTY);
    return b.endCell();
  }
  return {full,selected:trim(root,0)};
}
function inputs(model,theme,seed,index){
  const {o,k,mode,g}=select(theme,seed);
  if(model.jpeg){
    const pos=require(model.jpeg32?'./jpeg32/model.cjs':'./jpeg/model.cjs').page(o,seed),h=121+light(seed);
    const table=model.jpeg32?branch(model.pages[120],[g,2*mode+k]):
      {selected:model.pages[120],full:model.pages[120]};
    const pose=branch(model.pages[pos],[seed>>>17&1,seed>>>15&3]);
    const header=branch(model.pages[h],[o>>4,o>>2&3,o&3]);
    if(model.portable){
      const content=beginCell().storeUint(theme,8).storeUint(seed,19).storeRef(table.full)
        .storeRef(pose.full).storeRef(header.full).endCell();
      return {content};
    }
    const pages=model.pages.map(()=>Cell.EMPTY);
    pages[pos]=pose.selected;pages[120]=table.selected;pages[h]=header.selected;
    return {content:beginCell().storeUint(index,12).storeUint(theme,8).storeUint(seed,19).endCell(),pages};
  }
  const pos=model.delta?require('./delta/model.cjs').page(o,seed):2*o+mode;
  const group=120+2*k+mode,h=125+light(seed);
  const pose=branch(model.pages[pos],[seed>>>17&1,seed>>>15&3]);
  const net=branch(model.pages[group],[g]);
  const header=branch(model.pages[h],[o>>4,o>>2&3,o&3]);
  const table=model.pages[124];
  if(model.portable){
    const b=beginCell().storeUint(theme,8).storeUint(seed,19);
    if(!model.gif&&!model.webp){
      const s=pose.full.beginParse();
      assert(s.loadBit());
      const sums=new Map();
      for(let i=0;i<4;i++)sums.set(s.loadUint(19),s.loadUintBig(64));
      assert(sums.has(seed));
      b.storeUint(sums.get(seed),64);
    }
    const content=b.storeRef(table).storeRef(pose.full).storeRef(net.full).storeRef(header.full).endCell();
    return {content};
  }
  const pages=model.pages.map(()=>Cell.EMPTY);
  pages[pos]=pose.selected;
  pages[group]=net.selected;
  pages[124]=table;
  pages[h]=header.selected;
  const content=beginCell().storeUint(index,12).storeUint(theme,8).storeUint(seed,19).endCell();
  return {content,pages};
}

async function getterTester(model){
  assert(model.portable||model.onRead);
  const bc=await chain(),empty=bc.snapshot(),addr=model.address;
  const closed=preload(model,()=>64).data;
  const code=model.sale.refs[0],balance=toNano('1');
  let n=0;
  return async(theme,seed)=>{
    // get_nft_data does not consult any external account. For portable
    // items never even load a collection into this chain.
    if(n++%32===0)await bc.loadFrom(empty);
    const {o}=select(theme,seed);
    const index=o*64+Math.max(0,queue[o].indexOf(seed));
    const init=beginCell().storeUint(index,64).storeAddress(addr).endCell();
    const item=contractAddress(0,{code,data:init});
    const {content,pages}=inputs(model,theme,seed,index);
    const data=beginCell().storeSlice(init.beginParse()).storeAddress(LOCAL_ADMIN).storeRef(content).endCell();
    await bc.setShardAccount(item,createShardAccount({address:item,code,data,balance}));
    if(model.onRead){
      const state=beginCell().storeBits(closed.bits.substring(0,341))
        .storeRef(closed.refs[0]).storeDict(dictionary(pages)).storeBit(0).endCell();
      assert(state.bits.equals(closed.bits));
      await bc.setShardAccount(addr,createShardAccount({address:addr,code:model.init.code,data:state,balance}));
    }
    const r=await readAt({addr,model,bc},index,LOCAL_ADMIN,item,model.portable);
    assert.equal(r.theme,theme);
    assert.equal(r.seed,seed);
    const gas=Math.max(r.itemGetGas,r.getGas);
    return {png:r.png,gas,peak:gas,steps:1,dynamic:0};
  };
}
module.exports={getterTester,inputs};
