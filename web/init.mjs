import {Cell} from '@ton/core/dist/boc/Cell.js';
import {beginCell} from '@ton/core/dist/boc/Builder.js';
import {Address} from '@ton/core/dist/address/Address.js';
import {contractAddress} from '@ton/core/dist/address/contractAddress.js';
import {storeStateInit} from '@ton/core/dist/types/StateInit.js';

export function withdrawalBody(query){
  return beginCell().storeUint(0x57495448,32).storeUint(query,64).endCell().toBoc().toString('base64');
}

export function splitPage(to,wallet,body,code){
  const page=body.refs[0];
  if(page.refs.length!==2)throw Error('Invalid large page');
  const header=beginCell().storeBits(body.bits).endCell();
  const data=beginCell().storeAddress(wallet).storeAddress(to).storeBuffer(body.hash())
    .storeRef(page.refs[0]).storeRef(header).endCell();
  const init={code,data};
  const address=contractAddress(0,init);
  const tail=beginCell().storeBits(page.bits).storeRef(page.refs[1]).endCell();
  const rest=beginCell().storeRef(tail).endCell();
  return {address,init,rest};
}

export function manualPair(plan,body){
  const {address,init,rest}=splitPage(Address.parse(plan.generator.address),Address.parseRaw(plan.owner),
    Cell.fromBase64(body),Cell.fromBase64(plan.joinCode));
  const to=address.toString({testOnly:plan.network==='-3'});
  return [
    {address:to,amount:'20000000',stateInit:beginCell().store(storeStateInit(init)).endCell().toBoc().toString('base64')},
    {address:to,amount:'65000000',payload:rest.toBoc().toString('base64')}
  ];
}

export function profileBody(name,image,query){
  name=name.trim();
  image=image.trim();
  if(!name||/[\x00-\x1f\x7f]/.test(name)||new TextEncoder().encode(name).length>96)
    throw Error('Invalid name');
  if(!/^(https|ipfs):\/\/[^\s/]+(\/\S*)?$/.test(image)||new TextEncoder().encode(image).length>500)
    throw Error('Invalid image');
  const url=new URL(image);
  if(!url.hostname||url.username||url.password)throw Error('Invalid image');
  const field=text=>beginCell().storeUint(0,8).storeStringTail(text).endCell();
  return beginCell().storeUint(0x45444954,32).storeUint(query,64)
    .storeRef(field(name)).storeRef(field(image)).endCell().toBoc().toString('base64');
}
export function readProfile(stack){
  const text=([kind,value])=>{
    if(kind!=='cell')throw Error('Invalid profile field');
    const s=Cell.fromBase64(value.bytes).beginParse();
    if(s.loadUint(8)!==0)throw Error('Invalid snake prefix');
    return s.loadStringTail();
  };
  return {name:text(stack[0]),image:text(stack[1])};
}

export function buildPlan(template,account){
  if(!['-3','-239'].includes(account.chain)||!/^0:[a-f0-9]{64}$/i.test(account.address))
    throw Error('Unsupported wallet');
  const owner=Address.parseRaw(account.address);
  if(owner.hash.every(b=>!b))throw Error('Invalid wallet');
  const testOnly=account.chain==='-3';
  const cell=name=>Cell.fromBase64(template[name]);
  function deploy(code,data){
    const init={code:cell(code),data};
    return {address:contractAddress(0,init).toString({testOnly}),
      stateInit:beginCell().store(storeStateInit(init)).endCell().toBoc().toString('base64')};
  }
  const generator=deploy('generator',beginCell().storeSlice(cell('prefix').beginParse())
    .storeAddress(owner).storeBit(0).endCell());
  const collectionFor=(fixed,code='collection')=>deploy(code,beginCell().storeAddress(owner)
    .storeAddress(Address.parse(generator.address)).storeUint(0,64).storeCoins(10000000000n)
    .storeRef(cell('item')).storeRef(fixed).storeUint(0,code==='collection'?34:2).endCell());
  const fixed=cell('fixed');
  const collection=collectionFor(fixed);
  const uncapped=template.uncappedCode?collectionFor(fixed,'uncappedCode'):null;
  // Keep collections deployed before the model rename reachable by their original owner.
  const previous=template.previousMetadata?collectionFor(beginCell().storeBits(fixed.bits)
    .storeRef(cell('previousMetadata')).storeRef(fixed.refs[1]).endCell(),'previousCode'):null;
  return {owner:owner.toRawString(),network:account.chain,generator,collection,uncapped,previous,joinCode:template.joinCode,
    count:template.count,sha256:template.sha256,offsets:template.offsets};
}
