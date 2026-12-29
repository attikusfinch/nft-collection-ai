// Testnet client for the Diffusion collection. There is no mainnet path:
// every request, address and API endpoint below is bound to network -3.
import {Cell} from '@ton/core/dist/boc/Cell.js';
import {beginCell} from '@ton/core/dist/boc/Builder.js';
import {Address} from '@ton/core/dist/address/Address.js';
import {contractAddress} from '@ton/core/dist/address/contractAddress.js';
import {storeStateInit} from '@ton/core/dist/types/StateInit.js';
import {external} from '@ton/core/dist/types/_helpers.js';
import {storeMessage} from '@ton/core/dist/types/Message.js';
import {Dictionary} from '@ton/core/dist/dict/Dictionary.js';

export const NETWORK='-3',API='https://testnet.toncenter.com/api/v2/';
export const DEPLOY=7500000000n,SLACK=100000000n,RETRY_AFTER=1200;
export const words=[['white','black','ginger','silver'],
  ['bare','crown','glasses','wizard','cowboy','chef','headphones','pirate','santa','wreath','tophat','beanie'],
  ['space','beach','roses','library','snow','sunflowers','pumpkins','neon'],
  ['front','left','right','tilted','up'],
  ['none','scarf','bowtie','bell','pearls','bandana','lei','heart'],
  ['illustration','photo']];
const b64=cell=>cell.toBoc().toString('base64');
const friendly=(address,bounceable=true)=>address.toString({testOnly:true,bounceable});
export function parseAddress(text){
  const info=Address.parseFriendly(text);
  if(!info.isTestOnly||info.address.workChain!==0)throw Error('Testnet address expected');
  return info.address;
}
export function ownerOf(account){
  if(account?.chain!==NETWORK)throw Error('Testnet wallet expected');
  const owner=Address.parseRaw(account.address);
  if(owner.workChain!==0||owner.hash.every(b=>!b))throw Error('Invalid wallet');
  return owner;
}
// Only the owner address in the first config cell depends on the wallet.
export function initFor(template,owner){
  const data=Cell.fromBase64(template.data),cfg=data.refs[0];
  const config=beginCell().storeAddress(owner);
  for(const ref of cfg.refs)config.storeRef(ref);
  const root=beginCell().storeBits(data.bits).storeRef(config.endCell());
  for(const ref of data.refs.slice(1))root.storeRef(ref);
  return {code:Cell.fromBase64(template.code),data:root.endCell()};
}
export const collectionFor=(template,owner)=>contractAddress(0,initFor(template,owner));
function request(account,message){
  return {network:NETWORK,from:ownerOf(account).toRawString(),
    validUntil:Math.floor(Date.now()/1000)+300,messages:[message]};
}
// The full StateInit is about 62 kB. A small launcher commits to its hash,
// so the wallet signs a light transfer and the page delivers the rest.
const stateInit=init=>beginCell().store(storeStateInit(init)).endCell();
export function launcherFor(template,owner){
  const payload=stateInit(initFor(template,owner));
  const data=beginCell().storeBuffer(payload.hash()).storeCoins(DEPLOY-100000000n).endCell();
  const init={code:Cell.fromBase64(template.launcher),data};
  return {init,address:contractAddress(0,init),payload};
}
export function deployment(template,account){
  const {init,address}=launcherFor(template,ownerOf(account));
  return request(account,{address:friendly(address,false),amount:String(DEPLOY),stateInit:b64(stateInit(init))});
}
export function launchBoc(template,owner){
  const {address,payload}=launcherFor(template,owner);
  return b64(beginCell().store(storeMessage(external({to:address,body:beginCell().storeRef(payload).endCell()}))).endCell());
}
export function promptFor(traits){
  if(traits.length!==6)throw Error('Invalid traits');
  return traits.map((v,i)=>{
    if(v===-1)return '';
    if(!words[i][v])throw Error('Invalid traits');
    return words[i][v];
  }).filter(Boolean).join(' ');
}
const query=()=>crypto.getRandomValues(new BigUint64Array(1))[0];
export function mintRequest(account,collection,price,traits){
  if(typeof price!=='bigint'||price<=0n||price>5000000000n)throw Error('Unexpected price');
  const body=beginCell().storeUint(0x4d494e54,32).storeUint(query(),64).storeCoins(price)
    .storeRef(beginCell().storeStringTail(promptFor(traits)).endCell()).endCell();
  return request(account,{address:friendly(collection),amount:String(price+SLACK),payload:b64(body)});
}
export function retryRequest(account,collection,index,seed,charge){
  if(charge<=0n||charge>5000000000n)throw Error('Unexpected price');
  const body=beginCell().storeUint(0x52455452,32).storeUint(seed,64).storeUint(index,12).storeCoins(charge+SLACK).endCell();
  return request(account,{address:friendly(collection),amount:String(charge+SLACK),payload:b64(body)});
}
export function uploadBoc(collection,page){
  return b64(beginCell().store(storeMessage(external({to:collection,body:Cell.fromBoc(Buffer.from(page))[0]}))).endCell());
}

const pause=ms=>new Promise(resolve=>setTimeout(resolve,ms));
export function toncenter({key=()=>'',http=(...a)=>fetch(...a),gap=1250}={}){
  let queue=Promise.resolve(),next=0;
  async function call(method,params){
    const token=key().trim();
    if(token&&!/^[\w.:-]{8,256}$/.test(token))throw Error('Invalid API key');
    await pause(Math.max(0,next-Date.now()));
    next=Date.now()+(token?Math.min(gap,150):gap);
    const headers={'Content-Type':'application/json'};
    if(token)headers['X-API-Key']=token;
    const response=await http(API+method,{method:'POST',headers,credentials:'omit',cache:'no-store',redirect:'error',
      body:JSON.stringify(params),signal:AbortSignal.timeout(25000)});
    const data=await response.json();
    if(!response.ok||!data.ok)throw Error(String(data.error??response.status));
    return data.result;
  }
  // One request at a time keeps the page inside the public API limit.
  const send=(method,params)=>{const job=queue.then(()=>call(method,params));queue=job.catch(()=>{});return job;};
  async function read(method,params){
    for(let attempt=0;;attempt++){
      try{return await send(method,params);}catch(e){if(attempt>=3)throw e;await pause(gap*(attempt+1));}
    }
  }
  async function get(address,method,args=[]){
    const r=await read('runGetMethod',{address:friendly(address),method,stack:args.map(v=>['num','0x'+BigInt(v).toString(16)])});
    if(r.exit_code!==0){const e=Error(method+' exit '+r.exit_code);e.exit=r.exit_code;throw e;}
    return r.stack.map(([type,value])=>{
      if(type==='num')return value.startsWith('-')?-BigInt(value.slice(1)):BigInt(value);
      if(typeof value?.bytes!=='string')throw Error('Unexpected getter answer');
      return Cell.fromBase64(value.bytes);
    });
  }
  return {
    state:address=>read('getAddressState',{address:friendly(address)}),
    count:async at=>Number((await get(at,'get_upload_count'))[0]),
    price:async at=>(await get(at,'get_mint_price'))[0],
    supply:async at=>{
      const [minted,next,cap,active]=(await get(at,'get_supply')).map(Number);
      if(!(minted>=0&&minted<=next&&next<=cap&&cap===3840&&active<=8))throw Error('Unexpected supply');
      return {minted,next,cap,active};
    },
    pending:async(at,i)=>(await get(at,'is_pending',[i]))[0]!==0n,
    order:async(at,i)=>{
      const [buyer,,seed,updated,,segment]=await get(at,'get_order',[i]);
      return {buyer:buyer.beginParse().loadAddress(),seed,updated:Number(updated),segment:Number(segment)};
    },
    retryPrice:async(at,i)=>(await get(at,'get_retry_price',[i]))[0],
    nft:async(at,i)=>{
      const to=(await get(at,'get_nft_address_by_index',[i]))[0].beginParse().loadAddress();
      if(await read('getAddressState',{address:friendly(to)})!=='active')return null;
      const [ready,index,parent,owner,content]=await get(to,'get_nft_data');
      if(ready===0n)return null;
      if(Number(index)!==i||!parent.beginParse().loadAddress().equals(at))throw Error('Unexpected NFT');
      return {address:friendly(to),owner:owner.beginParse().loadAddress(),index:i,...await readContent(content)};
    },
    send:boc=>send('sendBoc',{boc})
  };
}

function snake(cell){
  const parts=[];
  for(;cell;cell=cell.refs[0]){
    const s=cell.beginParse();
    parts.push(s.loadBuffer(s.remainingBits/8));
  }
  return Buffer.concat(parts);
}
const hash=async name=>BigInt('0x'+Buffer.from(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(name))).toString('hex'));
export async function readContent(content){
  const s=content.beginParse();
  if(s.loadUint(8)!==0)throw Error('Unexpected metadata');
  const fields=s.loadDict(Dictionary.Keys.BigUint(256),Dictionary.Values.Cell());
  const attributes=JSON.parse(snake(fields.get(await hash('attributes'))).subarray(1).toString());
  const image=fields.get(await hash('image_data')).beginParse();
  if(image.loadUint(8)!==1)throw Error('Unexpected image');
  const chunks=image.loadDict(Dictionary.Keys.Uint(32),Dictionary.Values.Cell());
  const webp=Buffer.concat(Array.from({length:chunks.size},(_,i)=>snake(chunks.get(i))));
  return {attributes,webp:new Uint8Array(webp),seed:BigInt(attributes.find(a=>a.trait_type==='Seed').value)};
}

// Pages go in strictly by number. The contract rejects a wrong or repeated
// page before paying for it, so resending after a lost answer is harmless.
export async function upload({rpc,collection,template,pages,progress=()=>{},stopped=()=>false,wait=1500,patience=60}){
  let count=await rpc.count(collection);
  progress(count);
  while(count<template.count){
    if(stopped())return false;
    let error;
    try{await rpc.send(uploadBoc(collection,pages.subarray(template.offsets[count],template.offsets[count+1])));}
    catch(e){error=e;}
    let now=count;
    for(let i=0;i<patience&&now===count;i++){
      if(stopped())return false;
      await pause(wait);
      now=await rpc.count(collection);
      if(error&&i>=3)break;
    }
    if(now===count){
      if(!error)error=Error('Page '+count+' was not confirmed');
      error.page=count;throw error;
    }
    count=now;progress(count);
  }
  return true;
}
export async function checkPages(template,pages){
  const digest=Buffer.from(await crypto.subtle.digest('SHA-256',pages)).toString('hex');
  if(digest!==template.sha256||template.offsets.length!==template.count+1||template.offsets.at(-1)!==pages.length)
    throw Error('Damaged model file');
  return pages;
}
