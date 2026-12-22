import {beginCell,storeStateInit,internal} from '@ton/core';
import {keyPairFromSeed} from '@ton/crypto';
import {walletFor,batches,signed} from './w5-core.mjs';
export {decodeModel} from './w5-core.mjs';
export {toncenter,upload,UserError} from './upload-core.mjs';

// Version 1: salt (16), IV (12), sealed 32-byte random seed and 16-byte tag.
// Only this dedicated payer is backed up. Changing owners or networks fails authentication.
const random=n=>crypto.getRandomValues(new Uint8Array(n));
const utf8=new TextEncoder();
async function cipher(plan,password,header){
  if(typeof password!=='string'||password.trim().length<12||password.length>256)throw Error('Password length');
  const bytes=utf8.encode(password);
  try{
    const base=await crypto.subtle.importKey('raw',bytes,'PBKDF2',false,['deriveKey']);
    const key=await crypto.subtle.deriveKey({name:'PBKDF2',hash:'SHA-256',iterations:600000,salt:header.slice(0,16)},
      base,{name:'AES-GCM',length:256},false,['encrypt','decrypt']);
    const additionalData=utf8.encode('Studio Cats W5 v1/'+plan.network+'/'+plan.owner);
    return {key,algorithm:{name:'AES-GCM',iv:header.slice(16,28),additionalData}};
  }finally{bytes.fill(0)}
}
export async function backup(plan,password){
  const data=random(76);
  const {key,algorithm}=await cipher(plan,password,data);
  const seed=random(32);
  try{
    data.set(new Uint8Array(await crypto.subtle.encrypt(algorithm,key,seed)),28);
    return data;
  }finally{seed.fill(0)}
}
export async function unlock(plan,password,data){
  if(data.length!==76)throw Error('Invalid W5 file');
  const {key,algorithm}=await cipher(plan,password,data);
  const seed=Buffer.from(await crypto.subtle.decrypt(algorithm,key,data.slice(28)));
  try{
    const {publicKey,secretKey}=keyPairFromSeed(seed);
    return {wallet:walletFor(publicKey,plan.network),secretKey};
  }finally{seed.fill(0)}
}

// Funding includes a fee allowance per remaining signed message plus a final safety margin.
// The allowance is not sent to the generator. The owner can recover any leftover balance.
export function budget(model,wallet,start){
  const jobs=batches(model,wallet,start);
  const transfers=jobs.flatMap(job=>job.messages).reduce((n,m)=>n+m.info.value.coins,0n);
  return {packets:jobs.length,target:jobs.length?transfers+90000000n*BigInt(jobs.length)+195000000n:0n};
}
export function funding(model,wallet,start,state){
  const amount=budget(model,wallet,start).target-state.balance;
  if(amount<=0n||amount>53000000000n||state.balance<0n)throw Error('Invalid funding amount');
  const address=wallet.address.toString({bounceable:false,testOnly:model.chain==='-3'});
  const message={address,amount:String(amount)};
  if(state.uninitialized)message.stateInit=beginCell().store(storeStateInit(wallet.init)).endCell().toBoc().toString('base64');
  return {network:model.chain,from:model.owner.toRawString(),validUntil:Math.floor(Date.now()/1000)+300,messages:[message]};
}
export function sweep(model,payer,seqno){
  // No address from the backup file, form fields or URL can become the recipient.
  const messages=[internal({to:model.owner,value:0n,bounce:false})];
  return signed(payer.wallet,payer.secretKey,{messages,sweep:true},seqno,Math.floor(Date.now()/1000)+150).boc;
}
