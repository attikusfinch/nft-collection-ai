// The plan comes from the published build only. There are no address overrides in the URL.
export function isOwner(plan,account){
  return !!plan && ['-3','-239'].includes(plan.network) && account?.chain===plan.network &&
    /^0:[0-9a-f]{64}$/.test(plan.owner) && account.address.toLowerCase()===plan.owner;
}

export async function rpc(plan,address,method,args,key){
  if(key&&!/^[a-zA-Z0-9_.:-]{8,256}$/.test(key))throw Error('Invalid API key');
  const endpoint=(plan.network==='-3'?'https://testnet.toncenter.com':'https://toncenter.com')+'/api/v2/';
  const headers={'Content-Type':'application/json'};
  if(key)headers['X-API-Key']=key;
  const response=await fetch(endpoint+method,{method:'POST',headers,redirect:'error',credentials:'omit',
    body:JSON.stringify({address,...args}),cache:'no-store',signal:AbortSignal.timeout(15000)});
  const data=await response.json();
  if(!response.ok||!data.ok)throw Error('RPC unavailable');
  return data.result;
}
export async function active(plan,address,key){
  const state=await rpc(plan,address,'getAddressState',{},key);
  if(!['active','uninitialized'].includes(state))throw Error('Unexpected account state');
  return state==='active';
}
export function withdrawable(kind,balance){
  if(!['collection','generator'].includes(kind)||typeof balance!=='bigint'||balance<0n)
    throw Error('Invalid withdrawal');
  const reserve=kind==='collection'?500000000n:1000000000n;
  return balance>reserve?balance-reserve:0n;
}
export async function readBalance(plan,kind,key){
  if(!['collection','generator'].includes(kind))throw Error('Invalid target');
  const value=await rpc(plan,plan[kind].address,'getAddressBalance',{},key);
  if(typeof value!=='string'||!/^\d+$/.test(value))throw Error('Invalid balance');
  return BigInt(value);
}
export async function withdrawal(plan,account,kind,balance,query){
  if(!isOwner(plan,account)||!withdrawable(kind,balance))throw Error('Withdrawal unavailable');
  const {withdrawalBody}=await import('./admin-data/init.mjs?v=withdraw');
  return {from:plan.owner,network:plan.network,validUntil:Math.floor(Date.now()/1000)+300,
    messages:[{address:plan[kind].address,amount:'20000000',payload:withdrawalBody(query)}]};
}
export async function profileStack(plan,key){
  const data=await rpc(plan,plan.collection.address,'runGetMethod',{method:'get_collection_profile',stack:[]},key);
  if(data.exit_code!==0||data.stack?.length!==2)throw Error('Profile unavailable');
  return data.stack;
}
export function editRequest(plan,account,payload){
  if(!isOwner(plan,account)||plan.collection.address===plan.previous?.address)
    throw Error('Profile unavailable');
  return {from:plan.owner,network:plan.network,validUntil:Math.floor(Date.now()/1000)+300,
    messages:[{address:plan.collection.address,amount:'20000000',payload}]};
}
export async function contractStatus(plan,kind,key){
  const address=plan[kind].address;
  const state=await rpc(plan,address,'getAddressState',{},key);
  if(state==='uninitialized')return null;
  if(state!=='active')throw Error('Unexpected account state');
  if(!key)await new Promise(resolve=>setTimeout(resolve,1200));
  const result=await rpc(plan,address,'runGetMethod',{method:kind==='generator'?'get_upload_count':'get_mint_price',stack:[]},key);
  const [type,value]=result.stack[0];
  if(result.exit_code!==0||type!=='num'||!/^0x[\da-f]+$/i.test(value))throw Error('Getter failed');
  const n=Number(value);
  if(kind==='generator'?n>plan.count:n!==10000000000)throw Error('Unexpected contract');
  return n;
}

export async function weights(plan){
  const response=await fetch('./admin-data/weights.boc');
  const bytes=new Uint8Array(await response.arrayBuffer());
  const hash=new Uint8Array(await crypto.subtle.digest('SHA-256',bytes));
  if(!response.ok||Array.from(hash,b=>b.toString(16).padStart(2,'0')).join('')!==plan.sha256
      ||plan.offsets.length!==plan.count+1||plan.offsets[0]!==0||plan.offsets.at(-1)!==bytes.length)
    throw Error('Invalid model file');
  return bytes;
}
export function base64(bytes){
  let raw='';
  for(let i=0;i<bytes.length;i+=8192)raw+=String.fromCharCode(...bytes.subarray(i,i+8192));
  return btoa(raw);
}
// Reserve space for the wallet envelope and any wallet StateInit.
export function manualCount(plan,start,limit){
  let n=0;
  while(n<limit&&start+n<plan.count&&plan.offsets[start+n+1]-plan.offsets[start]<=62000)n++;
  return n;
}
export function request(plan,account,kind,state,bytes,batch=1){
  if(!isOwner(plan,account)||!['collection','generator'].includes(kind)||plan.count!==457)
    throw Error('Unavailable');
  const {address,stateInit}=plan[kind];
  const tx={from:plan.owner,network:plan.network,validUntil:Math.floor(Date.now()/1000)+300,messages:[]};
  if(state===null){
    tx.messages.push({address,stateInit,amount:kind==='collection'?'700000000':'1000000000'});
  }else{
    if(kind!=='generator'||!Number.isInteger(state)||state<0||state>=plan.count||![1,2,3,4].includes(batch))
      throw Error('Invalid upload');
    const count=manualCount(plan,state,batch);
    if(!count)throw Error('Use a two-message upload for this page');
    for(let i=state;i<state+count;i++){
      const page=bytes.subarray(plan.offsets[i],plan.offsets[i+1]);
      if(!page.length)throw Error('Empty model page');
      tx.messages.push({address,amount:'85000000',payload:base64(page)});
    }
  }
  return tx;
}
