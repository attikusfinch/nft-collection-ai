import {rpc} from './admin.mjs?v=edition';
export const CAP=3840;
const validMask=((1n<<63n)-1n)^(7n<<15n);
export async function readSupply(config,key=''){
  if(!['-239','-3'].includes(config?.network)||!/^[-\w]{48}$/.test(config.address))throw Error('Invalid collection');
  const result=await rpc(config,config.address,'runGetMethod',{method:'get_supply',stack:[]},key);
  if(result.exit_code!==0||result.stack?.length!==4)throw Error('No supply data');
  const [minted,ordered,cap,sold]=result.stack.map(([type,value])=>{
    if(type!=='num'||!/^0x[\da-f]{1,16}$/i.test(value))throw Error('Invalid supply number');
    return BigInt(value);
  });
  const exhausted=sold.toString(2).replaceAll('0','').length;
  if(cap!==BigInt(CAP)||minted>ordered||ordered>cap||(sold&~validMask)!==0n||
      Number(ordered)<exhausted*64||Number(ordered)>60*63+exhausted)throw Error('Inconsistent supply');
  return {minted:Number(minted),ordered:Number(ordered),sold};
}
export function unavailable(stock,scene,coat){
  if(!stock||stock.ordered>=CAP)return true;
  if(scene===-1)return remainingScenes(stock,coat).length===0;
  const mask=(coat===3?7n:1n<<BigInt(coat))<<BigInt(scene*3);
  return (stock.sold&mask)===mask;
}

function remainingScenes(stock,coat){
  const available=[];
  for(let i=0;i<=20;i++)if(i!==5&&!unavailable(stock,i,coat))available.push(i);
  return available;
}

// Prism accepts 255 for a fully random order and 128+scene for a
// random coat. Only a fixed coat without a scene needs a local draw.
export function resolveOrder(stock,scene,coat){
  if(unavailable(stock,scene,coat))throw Error('Sold out');
  if(scene!==-1||coat===3)return [scene,coat===3?-1:coat];
  const options=remainingScenes(stock,coat);
  const limit=256-256%options.length;
  let i;
  do{i=crypto.getRandomValues(new Uint8Array(1))[0]}while(i>=limit);
  return [options[i%options.length],coat];
}
