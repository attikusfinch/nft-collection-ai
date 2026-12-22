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
  const mask=(coat===3?7n:1n<<BigInt(coat))<<BigInt(scene*3);
  return (stock.sold&mask)===mask;
}
