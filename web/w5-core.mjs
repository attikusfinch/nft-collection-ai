import {splitPage} from './init.mjs';
import {WalletContractV5R1} from '@ton/ton/dist/wallets/v5r1/WalletContractV5R1.js';
import {Address,Cell,beginCell,external,internal,storeMessage,loadStateInit,contractAddress,SendMode} from '@ton/core';

function assert(ok){if(!ok)throw Error('Invalid W5 upload data')}
export const MAX_BYTES=65535, PAGE=85000000n;
export function walletFor(publicKey,chain){
  assert(['-239','-3'].includes(chain));
  return WalletContractV5R1.create({publicKey,walletId:{networkGlobalId:Number(chain),
    context:{walletVersion:'v5r1',workchain:0,subwalletNumber:0}}});
}
export function decodeModel(plan,bytes){
  const chain=plan.network,owner=Address.parseRaw(plan.owner);
  assert(plan.count===457&&plan.offsets.length===458&&plan.offsets[0]===0&&plan.offsets.at(-1)===bytes.length);
  bytes=Buffer.from(bytes);
  const init=loadStateInit(Cell.fromBase64(plan.generator.stateInit).beginParse());
  const to=contractAddress(0,init);
  assert(to.equals(Address.parse(plan.generator.address)));
  const joinCode=Cell.fromBase64(plan.joinCode);
  let expected=init.data.beginParse().skip(16).loadBuffer(32);
  const pages=[];
  for(let i=0;i<plan.count;i++){
    const page=bytes.subarray(plan.offsets[i],plan.offsets[i+1]);
    const [body]=Cell.fromBoc(page);
    assert(body.hash().equals(expected));
    const s=body.beginParse();
    assert(s.loadUint(32)===0x55504c44);
    expected=s.loadBuffer(32);
    pages.push({body,size:page.length});
  }
  assert(expected.equals(Buffer.alloc(32)));
  return {to,init,joinCode,pages,chain,owner};
}
export function batches(model,wallet,start){
  assert(Number.isInteger(start)&&start>=0&&start<=model.pages.length);
  const result=[];
  let i=start;
  while(i<model.pages.length){
    const first=i;
    if(model.pages[i].size>63000){
      const {address,init,rest}=splitPage(model.to,wallet.address,model.pages[i].body,model.joinCode);
      result.push({first,end:i,join:address,messages:[internal({to:address,value:20000000n,init})]});
      result.push({first,end:++i,finish:address,messages:[internal({to:address,value:PAGE-20000000n,body:rest})]});
      continue;
    }
    const messages=[];
    let size=0;
    while(i<model.pages.length && messages.length<255 && size+model.pages[i].size+128<=64000){
      const {size:n,body}=model.pages[i++];
      size+=n+128;
      messages.push(internal({to:model.to,value:PAGE,body}));
    }
    result.push({first,end:i,messages});
  }
  return result;
}
export function signed(wallet,secretKey,batch,seqno,timeout){
  // The W5 is already deployed. Check the actual signed external message, including its envelope.
  const body=wallet.createTransfer({seqno,secretKey,timeout,messages:batch.messages,
    sendMode:(batch.sweep?SendMode.CARRY_ALL_REMAINING_BALANCE:SendMode.PAY_GAS_SEPARATELY)|SendMode.IGNORE_ERRORS});
  const message=external({to:wallet.address,body});
  const root=beginCell().store(storeMessage(message)).endCell();
  const boc=root.toBoc();
  assert(boc.length<=MAX_BYTES && root.depth()<512);
  return {message,boc};
}
