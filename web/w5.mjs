// Local uploader. Never included in the GitHub Pages site.
import {createRequire} from 'node:module';
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import assert from 'node:assert/strict';
import {buildPlan,splitPage} from './init.mjs';
const require=createRequire(import.meta.url);
const {WalletContractV5R1}=require('@ton/ton');
const {Address,Cell,beginCell,external,internal,storeMessage,loadStateInit,contractAddress,SendMode}=require('@ton/core');
const file=path=>readFileSync(new URL(path,import.meta.url));
export const MAX_BYTES=65535, PAGE=85000000n;
export function walletFor(publicKey,chain){
  assert(['-239','-3'].includes(chain));
  return WalletContractV5R1.create({publicKey,walletId:{networkGlobalId:Number(chain),
    context:{walletVersion:'v5r1',workchain:0,subwalletNumber:0}}});
}
export async function loadModel(owner,chain){
  const t=JSON.parse(file('../docs/admin-data/plan.json'));
  const plan=buildPlan(t,{address:owner.toRawString(),chain});
  const bytes=file('../docs/admin-data/weights.boc');
  assert.equal(createHash('sha256').update(bytes).digest('hex'),plan.sha256);
  assert.equal(t.count,457);
  assert.equal(t.offsets.length,t.count+1);
  const init=loadStateInit(Cell.fromBase64(plan.generator.stateInit).beginParse());
  const to=contractAddress(0,init);
  const joinCode=Cell.fromBase64(t.joinCode);
  let expected=init.data.beginParse().skip(16).loadBuffer(32);
  const pages=[];
  for(let i=0;i<t.count;i++){
    const page=bytes.subarray(t.offsets[i],t.offsets[i+1]);
    const [body]=Cell.fromBoc(page);
    assert(body.hash().equals(expected));
    const s=body.beginParse();
    assert.equal(s.loadUint(32),0x55504c44);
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
    sendMode:SendMode.PAY_GAS_SEPARATELY|SendMode.IGNORE_ERRORS});
  const message=external({to:wallet.address,body});
  const root=beginCell().store(storeMessage(message)).endCell();
  const boc=root.toBoc();
  assert(boc.length<=MAX_BYTES && root.depth()<512);
  return {message,boc};
}
