import {Cell} from '@ton/core/dist/boc/Cell.js';
import {beginCell} from '@ton/core/dist/boc/Builder.js';
import {Address} from '@ton/core/dist/address/Address.js';
import {contractAddress} from '@ton/core/dist/address/contractAddress.js';
import {storeStateInit} from '@ton/core/dist/types/StateInit.js';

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
  const collection=deploy('collection',beginCell().storeAddress(owner)
    .storeAddress(Address.parse(generator.address)).storeUint(0,64).storeCoins(10000000000n)
    .storeRef(cell('item')).storeRef(cell('fixed')).storeBit(0).storeBit(0).endCell());
  return {owner:owner.toRawString(),network:account.chain,generator,collection,
    count:template.count,sha256:template.sha256,offsets:template.offsets};
}
