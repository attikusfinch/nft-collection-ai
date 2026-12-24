import {createRequire} from 'node:module';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {order,enabled,transaction,deployment} from '../docs/mint.mjs';
const require=createRequire(import.meta.url);
const {beginCell,Address}=require('@ton/core');
const path=new URL('../docs/',import.meta.url);
const examples=JSON.parse(readFileSync(new URL('cats/seeds.json',path)));
const manifest=JSON.parse(readFileSync(new URL('tonconnect-manifest.json',path)));
assert.equal(manifest.url,'https://attikusfinch.github.io/nft-collection-ai/');
const origin='https://preview.example', address=new Address(0,Buffer.alloc(32,1));
const config={origin,address:address.toString({testOnly:true}),network:'-3'};
const account={address:address.toRawString(),chain:'-3'};
assert.equal(enabled(deployment,origin),false);
assert.equal(enabled({...config,origin:'https://attikusfinch.github.io'},'https://attikusfinch.github.io'),false);
assert.throws(()=>transaction(null,origin,account,6,1));
assert.throws(()=>transaction(config,origin,{...account,chain:'-239'},6,1));
assert.throws(()=>transaction(config,origin,account,5,1));
assert.throws(()=>transaction(config,origin,account,1,3));
const query=new Uint8Array([1,2,3,4,5,6,7,8]);
const random=beginCell().storeUint(0x4d494e54,32).storeBuffer(Buffer.from(query)).storeUint(255,8).endCell();
assert.equal(order(-1,-1,query),random.toBoc({idx:false,crc32:false}).toString('base64'));
assert.throws(()=>order(-1,1,query));
assert.throws(()=>order(-2,-1,query));
let n=1;
for(let scene=0;scene<=20;scene++){
 if(scene===5) continue;
 for(let coat=-1;coat<3;coat++) {
  const code=coat===-1?128+scene:scene*3+coat;
  const expected=beginCell().storeUint(0x4d494e54,32).storeBuffer(Buffer.from(query)).storeUint(code,8).endCell();
  assert.equal(order(scene,coat,query),expected.toBoc({idx:false,crc32:false}).toString('base64'));
  const tx=transaction(config,origin,account,scene,coat);
  assert.equal(tx.messages.length,1);
  assert.equal(tx.messages[0].amount,'10000000000');
  assert.equal(tx.messages[0].address,config.address);
  if(coat>=0){
   assert.equal(examples[code].length,4);
   for(let j=0;j<4;j++){
    const raw=readFileSync(new URL('cats/'+code+'-'+j+'.png',path));
    assert.equal(raw.readUInt32BE(16),128);assert.equal(raw.readUInt32BE(20),128);
   }
  }
  n++;
 }
}
console.log(n,'mint options and 240 images OK. Public checkout off.');
