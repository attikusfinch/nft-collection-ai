// Run locally in an interactive terminal. Never accept secrets in arguments or files.
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import {realpathSync} from 'node:fs';
import {createInterface} from 'node:readline/promises';
import {Writable} from 'node:stream';
import {toncenter,upload,UserError} from './upload-core.mjs';
export {toncenter,upload};
import {walletFor,loadModel,batches,PAGE} from './w5.mjs';
const require=createRequire(import.meta.url);
const {Address,fromNano}=require('@ton/core');
const {mnemonicValidate,mnemonicToPrivateKey}=require('@ton/crypto');

function check(ok,message){if(!ok)throw new UserError(message)}
async function prompt(label,hidden=false){
  check(process.stdin.isTTY && process.stdout.isTTY,'Нужен интерактивный терминал.');
  const sink=new Writable({write(_chunk,_encoding,done){done()}});
  const rl=createInterface({input:process.stdin,output:hidden?sink:process.stdout,terminal:true,historySize:0});
  const cancel=new AbortController();
  rl.once('SIGINT',()=>cancel.abort());
  process.stdout.write(label);
  try{return (await rl.question('',{signal:cancel.signal})).trim()}
  finally{rl.close();sink.destroy();if(hidden)console.log()}
}

async function main(){
  const [network,ownerText]=process.argv.slice(2);
  check(process.argv.length===4&&['testnet','mainnet'].includes(network)&&Address.isFriendly(ownerText),
    'Запуск из корня проекта — node web/upload-w5.mjs testnet <публичный адрес владельца>. Для основной сети укажи mainnet.');
  const chain=network==='testnet'?'-3':'-239';
  const parsed=Address.parseFriendly(ownerText);
  check(parsed.address.workChain===0&&(!parsed.isTestOnly||chain==='-3'),'Сеть или адрес владельца не подходят.');
  console.log('Studio Cats · '+network+' · владелец '+ownerText);
  const model=await loadModel(parsed.address,chain);
  console.log('Генератор',model.to.toString({testOnly:chain==='-3'}));
  const rpc=toncenter(chain,await prompt('Ключ TON Center, Enter без ключа (скрыто) > ',true));
  check(await rpc.state(model.to)==='active','Сначала разверни генератор в админке для этого владельца и сети.');
  const start=await rpc.count(model.to);
  if(start===457){console.log('Все 457 частей уже загружены.');return}
  console.log('В сети подтверждено '+start+'/457. Можно использовать отдельный активный W5R1 для оплаты.');
  let words=(await prompt('24 слова TON-плательщика W5, одной строкой (скрыто) > ',true)).toLowerCase().split(/\s+/);
  let key;
  try{
    check(words.length===24&&await mnemonicValidate(words),'Нужна корректная TON-фраза из 24 слов без пароля.');
    key=await mnemonicToPrivateKey(words);
  }finally{words.fill('');words=null}
  try{
    const wallet=walletFor(key.publicKey,chain);
    console.log('Плательщик W5',wallet.address.toString({bounceable:false,testOnly:chain==='-3'}));
    const funds=await rpc.wallet(wallet);
    const value=BigInt(457-start)*PAGE;
    console.log('Баланс '+fromNano(funds.balance)+' GRAM. До '+batches(model,wallet,start).length+' подписей, переводы до '+fromNano(value)+' GRAM плюс комиссии.');
    console.log('Не используй этот W5 до завершения загрузки. Проверь сеть, плательщика и адрес генератора в админке.');
    check(funds.balance>value,'Не хватает средств на оставшиеся переводы и комиссии.');
    const confirm='UPLOAD '+network.toUpperCase();
    check(await prompt('Для запуска введи '+confirm+' > ')===confirm,'Отменено.');
    await upload({model,wallet,secretKey:key.secretKey,rpc,start,seqno:funds.seqno});
    console.log('Готово. В сети подтверждено 457/457.');
  }finally{key.secretKey.fill(0)}
}
if(process.argv[1]&&import.meta.url===pathToFileURL(realpathSync(process.argv[1])).href){
  main().catch(e=>{
    console.error(e instanceof UserError?e.message:'Остановлено. Проверь адрес, сеть и подтверждения в админке.');
    process.exitCode=1;
  });
}
