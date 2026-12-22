// Run locally in an interactive terminal. Never accept secrets in arguments or files.
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import {realpathSync} from 'node:fs';
import {createInterface} from 'node:readline/promises';
import {Writable} from 'node:stream';
import {setTimeout as pause} from 'node:timers/promises';
import {walletFor,loadModel,batches,signed,PAGE} from './w5.mjs';
const require=createRequire(import.meta.url);
const {Address,Cell,fromNano}=require('@ton/core');
const {mnemonicValidate,mnemonicToPrivateKey}=require('@ton/crypto');

class UserError extends Error {}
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

export function toncenter(chain,key='',http=fetch){
  check(['-3','-239'].includes(chain),'Неизвестная сеть.');
  check(!key||/^[a-zA-Z0-9_.:-]{8,256}$/.test(key),'Неверный формат ключа TON Center.');
  const base=chain==='-3'?'https://testnet.toncenter.com/api/v2/':'https://toncenter.com/api/v2/';
  const headers={'Content-Type':'application/json'};
  if(key)headers['X-API-Key']=key;
  let next=0;
  async function rpc(method,params){
    const write=method==='sendBoc';
    for(let attempt=0;attempt<(write?1:4);attempt++){
      await pause(Math.max(0,next-Date.now()));
      next=Date.now()+(key?300:1250);
      let response;
      try{
        response=await http(base+method,{method:'POST',headers,redirect:'error',
          body:JSON.stringify(params),signal:AbortSignal.timeout(20000)});
        if([401,403].includes(response.status))throw new UserError('TON Center отклонил ключ.');
        const data=await response.json();
        if(response.ok && data.ok)return data.result;
      }catch(e){if(e instanceof UserError)throw e}
      if(!write)await pause(1500*(attempt+1));
    }
    throw new UserError(write?'Нет подтверждения отправки. Проверь кошелёк и прогресс перед повторным запуском.':'Не удалось прочитать состояние в TON Center.');
  }
  const friendly=address=>address.toString({testOnly:chain==='-3'});
  return {
    state:address=>rpc('getAddressState',{address:friendly(address)}),
    async wallet(w){
      const info=await rpc('getAddressInformation',{address:friendly(w.address)});
      check(info.state==='active','W5 не активен. Проверь сеть и адрес, активируй кошелёк до запуска.');
      check(Cell.fromBase64(info.code).equals(w.init.code),'Код кошелька отличается от W5R1.');
      const data=Cell.fromBase64(info.data).beginParse();
      check(data.loadBit(),'В W5 отключены подписи ключом.');
      const seqno=data.loadUint(32);
      check(data.loadUint(32)===w.init.data.beginParse().skip(33).loadUint(32)
        && data.loadBuffer(32).equals(w.publicKey),'Данные кошелька не совпали.');
      return {seqno,balance:BigInt(info.balance)};
    },
    async count(address){
      const r=await rpc('runGetMethod',{address:friendly(address),method:'get_upload_count',stack:[]});
      const [type,value]=r.stack?.[0]??[];
      const n=Number(value);
      check(r.exit_code===0&&type==='num'&&Number.isInteger(n)&&n>=0&&n<=457,'Не удалось проверить генератор.');
      return n;
    },
    send:boc=>rpc('sendBoc',{boc:boc.toString('base64')})
  };
}

// Each signed request is submitted once. Advance only after both accounts confirm it.
export async function upload({model,wallet,secretKey,rpc,start,seqno,delay=pause,log=console.log}){
  const jobs=batches(model,wallet,start);
  for(const [i,job] of jobs.entries()){
    if(job.join && await rpc.state(job.join)==='active'){
      log('Первая половина уже доставлена, продолжаю.');
      continue;
    }
    if(job.finish)check(await rpc.state(job.finish)==='active','Нет первой части большой страницы.');
    check(await rpc.count(model.to)===job.first,'Прогресс изменился. Сверь его и перезапусти загрузчик.');
    const current=await rpc.wallet(wallet);
    check(current.seqno===seqno,'W5 использован другой транзакцией. Перезапусти после её подтверждения.');
    const amount=job.messages.reduce((sum,msg)=>sum+msg.info.value.coins,0n);
    check(current.balance>amount+150000000n,'Пополните W5 и повторите запуск для продолжения.');
    const {boc}=signed(wallet,secretKey,job,seqno,Math.floor(Date.now()/1000)+150);
    await rpc.send(boc);
    let confirmed=false;
    for(let attempt=0;attempt<30;attempt++){
      await delay(1800);
      const next=await rpc.wallet(wallet);
      if(next.seqno===seqno)continue;
      check(next.seqno===seqno+1,'Параллельная отправка с W5. Загрузка приостановлена.');
      const delivered=job.join?await rpc.state(job.join)==='active':await rpc.count(model.to)===job.end;
      if(delivered){confirmed=true;break}
    }
    check(confirmed,'Нет подтверждения пакета. Проверь сеть и прогресс перед продолжением.');
    seqno++;
    log('Пакет '+(i+1)+'/'+jobs.length+' · '+job.end+'/457'+(job.join?' · часть 1 из 2':''));
  }
  check(await rpc.count(model.to)===457,'Проверь количество загруженных частей в админке.');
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
