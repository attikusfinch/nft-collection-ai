import {Cell} from '@ton/core';
import {batches,signed} from './w5-core.mjs';
const pause=ms=>new Promise(resolve=>setTimeout(resolve,ms));
export class UserError extends Error {}
function check(ok,message){if(!ok)throw new UserError(message)}
export function toncenter(chain,key='',http=fetch,shouldStop=()=>false){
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
      if(write&&shouldStop())throw new UserError('Остановлено.');
      next=Date.now()+(key?300:1250);
      let response;
      try{
        response=await http(base+method,{method:'POST',headers,redirect:'error',credentials:'omit',cache:'no-store',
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
    async wallet(w,allowNew=false){
      const info=await rpc('getAddressInformation',{address:friendly(w.address)});
      if(allowNew&&info.state==='uninitialized'&&/^\d+$/.test(info.balance))
        return {balance:BigInt(info.balance),uninitialized:true};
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
export async function upload({model,wallet,secretKey,rpc,start,seqno,delay=pause,log=console.log,shouldStop=()=>false,progress=()=>{}}){
  const jobs=batches(model,wallet,start);
  for(const [i,job] of jobs.entries()){
    if(shouldStop())return false;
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
    if(shouldStop())return false;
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
    progress({count:job.end,packet:i+1,packets:jobs.length,split:!!job.join});
    log('Пакет '+(i+1)+'/'+jobs.length+' · '+job.end+'/457'+(job.join?' · часть 1 из 2':''));
  }
  check(await rpc.count(model.to)===457,'Проверь количество загруженных частей в админке.');
  return true;
}
