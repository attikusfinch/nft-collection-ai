import {backup,unlock,decodeModel,toncenter,upload,budget,funding,sweep,UserError} from './admin-data/browser-w5.mjs?v=browser5';

const $=id=>document.getElementById(id);
const labels={
  addresses:['Check addresses','Проверить адреса'],
  owner:['Owner and return address','Владелец и адрес возврата'],
  explain:['This browser creates a separate W5 to pay for uploads. Keep its file and password until you return the balance. Losing either can lock your funds.','Браузер создаст отдельный W5 для оплаты загрузки. Сохрани файл и пароль до возврата остатка. Без них можно потерять доступ к деньгам.'],
  save:['First time? Create a password and download the file. To resume, use your existing file and password. Never enter a wallet phrase.','В первый раз придумай пароль и скачай файл. Для продолжения используй прежний файл и пароль. Никогда не вводи сид-фразу.'],
  password:['File password · 12+ characters','Пароль файла · от 12 символов'],
  create:['Download new W5 file','Скачать новый файл W5'],
  choose:['Select your saved W5 file','Выбери сохранённый файл W5'],
  unlock:['Open W5','Открыть W5'],
  payer:['Upload wallet · W5R1','Кошелёк загрузки · W5R1'],
  budget:['Estimated budget incl. fees','Бюджет с запасом на комиссии'],
  fund:['Fund via TON Connect','Пополнить через TON Connect'],
  start:['Start automatic upload','Запустить автозагрузку'],
  stop:['Pause after current packet','Пауза после текущего пакета'],
  back:['← Back to admin','← К управлению коллекцией'],
  leave:['Stop now? A submitted packet may still arrive. Keep your file and check progress before resuming.','Остановить загрузчик? Отправленный пакет ещё может дойти. Сохрани файл и проверь прогресс перед продолжением.'],
  refund:['Return W5 balance to owner','Вернуть остаток W5 владельцу'],
  confirm:['Send the entire W5 balance minus fees to the connected owner?','Перевести весь баланс W5 за вычетом комиссии подключённому владельцу?'],
  badPass:['Use at least 12 characters. Do not use your seed phrase.','Нужно хотя бы 12 символов. Не используй сид-фразу.'],
  saved:['Select the downloaded file and re-enter its password to verify it before funding.','Выбери скачанный файл и повтори пароль для проверки перед пополнением.'],
  wrong:['Check the file, password, connected owner and network.','Проверь файл, пароль, подключённый кошелёк и сеть.'],
  checking:['Checking the wallet and generator…','Проверяем кошелёк и генератор…'],
  wait:['A transfer may still be pending. Check again in a few minutes before sending more.','Перевод ещё может быть в пути. Через несколько минут снова проверь баланс и прогресс.'],
  funded:['W5 funded. You can now start.','W5 пополнен. Можно запускать.'],
  topup:['Check the W5 address and amount in your wallet. The estimate covers the remaining pages and a fee allowance. You can return unused funds.','Сверь адрес W5 и сумму в кошельке. В расчёт входят оставшиеся части и запас на комиссии. Неиспользованные средства можно вернуть.'],
  help:['Keep this tab open. Do not upload manually or use another tab. To resume, open the same file.','Оставь вкладку открытой. Не загружай вручную или в другой вкладке. Для продолжения открой тот же файл.'],
  progress:['Packet','Пакет'],
  split:['first half confirmed','первая половина подтверждена'],
  paused:['Paused. Check progress before resuming.','Пауза. Проверь прогресс перед продолжением.'],
  done:['All 457 pages confirmed. Return any remaining W5 balance below. Generator withdrawals are separate.','Все 457 частей подтверждены. Верни остаток W5 кнопкой ниже. Вывод с генератора доступен отдельно.'],
  returned:['W5 balance is zero. Check the receipt in your owner wallet.','Баланс W5 обнулён. Проверь поступление в кошельке владельца.'],
  other:['Another tab is using this generator.','В другой вкладке уже идёт работа с генератором.'],
  error:['Stopped. Check the network, TON Center key, balance and confirmed pages before continuing.','Остановлено. Перед продолжением проверь сеть, ключ TON Center, баланс и число подтверждённых частей.'],
  failed:['Could not prepare the model or file. Check the connection and use a current HTTPS browser.','Не удалось подготовить модель или файл. Проверь соединение и открой сайт по HTTPS в современном браузере.']
};
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
export function openUploader({plan,count,key,ui,lang,grams,current,weights,isOwner}){
  const t=k=>labels[k][lang],dialog=$('auto');
  const events=new AbortController();
  const on=(el,event,fn)=>el.addEventListener(event,fn,{signal:events.signal});
  let finish;
  const closed=new Promise(resolve=>finish=resolve);
  let ended=false,paused=false,running=false,payer,model,state,created;
  const valid=()=>!ended&&isOwner(plan,current());
  const stopped=()=>paused||!valid();
  const rpc=toncenter(plan.network,key,fetch,stopped);
  const lock='catoclizm-upload/'+plan.network+'/'+plan.generator.address;
  const say=msg=>{if(!ended)$('wStatus').textContent=msg};
  const showCount=n=>{count=n;$('wCount').textContent=n+' / 457';$('wProgress').value=n};
  function close(){
    if(ended)return;
    ended=true;
    events.abort();
    $('wPass').value=$('wFile').value='';
    payer?.secretKey.fill(0);
    dialog.hidden=true;
    finish();
  }
  function checkOwner(){if(!valid())close()}
  function render(){
    if(ended)return;
    $('wSetup').hidden=!!payer;
    $('wReady').hidden=!payer;
    $('wCreate').hidden=!!created||count===457;
    for(const id of ['wPass','wCreate','wUnlock','wFile','wCheck'])$(id).disabled=running;
    for(const id of ['wFund','wStart','wRefund'])$(id).hidden=true;
    if(!payer)return;
    $('wAddress').textContent=payer.wallet.address.toString({bounceable:false,testOnly:plan.network==='-3'});
    $('wBalance').textContent=state?grams(state.balance):'…';
    $('wEstimate').hidden=count===457;
    const {target,packets}=budget(model,payer.wallet,count);
    $('wBudget').textContent=grams(target);
    const due=state?target-state.balance:0n;
    const needsFunds=state&&count<457&&(state.uninitialized||due>10000000n);
    $('wHelp').textContent=t(count===457?'done':needsFunds?'topup':'help');
    if(!state||running)return;
    $('wRefund').hidden=!!state.uninitialized||state.balance<10000000n;
    if(count===457)return;
    if(needsFunds&&due>0n){
      $('wFund').hidden=false;
      $('wFund').textContent=t('fund')+' · '+grams(due);
    }
    if(!state.uninitialized&&state.balance>150000000n+85000000n*BigInt(457-count)){
      $('wStart').textContent=t('start')+' · '+packets;
      $('wStart').hidden=false;
    }
  }
  // Only public expiry markers are persisted. An uncertain send is never retried in a loop.
  function marker(){return lock+'/'+payer.wallet.address.toRawString()}
  async function refresh(){
    const n=await rpc.count(model.to);
    const info=await rpc.wallet(payer.wallet,true);
    if(!valid())throw Error();
    showCount(n);
    const stamp=localStorage.getItem(marker());
    if(stamp){
      const [until,op,previous]=stamp.split('/');
      const confirmed=op==='fund'?info.balance>BigInt(previous):op==='upload'?n>Number(previous):info.balance===0n;
      if(!confirmed&&Date.now()<Number(until)){say(t('wait'));state=null;return false}
      localStorage.removeItem(marker());
    }
    state=info;
    return true;
  }
  async function act(fn){
    if(!valid()||running)return;
    running=true;paused=false;
    render();say(t('checking'));
    try{
      if(navigator.locks){
        await navigator.locks.request(lock,{ifAvailable:true},async held=>{
          if(!held){say(t('other'));return}
          if(valid())await fn();
        });
      }else await fn();
    }catch(e){
      state=null;
      say(paused?t('paused'):lang&&e instanceof UserError?e.message:t(payer?'error':'failed'));
    }finally{
      running=false;
      if(valid()){$('wStop').hidden=true;render()}
    }
  }
  on(window,'pagehide',close);
  on(window,'beforeunload',e=>{if(running){e.preventDefault();e.returnValue=true}});
  on($('wBack'),'click',()=>{if(!running||confirm(t('leave')))close()});
  on($('wCreate'),'click',()=>act(async()=>{
    if($('wPass').value.trim().length<12){say(t('badPass'));return}
    const pending=backup(plan,$('wPass').value);
    $('wPass').value='';
    created=await pending;
    if(!valid())return;
    const link=document.createElement('a');
    link.href=URL.createObjectURL(new Blob([created],{type:'application/octet-stream'}));
    link.download='catoclizm-'+$('wNet').textContent+'-'+Date.now()+'.w5';
    link.click();
    setTimeout(()=>URL.revokeObjectURL(link.href),30000);
    $('wFile').value='';
    say(t('saved'));
  }));
  on($('wUnlock'),'click',()=>act(async()=>{
    const file=$('wFile').files[0];
    if(file?.size!==76){say(t('wrong'));return}
    const data=new Uint8Array(await file.arrayBuffer());
    if(!valid())return;
    if(created&&!created.every((v,i)=>v===data[i])){say(t('wrong'));return}
    const pending=unlock(plan,$('wPass').value,data);
    $('wPass').value='';
    let opened;
    try{opened=await pending}catch{say(t('wrong'));return}
    try{
      model=decodeModel(plan,await weights(plan));
      if(!valid())return;
      payer=opened;
    }finally{if(!payer)opened.secretKey.fill(0)}
    $('wFile').value='';
    if(await refresh())say('');
  }));
  on($('wCheck'),'click',()=>act(async()=>{if(await refresh())say('')}));
  on($('wFund'),'click',()=>act(async()=>{
    const shown=state.balance,from=count;
    if(!await refresh())return;
    if(state.balance!==shown||count!==from){say(t('topup'));return}
    const tx=funding(model,payer.wallet,count,state);
    localStorage.setItem(marker(),tx.validUntil*1000+'/fund/'+shown);
    await ui.sendTransaction(tx);
    say(t('wait'));
    for(let i=0;i<20&&valid();i++){
      await sleep(2000);
      if(!valid())return;
      const next=await rpc.wallet(payer.wallet,true);
      if(!next.uninitialized&&next.balance>shown){
        if(await refresh())say(t('funded'));
        return;
      }
    }
    state=null;
  }));
  on($('wStop'),'click',()=>{paused=true;$('wStop').disabled=true});
  on($('wStart'),'click',()=>act(async()=>{
    const from=count;
    if(!await refresh())return;
    if(from!==count||state.uninitialized||!valid()){say(t('paused'));return}
    $('wStop').hidden=$('wStop').disabled=false;
    const done=await upload({model,...payer,start:count,seqno:state.seqno,shouldStop:stopped,log:()=>{},
      rpc:{...rpc,send:boc=>{
        if(stopped())throw Error();
        localStorage.setItem(marker(),(Date.now()+160000)+'/upload/'+count);
        return rpc.send(boc);
      }},
      progress:({count:n,packet,packets,split})=>{
        if(!valid())return;
        localStorage.removeItem(marker());
        showCount(n);
        $('wBalance').textContent='…';
        $('wBudget').textContent=grams(budget(model,payer.wallet,n).target);
        say(t('progress')+' '+packet+' / '+packets+(split?' · '+t('split'):''));
      }});
    if(valid()&&await refresh())say(done?'':t('paused'));
  }));
  on($('wRefund'),'click',()=>act(async()=>{
    if(!await refresh())return;
    if(state.uninitialized||state.balance<10000000n||!valid())return;
    if(!confirm(t('confirm')+'\n'+grams(state.balance)+'\n'+$('wNet').textContent+' · '+$('wOwner').textContent)){say('');return}
    const boc=sweep(model,payer,state.seqno);
    localStorage.setItem(marker(),(Date.now()+160000)+'/sweep/0');
    await rpc.send(boc);
    for(let i=0;i<25&&valid();i++){
      await sleep(1800);
      if(!valid())return;
      const next=await rpc.wallet(payer.wallet);
      if(next.seqno===state.seqno+1&&next.balance===0n){
        localStorage.removeItem(marker());
        state=next;say(t('returned'));return;
      }
    }
    state=null;say(t('wait'));
  }));
  for(const el of dialog.querySelectorAll('[data-w]'))el.textContent=t(el.dataset.w);
  $('wNet').textContent=plan.network==='-3'?'Testnet':'Mainnet';
  $('wOwner').textContent=$('owner').textContent;
  $('wGenerator').textContent=plan.generator.address;
  $('wStop').hidden=true;
  showCount(count);render();say('');
  dialog.querySelector('details').open=false;
  dialog.hidden=false;
  return {closed,checkOwner};
}
