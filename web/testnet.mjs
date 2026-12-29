// Testnet page. The wallet signs the deployment and each mint. Model pages
// need no signature: the collection accepts only the committed next page.
import vocab from '../fusion/demo/lang.cjs';
import {parseAddress,ownerOf,collectionFor,deployment,launcherFor,launchBoc,mintRequest,retryRequest,toncenter,upload,checkPages,
  words,DEPLOY,NETWORK,RETRY_AFTER} from './testnet-core.mjs';
const text={
  lead:['Testnet','Минт в'],accent:['mint','тестнете'],
  subtitle:['A TON test network run. The contract itself draws your kitten from noise. Test coins have no value.',
    'Проверка в тестовой сети TON. Контракт сам рисует котёнка из шума. Тестовые монеты ничего не стоят.'],
  connect:['Connect a testnet wallet','Подключить кошелёк в тестовой сети'],leave:['Disconnect','Отключить'],
  wrong:['This wallet is on the main network. Switch it to testnet and connect again.','Кошелёк сейчас в основной сети. Переключи его на тестовую и подключи снова.'],
  deployTitle:['1. Launch your collection','1. Запусти коллекцию'],
  deployText:['One signature sends 7.5 test TON. They pay for loading the model and a year of storage.','Одна подпись на 7,5 тестовых TON. Из них оплатится загрузка модели и год хранения.'],
  deploy:['Launch for 7.5 test TON','Запустить за 7,5 тестовых TON'],
  deploying:['Waiting for the contract to appear on the network…','Ждём, когда контракт появится в сети…'],
  uploadTitle:['2. Load the model','2. Загрузи модель'],
  uploadText:['No signatures needed. Keep this tab open. If it stops, it resumes from the same place.','Подписи не нужны, просто не закрывай вкладку. Если загрузка прервётся, она продолжится с того же места.'],
  upload:['Load the model','Загрузить модель'],pause:['Pause','Приостановить'],pausing:['Pausing…','Останавливаем…'],
  mint:['Mint for {} test TON','Выпустить за {} тестовых TON'],random:['Random','Случайно'],
  closed:['The model in this collection is still loading.','Модель в этой коллекции ещё загружается.'],
  absent:['There is no collection at this address yet.','По этому адресу ещё нет коллекции.'],
  supply:['Minted {} of 3,840','Выпущено {} из 3 840'],share:['Copy link for testers','Ссылка для тестеров'],copied:['Link copied','Ссылка скопирована'],
  sign:['Confirm in your wallet','Подтверди в кошельке'],canceled:['The wallet did not confirm the request. Check it before trying again.','Кошелёк не подтвердил запрос. Проверь его, прежде чем повторять.'],
  waiting:['Request sent. Waiting for the contract to accept it…','Запрос отправлен. Ждём, когда контракт его примет…'],
  refused:['No new order appeared. Check your wallet: a refused order is refunded minus fees. Try other traits.','Новый заказ не появился. Проверь кошелёк: если контракт отказал, он вернул монеты за вычетом комиссии. Попробуй другие признаки.'],
  drawing:['The contract is drawing: {}','Контракт рисует: {}'],delivery:['Delivering the NFT…','Доставляем NFT…'],stalled:['Drawing has paused','Рисование остановилось'],
  retry:['Continue drawing','Продолжить рисование'],none:['Your kitten will appear here','Здесь появится котёнок'],
  reading:['Reading from the network…','Читаем из сети…'],released:['This order was cancelled','Этот заказ отменён'],
  checking:['Repeating the drawing on your device…','Повторяем рисунок на вашем устройстве…'],
  same:['✓ Matches a drawing computed on your device','✓ Совпадает с расчётом на вашем устройстве'],
  differs:['The picture differs from the local drawing','Картинка отличается от расчёта на устройстве'],
  explorer:['Open the NFT in Tonviewer','Открыть NFT в Tonviewer'],
  more:['Connection settings','Настройки соединения'],key:['TON Center testnet API key (optional)','Ключ TON Center для тестовой сети (необязательно)'],
  keyText:['Speeds up loading. The key stays in this tab.','Ускоряет загрузку. Ключ остаётся только в этой вкладке.'],
  collection:['Collection: {}','Коллекция: {}'],busy:['The test network is not answering. Trying again.','Тестовая сеть не отвечает. Пробуем ещё раз.'],
  stopped:['Loading stopped at part {}. Press the button to continue.','Загрузка остановилась на части {}. Нажми кнопку, чтобы продолжить.'],
  badLink:['The collection address in this link is not a testnet address.','В ссылке указан не адрес тестовой сети.'],
  studio:['Draw for free','Рисовать бесплатно'],licenses:['Licenses','Лицензии']
};
const $=id=>document.getElementById(id);
let lang=navigator.language.toLowerCase().startsWith('ru')?1:0;
const t=(key,value)=>text[key][lang].replace('{}',()=>value);
const ton=v=>{const s=(Number(v)/1e9).toFixed(2).replace(/\.?0+$/,'');return lang?s.replace('.',','):s;};
const pause=ms=>new Promise(resolve=>setTimeout(resolve,ms));
const rpc=toncenter({key:()=>$('key').value});
let ui,wallet,template,collection,stage='connect',price,supply,count=0,hint='',busy=false,loading=false,stop=false;
let shown=-1,view={kind:'none'},turn=0,round=0;
const shared=new URLSearchParams(location.search).get('c');

const fields=words.map((list,i)=>{
  const label=document.createElement('label'),name=document.createElement('span'),select=document.createElement('select');
  select.name='trait'+i;
  select.add(new Option('','-1'));
  list.forEach((_,j)=>select.add(new Option('',String(j))));
  label.append(name,select);$('fields').append(label);
  return select;
});
function translate(){
  document.documentElement.lang=lang?'ru':'en';
  document.title='Studio Cats · '+t('lead')+' '+t('accent');
  for(const el of document.querySelectorAll('[data-t]'))el.textContent=t(el.dataset.t);
  for(const key of ['en','ru'])$(key).setAttribute('aria-pressed',String((key==='ru')===Boolean(lang)));
  const names=vocab[lang?'ru':'en'];
  fields.forEach((select,i)=>{
    select.previousElementSibling.textContent=names.names[i];
    Array.from(select.options,(o,j)=>o.textContent=j?names.labels[i][j-1]:t('random'));
  });
  if(ui)ui.uiOptions={language:lang?'ru':'en'};
  render();
}
function render(){
  const wrong=wallet&&wallet.account.chain!==NETWORK;
  $('who').hidden=!wallet;
  if(wallet){
    const address=TON_CONNECT_UI.toUserFriendlyAddress(wallet.account.address,wallet.account.chain===NETWORK);
    $('wallet').textContent=address.slice(0,6)+'…'+address.slice(-6);
  }
  $('connect').hidden=Boolean(wallet)||busy;
  $('deployBox').hidden=stage!=='deploy'||!wallet||wrong;
  $('uploadBox').hidden=stage!=='upload';
  $('mintBox').hidden=stage!=='mint';
  $('deploy').disabled=busy;
  $('upload').disabled=loading&&stop;
  $('upload').textContent=t(loading?stop?'pausing':'pause':'upload');
  $('pages').max=template?.count??1;$('pages').value=count;
  $('pageCount').textContent=count+' / '+(template?.count??'…');
  document.querySelector('fieldset').disabled=busy;
  $('mint').disabled=busy||!wallet||wrong||!price;
  $('mint').textContent=t('mint',price?ton(price):'…');
  $('supply').textContent=supply?t('supply',supply.minted):'';
  $('hint').textContent=wrong?t('wrong'):hint?t(...[].concat(hint)):stage==='absent'?t('absent'):'';
  $('address').textContent=collection?t('collection',collection.toString({testOnly:true})):'';
  // The portrait card
  const done=view.kind==='done',steps=template?.steps??1;
  $('kitten').hidden=!done;$('empty').hidden=done;
  $('drawing').hidden=view.kind!=='drawing';
  if(view.kind==='drawing'){$('drawing').max=steps;$('drawing').value=view.segment;}
  $('emptyText').textContent=view.kind==='drawing'?view.stalled?t('stalled'):view.segment===steps?t('delivery'):t('drawing',Math.round(100*view.segment/steps)+'%'):done?'':t(view.kind);
  $('caption').textContent=shown<0?'':'Studio Cats #'+shown;
  $('turn').hidden=!supply||supply.next<2;
  $('older').disabled=shown<=0;$('newer').disabled=!supply||shown>=supply.next-1;
  $('older').ariaLabel=lang?'Предыдущий':'Previous';$('newer').ariaLabel=lang?'Следующий':'Next';
  $('traits').hidden=!done;
  if(done){
    const names=vocab[lang?'ru':'en'];
    $('traits').textContent=view.labels.map((v,i)=>names.labels[i][v]).join(' · ');
    $('kitten').alt=$('caption').textContent+', '+$('traits').textContent;
    $('explorer').href='https://testnet.tonviewer.com/'+view.address;
  }
  $('proof').textContent=done&&view.proof?t(view.proof):'';
  $('explorer').hidden=!done;
  $('retry').hidden=view.kind!=='drawing'||!view.stalled||!wallet||wrong;
  $('retry').disabled=busy;
}
const say=(...value)=>{hint=value[0]?value:'';render();};

let artist;
function redraw(labels,seed){
  return new Promise((resolve,reject)=>{
    artist?.terminate();
    const worker=artist=new Worker('worker.js');
    worker.onerror=reject;
    worker.onmessage=({data})=>{
      if(data.type==='error')reject(Error(data.message));
      if(data.type==='ready')worker.postMessage({type:'draw',traits:labels,seed:String(seed)});
      if(data.type==='frame'&&data.index===4){worker.terminate();resolve(data.pixels);}
    };
    worker.postMessage({type:'load'});
  });
}
async function prove(nft){
  const image=await createImageBitmap(new Blob([nft.webp],{type:'image/webp'}),{colorSpaceConversion:'none'});
  const canvas=document.createElement('canvas');canvas.width=canvas.height=128;
  const ctx=canvas.getContext('2d',{willReadFrequently:true});ctx.drawImage(image,0,0);
  const chain=ctx.getImageData(0,0,128,128).data,local=await redraw(nft.labels,nft.seed);
  return image.width===128&&image.height===128&&chain.every((v,i)=>v===local[i]);
}
// Follow one numbered kitten until it is delivered. A newer call wins.
async function follow(index){
  const mine=++turn;
  shown=index;view={kind:'reading'};render();
  for(let first=true;mine===turn;first=false){
    if(!first)await pause(3000);
    try{
      if(await rpc.pending(collection,index)){
        const order=await rpc.order(collection,index);
        if(mine!==turn)return;
        view={kind:'drawing',segment:order.segment,seed:order.seed,stalled:Date.now()/1000>order.updated+RETRY_AFTER};
        render();continue;
      }
      const nft=await rpc.nft(collection,index);
      if(mine!==turn)return;
      if(!nft){view={kind:'released'};render();if(first)continue;await pause(5000);continue;}
      const pick=name=>nft.attributes.find(a=>a.trait_type===name)?.value;
      nft.labels=['Coat','Accessory','Setting','View','Neckwear','Style'].map((k,i)=>words[i].indexOf(pick(k)));
      URL.revokeObjectURL($('kitten').src);
      $('kitten').src=URL.createObjectURL(new Blob([nft.webp],{type:'image/webp'}));
      view={kind:'done',proof:'checking',...nft};render();
      rpc.supply(collection).then(s=>{supply=s;render();},()=>{});
      const same=await prove(nft).catch(e=>{console.error(e);return null;});
      if(mine!==turn)return;
      view.proof=same===null?'':same?'same':'differs';render();
      return;
    }catch(e){console.error(e);}
  }
}
async function openMint(){
  price=await rpc.price(collection);supply=await rpc.supply(collection);
  if(price>5000000000n)throw Error('Unexpected price');
  stage='mint';
  if(supply.next&&shown<0)follow(supply.next-1);
}
async function launch(owner){
  const at=collection;
  // Repeating is safe: the launcher disappears with the first delivery.
  await rpc.send(launchBoc(template,owner)).catch(console.error);
  for(let i=0;i<8;i++){
    if(at!==collection||await rpc.state(at).catch(()=>'')==='active')return;
    await pause(2500);
  }
}
async function refresh(){
  const mine=++round;
  if(!template||!collection){stage='connect';render();return;}
  for(;;)try{
    const active=await rpc.state(collection)==='active';
    if(mine!==round)return;
    if(!active){
      if(shared||!wallet){stage='absent';render();return;}
      const owner=ownerOf(wallet.account);
      // The launcher exists only between the signature and the deployment.
      if(await rpc.state(launcherFor(template,owner).address)!=='active'){
        if(mine===round){stage='deploy';render();}
        return;
      }
      if(mine!==round)return;
      busy=true;stage='deploy';say('deploying');
      await launch(owner);
      busy=false;hint='';
      continue;
    }
    count=await rpc.count(collection);
    if(mine!==round)return;
    if(count<template.count)stage='upload';else await openMint();
    if(hint[0]==='busy')hint='';
    render();return;
  }catch(e){console.error(e);if(mine!==round)return;say('busy');await pause(4000);}
}
function setWallet(next){
  wallet=next;
  if(!shared){
    const old=collection;
    try{collection=wallet&&template?collectionFor(template,ownerOf(wallet.account)):undefined;}catch{collection=undefined;}
    if(!old||!collection||!old.equals(collection)){
      turn++;shown=-1;supply=price=undefined;count=0;stop=loading;view={kind:'none'};stage='connect';
      refresh();
    }
  }
  render();
}
async function sign(request){
  say('sign');busy=true;render();
  try{await ui.sendTransaction(request);return true;}
  catch(e){console.error(e);say('canceled');return false;}
  finally{busy=false;render();}
}
$('connect').onclick=()=>ui.openModal();
$('leave').onclick=()=>ui.disconnect().catch(console.error);
$('deploy').onclick=async()=>{
  const at=collection,{address}=launcherFor(template,ownerOf(wallet.account));
  if(!await sign(deployment(template,wallet.account)))return;
  busy=true;say('deploying');
  for(let i=0;i<40&&at===collection;i++){
    await pause(3000);
    if(await rpc.state(address).catch(()=>'')!=='active')continue;
    await refresh();
    if(stage==='upload'&&!loading)$('upload').click();
    return;
  }
  busy=false;say(at===collection?'canceled':'');
};
$('upload').onclick=async()=>{
  if(loading){stop=true;render();return;}
  const at=collection;
  loading=true;stop=false;say();
  try{
    const response=await fetch('testnet-model.boc');
    if(!response.ok)throw Error('Model '+response.status);
    const pages=await checkPages(template,new Uint8Array(await response.arrayBuffer()));
    await upload({rpc,collection:at,template,pages,stopped:()=>stop,progress:n=>{if(at===collection){count=n;render();}}});
  }catch(e){console.error(e);if(at===collection)hint=['stopped',count];}
  loading=stop=false;
  if(at===collection)await refresh();
  render();
};
document.querySelector('form').onsubmit=async event=>{
  event.preventDefault();
  if(busy||stage!=='mint'||!wallet)return;
  const buyer=ownerOf(wallet.account),at=collection;
  let before;
  busy=true;render();
  try{price=await rpc.price(at);before=(await rpc.supply(at)).next;}
  catch(e){console.error(e);busy=false;say('busy');return;}
  if(!await sign(mintRequest(wallet.account,at,price,fields.map(s=>Number(s.value)))))return;
  busy=true;say('waiting');
  const end=Date.now()+120000;
  while(Date.now()<end&&at===collection){
    await pause(2500);
    try{
      const now=await rpc.supply(at);supply=now;
      for(let i=before;i<now.next;i++){
        if(!await rpc.pending(at,i))continue;
        if((await rpc.order(at,i)).buyer.equals(buyer)){busy=false;say();follow(i);return;}
      }
    }catch(e){console.error(e);}
  }
  busy=false;say(at===collection?'refused':'');
};
$('retry').onclick=async()=>{
  const {seed}=view,index=shown;
  try{
    const charge=await rpc.retryPrice(collection,index);
    if(await sign(retryRequest(wallet.account,collection,index,seed,charge)))say('waiting');
  }catch(e){console.error(e);say('busy');}
};
$('older').onclick=()=>follow(shown-1);$('newer').onclick=()=>follow(shown+1);
$('share').onclick=async()=>{
  const url=new URL(location.href);url.search='?c='+collection.toString({testOnly:true});url.hash='';
  try{await navigator.clipboard.writeText(url.href);say('copied');}catch{prompt('',url.href);}
};
for(const [i,key] of ['en','ru'].entries())$(key).onclick=()=>{lang=i;translate();};
for(let i=0;i<90;i++){
  const star=document.createElement('i');
  star.style.cssText=`top:${Math.random()*100}%;left:${Math.random()*100}%;width:2px;height:2px;opacity:${.12+Math.random()*.33}`;
  $('stars').append(star);
}
translate();
(async()=>{
  const response=await fetch('testnet.json',{cache:'no-cache'});
  template=await response.json();
  if(shared)try{collection=parseAddress(shared);}catch{say('badLink');return;}
  ui=new TON_CONNECT_UI.TonConnectUI({manifestUrl:new URL('../tonconnect-manifest.json',location.href).href,language:lang?'ru':'en'});
  ui.onStatusChange(setWallet,console.error);
  setWallet(ui.wallet);
  refresh();
})().catch(e=>{console.error(e);say('busy');});
