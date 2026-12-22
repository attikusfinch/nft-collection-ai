import { deployment, enabled, transaction } from './mint.mjs?v=edition';
import {CAP,readSupply,unavailable} from './supply.mjs?v=edition';
const $=id=>document.getElementById(id);
const strings={
  minted:['Minted','Выпущено'],sold:['Sold out','Тираж исчерпан'],
  taken:['This combination is fully booked. Choose another scene or coat.','Этот вариант закончился. Выбери другой сюжет или окрас.'],
  unknown:['Checking availability on TON. Please try again shortly.','Проверяем доступность в TON. Попробуй чуть позже.'],
  q5:['How many kittens are available?','Сколько всего котят?'],
  a5:['The edition is limited to 3,840 NFTs. Each of the 20 scenes has 64 spots per coat. A spot is taken when your order is accepted. The counter updates when the NFT confirms delivery.','Тираж ограничен 3 840 NFT. Для каждого из 20 сюжетов доступно по 64 места на окрас. Заказ занимает место при приёме, а счётчик обновляется после подтверждения от NFT.'],
  manage:['Collection admin','Управление коллекцией'],
  gallery:['Gallery','Галерея'],how:['How it works','Как это работает'],connect:['Connect Wallet','Подключить кошелёк'],
  choose:['Choose your cat','Выбрать котёнка'],price:['Mint price','Цена минта'],
  one:['Choose the look','Выбери образ'],oneText:['Try 20 scenes and three coats. Tap any photo to start with that kitten’s look.','Есть 20 сюжетов и три окраса. Нажми на снимок, чтобы выбрать образ котёнка.'],
  two:['Let TON draw','Доверь рисунок TON'],twoText:['At mint, a smart contract picks a seed. Catoclizm, our neural network on TON, draws a 128 × 128 portrait.','При минте смарт-контракт выбирает сид. Нейросеть Catoclizm внутри TON рисует портрет 128 × 128.'],
  three:['Meet your kitten','Забери котёнка'],threeText:['When generation finishes, your wallet receives a numbered NFT with the image stored inside it.','Когда рисунок готов, на твой кошелёк приходит NFT с номером и самой картинкой внутри.'],
  q1:['Will I get this exact cat?','Мне достанется этот котёнок?'],a1:['The photos are real examples. The seed controls the details, so your result can look different. Some kittens share similar poses.','На снимках реальные примеры. Сид определяет детали, поэтому результат может отличаться. У некоторых котят похожие позы.'],
  q2:['Can I write a prompt?','Можно ввести промпт?'],a2:['Catoclizm knows 20 scenes and three coats. Choose from the menu or let the contract pick the coat for you.','Catoclizm знает 20 сюжетов и три окраса. Выбери вариант в меню или доверь выбор окраса контракту.'],
  q3:['How much does it cost?','Сколько это стоит?'],a3:['Exploring the gallery and connecting a wallet are free. Minting costs 10 GRAM plus the wallet’s transaction fee.','Просмотр и подключение кошелька бесплатны. Минт стоит 10 GRAM плюс комиссия кошелька за отправку.'],
  q4:['Can I mint now?','Минт уже открыт?'],a4:['This gallery is open for previews. You can connect your wallet and try the options. Paid minting has not launched here.','Сейчас можно подключить кошелёк и посмотреть варианты. Платный минт здесь пока закрыт.'],
  live:['Connect a wallet on the collection network, choose your settings and confirm the transaction in the wallet.','Подключи кошелёк в сети коллекции, выбери параметры и подтверди транзакцию в кошельке.'],
  another:['Another sample','Другой пример'],scene:['Scene','Сюжет'],coat:['Coat','Окрас'],wallet:['Wallet','Кошелёк'],disconnect:['Disconnect','Отключить'],
  note:['Preview only. Your kitten is drawn at mint.','Это пример. Твой котёнок появится при минте.'],
  unavailable:['Minting opens later. Connecting is free.','Минт пока закрыт. Подключение бесплатное.'],
  wait:['Minting soon · 10 GRAM','Скоро · 10 GRAM'],mint:['Mint for 10 GRAM','Минт за 10 GRAM'],wrong:['Switch your wallet to the collection network.','Переключи кошелёк на сеть коллекции.'],
  fee:['Plus wallet fees. The contract has no automatic refund if generation stops.','Плюс комиссия кошелька. При остановке генерации автоматического возврата нет.'],
  sent:['Request sent to the network. Check your wallet for confirmation.','Запрос отправлен в сеть. Проверь подтверждение в кошельке.'],
  error:['Could not connect. Check your wallet and try again.','Не удалось подключиться. Проверь кошелёк и попробуй ещё раз.'],
  canceled:['No confirmation received. Check your wallet before retrying.','Подтверждения нет. Проверь кошелёк перед повторной попыткой.'],
  previous:['Previous photos','Предыдущие фото'],next:['Next photos','Следующие фото'],close:['Close','Закрыть'],
  alt:['kitten','котёнок'],sign:['Confirm in wallet','Подтверди в кошельке']
};
const scenes=[
  ['Lazy day','Лежит'],['Sitting','Сидит'],['Standing','Стоит'],['On the Moon','На Луне'],['Dinner time','За обедом'],null,
  ['Pirate','Пират'],['Chef','Шеф-повар'],['DJ','Диджей'],['Library','Библиотека'],['Flower basket','В корзинке'],['First snow','Первый снег'],['Royalty','Король'],['Wizard','Волшебник'],['Astronaut','Космонавт'],['Sunflowers','Подсолнухи'],['Cowboy','Ковбой'],['Pumpkin night','Ночь тыкв'],['Glasses','В очках'],['Rose garden','Среди роз'],['In a box','В коробке']
];
const coats=[['White','Белый'],['Black','Чёрный'],['Ginger','Рыжий'],['Surprise me','Любой']];
const deck=[[50,0],[24,2],[20,2],[9,0],[57,1],[39,0],[52,1],[23,1],[43,1],[45,2],[55,1],[36,1],[32,1],[1,3],[28,2],[35,3],[12,0],[6,2],[5,3],[61,0]];
let lang=localStorage.getItem('studio-language')==='ru'?1:0, start=0, scene=6, coat=2, sample=2, surprise=0;
let ui, wallet, resume=false, busy=false, notice;
const live=enabled(deployment,location.origin);
// Read-only supply also works on the preview host once a collection is linked.
let stock=deployment?null:{minted:0,ordered:0,sold:0n},reading;
function refreshSupply(){
  if(!deployment)return Promise.resolve();
  if(!reading)reading=readSupply(deployment).then(value=>{stock=value},()=>{stock=null})
    .finally(()=>{reading=null;status()});
  return reading;
}
const t=k=>strings[k][lang], sceneName=id=>scenes[id][lang], src=(theme,i)=>'cats/'+theme+'-'+i+'.png';
const icon=name=>'<svg aria-hidden="true"><use href="#'+name+'"/></svg>';
const marks=[
 '<path d="m13 2 3 8 9 1-7 5 2 9-7-5-8 5 3-9-7-5 9-1Z" fill="#ffc82e" stroke="#1c2331" stroke-width="1.9" stroke-linejoin="round"/>',
 '<path d="M9 18V6l13-3v12M9 7l13-3" fill="none" stroke="currentColor" stroke-width="3"/><ellipse cx="6" cy="19" rx="5" ry="4"/><ellipse cx="19" cy="16" rx="5" ry="4"/>',
 '<path d="M13 24C10 19-1 13 2 6q4-7 11 1Q21-1 24 6q3 7-11 18" fill="#f56556" stroke="#292634" stroke-width="1.6"/>',
 '<path d="M18 3A11 11 0 1 0 24 18Q10 18 18 3Z" fill="#ffd448" stroke="#242833" stroke-width="2"/>',
 '<path d="M13 12C-5 8 10-5 13 8Q20-4 22 6Q23 10 17 12Q30 11 23 19Q20 23 15 16Q19 28 10 24Q6 23 10 16Q-1 23 2 13Q3 10 13 12" fill="#fa9ab3" stroke="#2a2532" stroke-width="1.6"/><circle cx="13" cy="13" r="4" fill="#ffc843" stroke="#2a2532" stroke-width="1.5"/>'
];
const layouts=[[14,-9],[32,6],[50,-4],[68,7],[86,-6]];
// The cable is a quadratic curve from (0, 0) to (1000, 0) with control (500, 80).
const hangingAt=x=>'--x:'+x+'%;--drop:'+(0.16*(x/100)*(1-x/100)-.022);
function gallery(){
  $('photos').replaceChildren();
  for(const x of [5,23,41,59,77,95]){
    const bulb=document.createElement('i');
    bulb.className='bulb';
    bulb.setAttribute('aria-hidden','true');
    bulb.style.cssText=hangingAt(x);
    $('photos').append(bulb);
  }
  layouts.forEach(([x,r],i)=>{
    const [theme,n]=deck[(start+i)%deck.length],s=Math.floor(theme/3),c=theme%3;
    const btn=document.createElement('button');
    if(i!==2&&matchMedia('(max-width: 680px)').matches)btn.tabIndex=-1;
    btn.className='photo';btn.style.cssText=hangingAt(x)+';--r:'+r+'deg';
    btn.innerHTML='<svg class="lantern" aria-hidden="true" viewBox="0 0 50 88"><use href="#lantern"/></svg><span class="print"><img src="'+src(theme,n)+'" alt="'+coats[c][lang]+' '+t('alt')+'"><span>'+sceneName(s)+'<svg aria-hidden="true" viewBox="0 0 26 26">'+marks[({8:1,3:3,19:4,16:0,6:2})[s]??(s%5)]+'</svg></span></span>';
    btn.onclick=()=>{scene=s;coat=c;sample=n;openPicker()};
    $('photos').append(btn);
  });
}
function turn(by){start=(start+deck.length+by)%deck.length;gallery()}
$('prev').onclick=()=>turn(-1);$('next').onclick=()=>turn(1);
let finger;
$('photos').addEventListener('touchstart',e=>{finger=e.touches[0]}, {passive:true});
$('photos').addEventListener('touchend',e=>{
  const end=e.changedTouches[0],dx=end.clientX-finger.clientX;
  if(Math.abs(dx)>42&&Math.abs(dx)>Math.abs(end.clientY-finger.clientY))turn(dx<0?1:-1)
},{passive:true});
function renderSelection(){
  $('scene').value=scene;
  [...$('coats').children].forEach((b,i)=>b.setAttribute('aria-pressed',i===coat));
  const c=coat===3?surprise:coat;
  $('example').src=src(scene*3+c,sample);$('example').alt=coats[c][lang]+' '+t('alt');
  $('caption').textContent=sceneName(scene);
  status();
}
function openPicker(){renderSelection();$('creator').showModal();refreshSupply()}
$('choose').onclick=()=>wallet?openPicker():connect(false);
$('another').onclick=()=>{sample=(sample+1)%4;surprise=(surprise+1)%3;renderSelection()};
$('scene').onchange=e=>{scene=Number(e.target.value);sample=0;renderSelection()};
document.querySelectorAll('dialog').forEach(box=>{
  box.querySelector('[data-close]').onclick=()=>box.close();
  box.addEventListener('click',e=>{if(e.target===box){const b=box.getBoundingClientRect();if(e.clientX<b.left||e.clientX>b.right||e.clientY<b.top||e.clientY>b.bottom)box.close()}});
});
function translate(){
  document.documentElement.lang=lang?'ru':'en';
  $('lang').firstElementChild.textContent=lang?'RU':'EN';
  $('lang').ariaLabel=lang?'Switch to English':'Переключить на русский';
  $('prev').ariaLabel=t('previous');$('next').ariaLabel=t('next');
  document.querySelectorAll('[data-close]').forEach(b=>b.ariaLabel=t('close'));
  document.querySelectorAll('[data-t]').forEach(el=>el.textContent=t(live&&el.dataset.t==='a4'?'live':el.dataset.t));
  $('scene').replaceChildren();
  scenes.forEach((row,i)=>{if(row)$('scene').add(new Option(row[lang],i))});
  $('coats').replaceChildren();
  coats.forEach((row,i)=>{const b=document.createElement('button');b.textContent=row[lang];b.onclick=()=>{coat=i;renderSelection()};$('coats').append(b)});
  if(ui)ui.uiOptions={language:lang?'ru':'en'};
  gallery();renderSelection();
}
$('lang').onclick=()=>{lang=1-lang;localStorage.setItem('studio-language',lang?'ru':'en');translate()};
function notify(key){clearTimeout(notice);$('toast').textContent=t(key);$('toast').hidden=false;notice=setTimeout(()=>$('toast').hidden=true,6000)}
function status(){
  let addr='';
  if(wallet)addr=TON_CONNECT_UI.toUserFriendlyAddress(wallet.account.address,wallet.account.chain==='-3');
  $('connect').hidden=!wallet;
  $('connect').querySelector('span').textContent=addr?addr.slice(0,5)+'…'+addr.slice(-4):t('connect');
  $('address').textContent=addr;
  $('choose').querySelector('span').textContent=t(wallet?'choose':'connect');
  const wrong=wallet&&live&&wallet.account.chain!==deployment.network;
  const format=n=>String(n).replace(/\B(?=(\d{3})+(?!\d))/g,lang?'\u00a0':',');
  $('minted').textContent=stock?format(stock.minted):'—';
  $('cap').textContent=format(CAP);
  const full=stock?.ordered===CAP,blocked=unavailable(stock,scene,coat);
  for(const option of $('scene').options)option.disabled=!!stock&&unavailable(stock,Number(option.value),3);
  [...$('coats').children].forEach((b,i)=>b.disabled=!!stock&&unavailable(stock,scene,i));
  $('proceed').disabled=busy||full||Boolean(wallet&&(!live||wrong||blocked));
  $('proceed').textContent=t(busy?'sign':full?'sold':!wallet?'connect':live?'mint':'wait');
  $('availability').textContent=t(full?'sold':!stock?'unknown':blocked?'taken':!live?'unavailable':wrong?'wrong':'fee');
}
function init(){
  if(ui)return;
  const manifestUrl=new URL('tonconnect-manifest.json',document.baseURI).href;
  ui=new TON_CONNECT_UI.TonConnectUI({manifestUrl,language:lang?'ru':'en'});
  ui.onStatusChange(w=>{wallet=w;status();if(w&&resume)reopen()},()=>notify('error'));
  ui.onModalStateChange(s=>{if(s.status==='closed'&&resume)reopen()});
  ui.connectionRestored.then(()=>{wallet=ui.wallet;status()}).catch(()=>notify('error'));
}
function reopen(){
  resume=false;
  openPicker();
}
async function connect(fromPicker){
  if(busy)return;
  if(wallet){$('account').showModal();return}
  resume=fromPicker;
  if(fromPicker)$('creator').close();
  try{init();await ui.openModal()}catch{resume=false; notify('error')}
}
$('connect').onclick=()=>connect(false);
$('disconnect').onclick=async()=>{try{await ui.disconnect();$('account').close()}catch{notify('error')}};
$('proceed').onclick=async()=>{
  if(!wallet)return connect(true);
  if(!live||busy||unavailable(stock,scene,coat))return;
  const account=wallet.account,selected=scene,color=coat;
  busy=true;status();
  try{
    await refreshSupply();
    if(wallet?.account.address!==account.address||wallet?.account.chain!==account.chain||
       !$('creator').open||selected!==scene||color!==coat||unavailable(stock,scene,coat))return;
    const tx=transaction(deployment,location.origin,account,selected,color===3?-1:color);
    $('creator').close();
    await ui.sendTransaction(tx);notify('sent');
    setTimeout(refreshSupply,6000);
  }catch{notify('canceled')}finally{busy=false;status()}
};
translate();
if(deployment){
  refreshSupply();
  setInterval(()=>{if(!document.hidden)refreshSupply()},30000);
  document.addEventListener('visibilitychange',()=>{if(!document.hidden)refreshSupply()});
}
try{init()}catch{notify('error')}
