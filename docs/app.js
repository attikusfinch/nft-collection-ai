import { deployment, enabled, transaction } from './mint.mjs';
import { isOwner, contractStatus, weights, request, active, base64, manualCount, profileStack, editRequest, readBalance, withdrawable, withdrawal } from './admin.mjs?v=withdraw';
const $=id=>document.getElementById(id);
const strings={
  manage:['Collection admin','Управление коллекцией'],
  balance:['Balance','Баланс'],excess:['Available before fees','Доступно до комиссий'],
  withdrawCollection:['Withdraw from collection','Вывести с коллекции'],
  withdrawGenerator:['Withdraw from generator','Вывести с генератора'],
  keepCollection:['The owner receives the excess above 0.5 GRAM. Attach 0.02 GRAM to request the withdrawal.','Всё сверх 0,5 GRAM получит владелец. К запросу на вывод прикладывается 0,02 GRAM.'],
  keepGenerator:['The admin receives the excess above 1 GRAM. Attach 0.02 GRAM to request the withdrawal.','Всё сверх 1 GRAM получит администратор. К запросу на вывод прикладывается 0,02 GRAM.'],
  balanceError:['Balance unavailable','Баланс недоступен'],
  withdrawPending:['Awaiting confirmation','Ждём подтверждения'],
  balanceChanged:['Balance changed. Review the new amount.','Баланс изменился. Проверь новую сумму.'],
  editProfile:['Edit name and cover','Изменить название и обложку'],
  profileName:['Collection name','Название коллекции'],
  profileImage:['Cover image URL','Ссылка на обложку'],
  profileHint:['Use a public HTTPS or IPFS link. Existing NFTs keep their names and images. Marketplaces may cache the old cover.','Вставь публичную ссылку HTTPS или IPFS. Названия и картинки выпущенных NFT сохранятся. Маркетплейсы могут обновить обложку с задержкой.'],
  saveProfile:['Save · 0.02 GRAM','Сохранить · 0,02 GRAM'],
  profileInvalid:['Enter a name up to 96 UTF-8 bytes and an HTTPS or IPFS link up to 500 bytes.','Проверь название до 96 байт UTF-8 и ссылку HTTPS или IPFS до 500 байт.'],
  profileError:['Could not read the profile. Close and reopen the editor.','Не удалось прочитать данные. Закрой редактор и открой его снова.'],
  legacyNote:['This older collection has fixed metadata.','В этой версии коллекции название и обложка зафиксированы при создании.'],
  adminNote:['Your wallet will own both contracts. Setup sends 40.545 GRAM in total, plus wallet fees. Unspent funds stay on the contracts.','Оба контракта будут принадлежать твоему кошельку. На запуск уйдёт 40,545 GRAM плюс комиссии кошелька. Неизрасходованные средства останутся на контрактах.'],
  collection:['Studio Cats collection','Коллекция Studio Cats'],generator:['Catoclizm generator','Генератор Catoclizm'],
  royalty:['Supporting marketplaces pay 5% of each resale to the owner wallet above.','Маркетплейсы с поддержкой роялти перечисляют 5% от каждой перепродажи на кошелёк владельца, указанный выше.'],
  funds:['Upload all 457 pages at 0.085 GRAM each before sharing the collection. Paid minting on the website requires separate setup.','До публикации загрузи 457 частей модели по 0,085 GRAM. Минт на сайте включается отдельно.'],
  keyLabel:['TON Center API key (optional)','API-ключ TON Center (необязательно)'],
  keyNote:['Used for TON Center requests only. Cleared when you close this window.','Только для запросов к TON Center. При закрытии окна ключ очищается.'],
  autoTitle:['Automatic upload with W5','Автозагрузка через W5'],
  autoInfo:['Run this command locally in the project folder. Enter the wallet phrase only in the terminal. Pause manual uploads while it runs.','Запусти команду в папке проекта. Сид-фразу вводи только в локальном терминале. Во время автозагрузки не отправляй части вручную.'],
  copyCommand:['Copy command','Скопировать команду'],instructions:['Instructions','Инструкция'],
  commandCopied:['Command copied','Команда скопирована'],
  batch:['Manual upload, up to 4 pages at once','Вручную, до 4 частей за раз'],
  half:['Part','Шаг'],
  refresh:['Check on TON','Проверить в TON'],copy:['Copy collection address','Скопировать адрес коллекции'],
  copied:['Collection address copied.','Адрес коллекции скопирован.'],
  checking:['Checking contracts…','Проверяем контракты…'],checkFailed:['Could not verify both contracts. Check your connection and retry.','Не удалось проверить оба контракта. Проверь соединение и повтори проверку.'],
  inspect:['Check on TON first','Сначала проверь в TON'],
  newCollection:['Deploy collection · 0.7 GRAM','Создать коллекцию · 0,7 GRAM'],
  newGenerator:['Deploy generator · 1 GRAM','Создать генератор · 1 GRAM'],
  upload:['Upload','Загрузить'],active:['Deployed','Развёрнут'],activeCollection:['Deployed · mint price 10 GRAM','Готово · минт 10 GRAM'],
  confirmed:['Both contracts are ready. Copy the collection address for the website.','Оба контракта готовы. Скопируй адрес коллекции для сайта.'],
  pending:['Request sent. Check on TON before the next step.','Запрос отправлен. Проверь подтверждение в TON перед следующим шагом.'],
  mainnet:['Mainnet · real GRAM','Основная сеть · реальные GRAM'],testnet:['Testnet · test GRAM','Тестовая сеть · тестовые GRAM'],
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
const t=k=>strings[k][lang], sceneName=id=>scenes[id][lang], src=(theme,i)=>'cats/'+theme+'-'+i+'.png';
const icon=name=>'<svg aria-hidden="true"><use href="#'+name+'"/></svg>';
const marks=[
 '<path d="m13 2 3 8 9 1-7 5 2 9-7-5-8 5 3-9-7-5 9-1Z" fill="#ffc82e" stroke="#1c2331" stroke-width="1.9" stroke-linejoin="round"/>',
 '<path d="M9 18V6l13-3v12M9 7l13-3" fill="none" stroke="currentColor" stroke-width="3"/><ellipse cx="6" cy="19" rx="5" ry="4"/><ellipse cx="19" cy="16" rx="5" ry="4"/>',
 '<path d="M13 24C10 19-1 13 2 6q4-7 11 1Q21-1 24 6q3 7-11 18" fill="#f56556" stroke="#292634" stroke-width="1.6"/>',
 '<path d="M18 3A11 11 0 1 0 24 18Q10 18 18 3Z" fill="#ffd448" stroke="#242833" stroke-width="2"/>',
 '<path d="M13 12C-5 8 10-5 13 8Q20-4 22 6Q23 10 17 12Q30 11 23 19Q20 23 15 16Q19 28 10 24Q6 23 10 16Q-1 23 2 13Q3 10 13 12" fill="#fa9ab3" stroke="#2a2532" stroke-width="1.6"/><circle cx="13" cy="13" r="4" fill="#ffc843" stroke="#2a2532" stroke-width="1.5"/>'
];
const layouts=[[14,10,-9],[32,2,6],[50,8,-4],[68,1,7],[86,11,-6]];
function gallery(){
  $('photos').replaceChildren();
  layouts.forEach(([x,y,r],i)=>{
    const [theme,n]=deck[(start+i)%deck.length],s=Math.floor(theme/3),c=theme%3;
    const btn=document.createElement('button');
    if(i!==2&&matchMedia('(max-width: 680px)').matches)btn.tabIndex=-1;
    btn.className='photo';btn.style.cssText='--x:'+x+'%;--y:'+y+'%;--r:'+r+'deg';
    btn.innerHTML='<i class="stick" aria-hidden="true"></i><span class="print"><img src="'+src(theme,n)+'" alt="'+coats[c][lang]+' '+t('alt')+'"><span>'+sceneName(s)+'<svg aria-hidden="true" viewBox="0 0 26 26">'+marks[({8:1,3:3,19:4,16:0,6:2})[s]??(s%5)]+'</svg></span></span>';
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
}
function openPicker(){renderSelection();status();$('creator').showModal()}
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
  gallery();renderSelection();status();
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
  $('choose').querySelector('use').setAttribute('href',wallet?'#paw':'#wallet');
  if($('admin').open)resetAdmin();
  const wrong=wallet&&live&&wallet.account.chain!==deployment.network;
  $('proceed').disabled=busy||Boolean(wallet&&(!live||wrong));
  $('proceed').textContent=t(busy?'sign':!wallet?'connect':live?'mint':'wait');
  $('availability').textContent=t(!live?'unavailable':wrong?'wrong':'fee');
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
  const target=resume;
  resume=false;
  if(target==='admin')openAdmin();else openPicker();
}
async function connect(fromPicker){
  if(wallet){$('account').showModal();return}
  resume=fromPicker;
  if(fromPicker)$(fromPicker==='admin'?'admin':'creator').close();
  try{init();await ui.openModal()}catch{resume=false; notify('error')}
}
$('connect').onclick=()=>connect(false);
$('disconnect').onclick=async()=>{try{await ui.disconnect();$('account').close()}catch{notify('error')}};
$('proceed').onclick=async()=>{
  if(!wallet)return connect(true);
  if(!live||busy)return;
  busy=true;status();$('creator').close();
  try{
    const tx=transaction(deployment,location.origin,wallet.account,scene,coat===3?-1:coat);
    await ui.sendTransaction(tx);notify('sent');
  }catch{notify('canceled')}finally{busy=false;status()}
};
let plan, model, pair, revision=0, checked={};
let currentProfile,profileRevision=0;
const editor=$('profile');
function clearProfile(){
  profileRevision++;
  currentProfile=null;
  editor.open=false;
  editor.hidden=true;
  $('legacyNote').hidden=true;
  $('profileForm').reset();
  $('profileName').disabled=$('profileImage').disabled=true;
  $('profileStatus').textContent='';
  $('saveProfile').disabled=true;
}
editor.ontoggle=async()=>{
  const id=++profileRevision;
  if(!editor.open||editor.hidden||!isOwner(plan,wallet?.account))return;
  currentProfile=null;
  $('profileForm').reset();
  $('profileName').disabled=$('profileImage').disabled=$('saveProfile').disabled=true;
  $('profileStatus').textContent=t('checking');
  try{
    const {readProfile}=await import('./admin-data/init.mjs?v=w5');
    if(id!==profileRevision)return;
    const profile=readProfile(await profileStack(plan,apiKey()));
    if(id!==profileRevision)return;
    currentProfile=profile;
    $('profileName').value=profile.name;
    $('profileImage').value=profile.image;
    $('profileName').disabled=$('profileImage').disabled=false;
    $('profileStatus').textContent='';
  }catch{if(id===profileRevision)$('profileStatus').textContent=t('profileError')}
};
$('profileForm').oninput=()=>{
  $('saveProfile').disabled=!currentProfile||busy||($('profileName').value.trim()===currentProfile.name&&
    $('profileImage').value.trim()===currentProfile.image);
};
$('profileForm').onsubmit=async e=>{
  e.preventDefault();
  if(busy||!currentProfile||$('saveProfile').disabled||!isOwner(plan,wallet?.account))return;
  const id=profileRevision;
  const {profileBody}=await import('./admin-data/init.mjs?v=w5');
  if(id!==profileRevision||busy||!editor.open)return;
  let tx;
  try{
    const query=crypto.getRandomValues(new BigUint64Array(1))[0];
    const body=profileBody($('profileName').value,$('profileImage').value,query);
    tx=editRequest(plan,wallet.account,body);
  }catch{$('profileStatus').textContent=t('profileInvalid');return}
  busy=true;
  $('admin').close();
  try{await ui.sendTransaction(tx);notify('pending')}
  catch{notify('canceled')}
  finally{busy=false;status()}
};
const apiKey=()=>$('centerKey').value.trim();
function clearKey(){$('centerKey').value=''}
window.addEventListener('pagehide',clearKey);
$('centerKey').onkeydown=e=>{if(e.key==='Enter'&&!busy)checkAdmin()};
$('copyCommand').onclick=async()=>{
  try{await navigator.clipboard.writeText($('autoCommand').textContent);say('commandCopied')}
  catch{window.getSelection().selectAllChildren($('autoCommand'))}
};
const buttons={collection:$('deployCollection'),generator:$('deployGenerator')};
const say=key=>$('adminStatus').textContent=key?t(key):'';
const payouts={collection:$('withdrawCollection'),generator:$('withdrawGenerator')};
const balances={},awaitingPayout=new Map();
function grams(value){
  const decimals=String(value%1000000000n).padStart(9,'0').replace(/0+$/,'');
  return String(value/1000000000n)+(decimals?(lang?',':'.')+decimals:'')+' GRAM';
}
function renderPayouts(){
  for(const [kind,button] of Object.entries(payouts)){
    const shown=Number.isInteger(checked[kind]);
    $(kind+'Payout').hidden=!shown;
    button.disabled=true;
    if(!shown){delete balances[kind];continue}
    const balance=balances[kind],known=typeof balance==='bigint';
    const amount=known?withdrawable(kind,balance):0n;
    const address=plan[kind].address;
    const sent=awaitingPayout.get(address);
    if(sent&&(Date.now()>=sent.until||(known&&balance!==sent.balance)))awaitingPayout.delete(address);
    const waiting=awaitingPayout.has(address);
    $(kind+'Balance').textContent=known?grams(balance):balance===null?t('balanceError'):'…';
    $(kind+'Excess').textContent=known?grams(amount):'—';
    button.textContent=t(waiting?'withdrawPending':button.dataset.t);
    button.disabled=busy||waiting||!amount||!isOwner(plan,wallet?.account);
  }
}
async function loadBalances(id){
  for(const kind of Object.keys(payouts)){
    if(!Number.isInteger(checked[kind]))continue;
    if(!apiKey())await new Promise(resolve=>setTimeout(resolve,1200));
    if(id!==revision)return;
    const balance=await readBalance(plan,kind,apiKey()).catch(()=>null);
    if(id!==revision)return;
    balances[kind]=balance;
    renderPayouts();
  }
}
for(const [kind,button] of Object.entries(payouts))button.onclick=async()=>{
  if(busy||button.disabled||!isOwner(plan,wallet?.account))return;
  const id=revision,current=plan;
  busy=true;
  $('refresh').disabled=true;
  renderAdmin();
  say('checking');
  let signing=false,closed;
  try{
    if(!apiKey())await new Promise(resolve=>setTimeout(resolve,1200));
    if(id!==revision)return;
    const balance=await readBalance(current,kind,apiKey());
    if(id!==revision||!isOwner(current,wallet?.account))return;
    if(balance!==balances[kind]){
      balances[kind]=balance;
      say('balanceChanged');
      return;
    }
    const tx=await withdrawal(current,wallet.account,kind,balance,crypto.getRandomValues(new BigUint64Array(1))[0]);
    if(id!==revision||!isOwner(current,wallet?.account))return;
    signing=true;
    closed=new Promise(resolve=>$('admin').addEventListener('close',resolve,{once:true}));
    $('admin').close();
    await ui.sendTransaction(tx);
    awaitingPayout.set(current[kind].address,{balance,until:tx.validUntil*1000});
    notify('pending');
  }catch{
    if(signing)notify('canceled');
    else if(id===revision){balances[kind]=null;say('checkFailed')}
  }finally{
    if(closed)await closed;
    busy=false;
    $('refresh').disabled=false;
    if(id===revision)renderAdmin();
    if(signing&&wallet&&!document.querySelector('dialog[open]'))openAdmin();
  }
};
function openAdmin(){
  $('admin').showModal();
  resetAdmin();
}
$('manage').onclick=openAdmin;
$('adminConnect').onclick=()=>connect('admin');
$('admin').addEventListener('close',()=>{revision++;clearKey();clearProfile()});
function resetAdmin(){
  revision++;
  clearProfile();
  plan=null;
  checked={};
  $('adminConnect').hidden=!!wallet;
  $('adminTools').hidden=!wallet;
  $('owner').textContent=$('address').textContent;
  $('autoCommand').textContent=wallet?'node web/upload-w5.mjs '+(wallet.account.chain==='-3'?'testnet ':'mainnet ')+$('owner').textContent:'';
  if(!wallet)clearKey();
  $('network').textContent=wallet?t(wallet.account.chain==='-3'?'testnet':'mainnet'):'';
  $('collectionAddress').textContent=$('generatorAddress').textContent='';
  $('multi').checked=sessionStorage.getItem('studio-batch')==='4';
  $('refresh').disabled=busy;
  say('');
  renderAdmin();
  if(wallet&&!busy)checkAdmin();
}
function batchSize(){return $('multi').checked?4:1}
function progressTag(kind,state){
  return kind==='generator'&&pair?state+'-'+pair.step:String(state);
}
function pending(kind){
  if(!plan)return false;
  const key='sent-'+plan[kind].address;
  const raw=localStorage.getItem(key);
  if(!raw)return false;
  const [from,until]=raw.split('/');
  if(Date.now()<Number(until)&&progressTag(kind,checked[kind])===from)return true;
  if(checked[kind]!==undefined)localStorage.removeItem(key);
  return false;
}
function renderAdmin(){
  renderPayouts();
  const {collection,generator}=checked;
  const ready=generator===457;
  $('copy').hidden=collection!==10000000000;
  $('uploadProgress').hidden=!Number.isInteger(generator)||ready;
  buttons.collection.disabled=busy||collection!==null||pending('collection');
  buttons.generator.disabled=busy||generator===undefined||ready||pending('generator');
  buttons.collection.textContent=t(collection===undefined?'inspect':collection===null?'newCollection':'activeCollection');
  if(Number.isInteger(generator)&&!ready){
    $('pages').value=generator;
    $('pageCount').textContent=generator+' / 457';
    $('multi').parentElement.hidden=!!pair;
    if(pair){
      buttons.generator.textContent=t('half')+' '+(pair.step+1)+'/2 · '+Number(pair.messages[pair.step].amount)/1e9+' GRAM';
      return;
    }
    const count=manualCount(plan,generator,batchSize());
    buttons.generator.textContent=t('upload')+' '+(generator+1)+(count>1?'–'+(generator+count):'')+' · '+(count*85/1000)+' GRAM';
  }else buttons.generator.textContent=t(ready?'active':generator===null?'newGenerator':'inspect');
}
$('multi').onchange=()=>{sessionStorage.setItem('studio-batch',String(batchSize()));renderAdmin()};
async function checkAdmin(){
  const id=++revision;
  clearProfile();
  checked={};
  pair=null;
  renderAdmin();
  $('refresh').disabled=true;
  say('checking');
  try{
    const [{buildPlan,manualPair},response]=await Promise.all([import('./admin-data/init.mjs?v=w5'),fetch('./admin-data/plan.json?v=w5',{cache:'no-store'})]);
    const template=await response.json();
    if(id!==revision)return;
    plan=buildPlan(template,wallet.account);
    for(const kind of Object.keys(buttons))$(kind+'Address').textContent=plan[kind].address;
    let collection=await contractStatus(plan,'collection',apiKey());
    if(id!==revision)return;
    if(collection===null&&plan.previous){
      if(!apiKey())await new Promise(resolve=>setTimeout(resolve,1200));
      if(id!==revision)return;
      const previous=await contractStatus(plan,'previous',apiKey());
      if(id!==revision)return;
      if(previous!==null){
        collection=previous;
        plan.collection=plan.previous;
        $('collectionAddress').textContent=plan.collection.address;
      }
    }
    if(!apiKey())await new Promise(resolve=>setTimeout(resolve,1200));
    if(id!==revision)return;
    const generator=await contractStatus(plan,'generator',apiKey());
    if(id!==revision)return;
    if(Number.isInteger(generator)&&generator<457&&!manualCount(plan,generator,1)){
      model??=await weights(plan);
      if(id!==revision)return;
      const messages=manualPair(plan,base64(model.subarray(plan.offsets[generator],plan.offsets[generator+1])));
      if(!apiKey())await new Promise(resolve=>setTimeout(resolve,1200));
      if(id!==revision)return;
      const step=Number(await active(plan,messages[0].address,apiKey()));
      if(id!==revision)return;
      pair={step,messages};
    }
    checked={collection,generator};
    if(collection!==null){
      const legacy=plan.collection===plan.previous;
      $('legacyNote').hidden=!legacy;
      editor.hidden=legacy;
    }
    renderAdmin();
    say(pending('collection')||pending('generator')?'pending':collection&&generator===457?'confirmed':'');
    loadBalances(id);
  }catch{if(id===revision)say('checkFailed')}
  finally{if(id===revision)$('refresh').disabled=false}
}
$('refresh').onclick=checkAdmin;
$('copy').onclick=async()=>{
  try{await navigator.clipboard.writeText(plan.collection.address);say('copied')}
  catch{$('adminStatus').textContent=plan.collection.address}
};
for(const [kind,button] of Object.entries(buttons))button.onclick=async()=>{
  if(busy||button.disabled||!isOwner(plan,wallet?.account))return;
  const id=revision,state=checked[kind],current=plan,batch=batchSize();
  busy=true;
  $('refresh').disabled=$('multi').disabled=true;
  renderAdmin();
  say('checking');
  let signing=false;
  try{
    if(state!==null)model??=await weights(current);
    const latest=await contractStatus(current,kind,apiKey());
    if(id!==revision||latest!==state||!isOwner(current,wallet?.account))throw Error('Recheck');
    const tag=progressTag(kind,state);
    let tx;
    if(pair&&kind==='generator'){
      const {step,messages}=pair;
      if(!apiKey())await new Promise(resolve=>setTimeout(resolve,1200));
      if(id!==revision||Number(await active(current,messages[0].address,apiKey()))!==step
         ||id!==revision||!isOwner(current,wallet?.account))throw Error('Recheck');
      tx={from:current.owner,network:current.network,validUntil:Math.floor(Date.now()/1000)+300,messages:[messages[step]]};
    }else tx=request(current,wallet.account,kind,latest,model,batch);
    signing=true;
    $('admin').close();
    await ui.sendTransaction(tx);
    localStorage.setItem('sent-'+current[kind].address,tag+'/'+(tx.validUntil*1000));
    notify('pending');
  }catch{if(signing)notify('canceled');else if(id===revision)say('checkFailed')}
  finally{
    busy=false;
    $('multi').disabled=$('refresh').disabled=false;
    checked={};
    renderAdmin();
    if(signing&&wallet&&!document.querySelector('dialog[open]')){
      await new Promise(resolve=>setTimeout(resolve,700));
      if(wallet&&!document.querySelector('dialog[open]'))openAdmin();
    }
  }
};
translate();
try{init()}catch{notify('error')}
