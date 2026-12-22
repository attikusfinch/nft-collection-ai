import { isOwner, contractStatus, weights, request, active, base64, manualCount, profileStack, editRequest, readBalance, withdrawable, withdrawal } from './admin.mjs?v=edition';
import {readSupply,CAP} from './supply.mjs?v=edition';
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
  legacyNote:['Earlier contract without the 3,840 limit. This version has fixed metadata.','Старый контракт без лимита 3 840. В этой версии название и обложка зафиксированы.'],
  versions:['Contract version','Версия контракта'],
  detect:['Auto · prefer limited edition','Авто · приоритет тиражу 3 840'],
  newVersion:['Limited edition · 3,840','Ограниченная · 3 840'],
  oldVersion:['Earlier · editable profile','Прежняя · изменяемый профиль'],
  firstVersion:['Original · fixed profile','Исходная · фиксированный профиль'],
  missingVersion:['Not deployed','Не развёрнута'],
  uncappedNote:['Earlier contract without the 3,840 limit.','Старый контракт без лимита 3 840.'],
  edition:['3,840 NFTs · 64 per scene and coat','3 840 NFT · по 64 на каждый сюжет и окрас'],
  minted:['Minted','Выпущено'],processing:['In progress','В работе'],
  adminNote:['Connect the wallet that will own both contracts. Deployment sends 1.7 GRAM plus fees. A full automatic upload uses a separate 52 GRAM budget, including a fee allowance.','Подключи кошелёк владельца обоих контрактов. Деплой потребует 1,7 GRAM плюс комиссии. На полную автозагрузку заложено ещё 52 GRAM с запасом на комиссии.'],
  collection:['Studio Cats collection','Коллекция Studio Cats'],generator:['Catoclizm generator','Генератор Catoclizm'],
  royalty:['Supporting marketplaces pay 5% of each resale to the owner wallet above.','Маркетплейсы с поддержкой роялти перечисляют 5% от каждой перепродажи на кошелёк владельца, указанный выше.'],
  funds:['Upload all 457 pages at 0.085 GRAM each before sharing the collection. Paid minting on the website requires separate setup.','До публикации загрузи 457 частей модели по 0,085 GRAM. Минт на сайте включается отдельно.'],
  keyLabel:['TON Center API key (optional)','API-ключ TON Center (необязательно)'],
  keyNote:['Sent only to TON Center. Cleared on disconnect or when you leave.','Только для TON Center. Очищается при отключении кошелька или уходе со страницы.'],
  autoTitle:['Automatic upload with W5','Автозагрузка через W5'],
  autoInfo:['Fund a separate W5 once via TON Connect. This tab signs the upload packets. No seed phrase needed.','Пополни отдельный W5 через TON Connect. Вкладка сама подпишет пакеты. Сид-фраза не нужна.'],
  openW5:['Open uploader','Открыть загрузчик'],
  recoverW5:['Recover W5 balance','Вернуть остаток с W5'],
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
  gallery:['Gallery','Галерея'],connect:['Connect Wallet','Подключить кошелёк'],
  disconnect:['Disconnect','Отключить'],ownerTitle:['Owner wallet','Кошелёк владельца'],
  error:['Could not connect. Check your wallet and try again.','Не удалось подключиться. Проверь кошелёк и попробуй ещё раз.'],
  canceled:['No confirmation received. Check your wallet before retrying.','Подтверждения нет. Проверь кошелёк перед повторной попыткой.'],
};
let lang=localStorage.getItem('studio-language')==='ru'?1:0;
let ui,wallet,notice,busy=false;
const t=k=>strings[k][lang];
function translate(){
  document.documentElement.lang=lang?'ru':'en';
  document.title=t('manage')+' · Studio Cats';
  $('lang').textContent=lang?'RU':'EN';
  $('lang').ariaLabel=lang?'Switch to English':'Переключить на русский';
  for(const el of document.querySelectorAll('[data-t]'))el.textContent=t(el.dataset.t);
  if(ui)ui.uiOptions={language:lang?'ru':'en'};
}
function notify(key){clearTimeout(notice);$('toast').textContent=t(key);$('toast').hidden=false;notice=setTimeout(()=>$('toast').hidden=true,6000)}
function status(){
  autoSession?.checkOwner();
  $('disconnect').hidden=!wallet;
  $('adminConnect').hidden=!!wallet;
  $('adminTools').hidden=!wallet;
  if(!autoSession)resetAdmin();
}
function updateWallet(next){
  if(wallet?.account.address!==next?.account.address||wallet?.account.chain!==next?.account.chain){
    clearKey();$('version').value='auto';
  }
  wallet=next;
  status();
}
function init(){
  const manifestUrl=new URL('tonconnect-manifest.json',document.baseURI).href;
  ui=new TON_CONNECT_UI.TonConnectUI({manifestUrl,language:lang?'ru':'en'});
  ui.onStatusChange(updateWallet,()=>notify('error'));
  ui.connectionRestored.then(()=>{if(ui.wallet!==wallet)updateWallet(ui.wallet)}).catch(()=>notify('error'));
}
$('adminConnect').onclick=async()=>{try{if(!ui)init();await ui.openModal()}catch{notify('error')}};
$('disconnect').onclick=async()=>{try{await ui.disconnect()}catch{notify('error')}};
$('lang').onclick=()=>{
  if(busy)return;
  lang=1-lang;
  localStorage.setItem('studio-language',lang?'ru':'en');
  translate();status();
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
  $('edition').hidden=true;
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
    const {readProfile}=await import('./admin-data/init.mjs?v=edition');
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
  const {profileBody}=await import('./admin-data/init.mjs?v=edition');
  if(id!==profileRevision||busy||!editor.open)return;
  let tx;
  try{
    const query=crypto.getRandomValues(new BigUint64Array(1))[0];
    const body=profileBody($('profileName').value,$('profileImage').value,query);
    tx=editRequest(plan,wallet.account,body);
  }catch{$('profileStatus').textContent=t('profileInvalid');return}
  busy=true;
  $('saveProfile').disabled=true;
  try{await ui.sendTransaction(tx);notify('pending')}
  catch{notify('canceled')}
  finally{busy=false;status()}
};
const apiKey=()=>$('centerKey').value.trim();
function clearKey(){$('centerKey').value=''}
window.addEventListener('pagehide',clearKey);
$('centerKey').onkeydown=e=>{if(e.key==='Enter'&&!busy)checkAdmin()};
let autoSession;
$('openW5').onclick=async()=>{
  if(busy||!isOwner(plan,wallet?.account)||$('openW5').disabled)return;
  const id=revision;
  busy=true;
  renderAdmin();
  try{
    const {openUploader}=await import('./uploader.mjs?v=browser5');
    if(id!==revision||!isOwner(plan,wallet?.account))return;
    const session=openUploader({plan,count:checked.generator,key:apiKey(),ui,lang,grams,
      current:()=>wallet?.account,weights,isOwner});
    autoSession=session;
    $('admin').hidden=true;
    $('lang').disabled=true;
    window.scrollTo({top:0,behavior:'instant'});
    await session.closed;
  }catch{notify('error')}
  finally{
    autoSession=null;
    busy=false;
    $('lang').disabled=false;
    $('admin').hidden=false;
    status();
  }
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
  let signing=false;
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
    await ui.sendTransaction(tx);
    awaitingPayout.set(current[kind].address,{balance,until:tx.validUntil*1000});
    notify('pending');
  }catch{
    if(signing)notify('canceled');
    else if(id===revision){balances[kind]=null;say('checkFailed')}
  }finally{
    busy=false;
    $('refresh').disabled=false;
    if(signing||id!==revision)status();else renderAdmin();
  }
};
function resetAdmin(){
  revision++;
  clearProfile();
  plan=null;
  checked={};
  $('owner').textContent=wallet?TON_CONNECT_UI.toUserFriendlyAddress(wallet.account.address,wallet.account.chain==='-3'):'';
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
  $('w5Panel').hidden=!Number.isInteger(generator);
  $('openW5').disabled=busy||pending('generator')||!!pair?.step;
  $('openW5').textContent=t(ready?'recoverW5':'openW5');
  $('w5Panel').querySelector('p').hidden=ready;
  $('uploadProgress').hidden=!Number.isInteger(generator)||ready;
  const historical=!!plan&&(plan.collection===plan.previous||plan.collection===plan.uncapped);
  $('version').disabled=busy;
  buttons.collection.disabled=busy||historical||collection!==null||pending('collection');
  buttons.generator.disabled=busy||generator===undefined||ready||pending('generator');
  buttons.collection.textContent=t(collection===undefined?'inspect':collection===null?(historical?'missingVersion':'newCollection'):'activeCollection');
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
    const [{buildPlan,manualPair},response]=await Promise.all([import('./admin-data/init.mjs?v=edition'),fetch('./admin-data/plan.json?v=edition',{cache:'no-store'})]);
    const template=await response.json();
    if(id!==revision)return;
    plan=buildPlan(template,wallet.account);
    for(const kind of Object.keys(buttons))$(kind+'Address').textContent=plan[kind].address;
    const version=$('version').value;
    const selected=version==='auto'?'collection':version;
    let old=selected!=='collection';
    plan.collection=plan[selected];
    $('collectionAddress').textContent=plan.collection.address;
    let collection=await contractStatus(plan,'collection',apiKey());
    if(id!==revision)return;
    for(const kind of ['uncapped','previous']){
      if(version!=='auto'||collection!==null||!plan[kind])continue;
      if(!apiKey())await new Promise(resolve=>setTimeout(resolve,1200));
      if(id!==revision)return;
      const previous=await contractStatus(plan,kind,apiKey());
      if(id!==revision)return;
      if(previous!==null){
        collection=previous;
        old=true;
        plan.collection=plan[kind];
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
    $('edition').hidden=old;
    $('edition').textContent=t('edition');
    checked={collection,generator};
    if(collection!==null){
      const legacy=plan.collection===plan.previous;
      $('legacyNote').hidden=!old;
      $('legacyNote').textContent=t(legacy?'legacyNote':'uncappedNote');
      editor.hidden=legacy;
    }
    renderAdmin();
    say(pending('collection')||pending('generator')?'pending':collection&&generator===457?'confirmed':'');
    await loadBalances(id);
    if(id!==revision||old||collection===null)return;
    if(!apiKey())await new Promise(resolve=>setTimeout(resolve,1200));
    if(id!==revision)return;
    const stock=await readSupply({network:plan.network,address:plan.collection.address},apiKey()).catch(()=>null);
    if(id===revision&&stock)$('edition').textContent=t('minted')+' '+stock.minted+' / '+CAP+' · '+t('processing')+' '+(stock.ordered-stock.minted);
  }catch{if(id===revision)say('checkFailed')}
  finally{if(id===revision)$('refresh').disabled=false}
}
$('version').onchange=()=>{if(!busy)checkAdmin()};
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
    await ui.sendTransaction(tx);
    localStorage.setItem('sent-'+current[kind].address,tag+'/'+(tx.validUntil*1000));
    notify('pending');
  }catch{if(signing)notify('canceled');else if(id===revision)say('checkFailed')}
  finally{
    busy=false;
    $('multi').disabled=$('refresh').disabled=false;
    checked={};
    renderAdmin();
    status();
  }
};
translate();status();
try{init()}catch{notify('error')}
