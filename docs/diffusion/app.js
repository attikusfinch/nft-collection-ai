'use strict';
// Names and order match fusion/demo/lang.cjs. The parity test checks both locales.
const vocab={"ru":{"names":["Окрас","На голове","Фон","Ракурс","На шее","Стиль"],"labels":[["Белый","Чёрный","Рыжий","Серый"],["Без убора","Корона","Очки","Волшебник","Ковбой","Повар","Наушники","Пират","Колпак Санты","Венок","Цилиндр","Шапка"],["Космос","Пляж","Розы","Библиотека","Снег","Подсолнухи","Тыквы","Неоновый город"],["Анфас","Влево","Вправо","С наклоном","Вверх"],["Без украшений","Шарф","Бабочка","Колокольчик","Жемчуг","Бандана","Леи","Кулон"],["Иллюстрация","Фото"]]},"en":{"names":["Coat","Headwear","Setting","View","Neckwear","Style"],"labels":[["White","Black","Ginger","Silver"],["None","Crown","Glasses","Wizard","Cowboy","Chef","Headphones","Pirate","Santa hat","Wreath","Top hat","Beanie"],["Space","Beach","Roses","Library","Snow","Sunflowers","Pumpkins","Neon city"],["Front","Left","Right","Tilted","Up"],["None","Scarf","Bow tie","Bell","Pearls","Bandana","Flower lei","Pendant"],["Illustration","Photo"]]}};
const messages={
  en:{lead:'From noise to',accent:'kitten',subtitle:'Four steps turn noise into a portrait. Pick a frame to see what the model drew along the way.',
    draw:'Draw kitten',surprise:'Surprise me',random:'Random',seedName:'Seed',roll:'New seed',play:'Replay steps',save:'Download PNG',
    privacy:'Drawn on this device',loading:'Loading the model…',busy:'Drawing…',noise:'Noise',step:'Step',done:'Final kitten',
    edit:'Change a trait or the seed, then draw again.',invalid:'Enter a whole number from 0 to 18446744073709551615.',
    chooseLabel:'Choose model',plane:'Channel',local:'Open scd3.bin or scd2.bin from the model folder.',error:'Could not load the four-step model. Choose its .bin file.',failed:'Could not draw. Try again.',
    context:'This browser requires HTTPS or localhost for Web Crypto.'},
  ru:{lead:'Из шума в',accent:'котёнка',subtitle:'За четыре шага шум превращается в портрет. Нажмите на кадр, чтобы рассмотреть каждый этап.',
    draw:'Нарисовать',surprise:'Случайный',random:'Случайно',seedName:'Сид',roll:'Новый сид',play:'Повторить шаги',save:'Скачать PNG',
    privacy:'Рисуем на вашем устройстве',loading:'Загружаем модель…',busy:'Рисуем…',noise:'Шум',step:'Шаг',done:'Готово',
    edit:'Измените признаки или сид и нарисуйте снова.',invalid:'Целое число от 0 до 18446744073709551615.',
    chooseLabel:'Выбрать модель',plane:'Канал',local:'Откройте scd3.bin или scd2.bin из папки model.',error:'Не удалось загрузить модель. Выберите файл .bin.',failed:'Не удалось нарисовать. Попробуйте снова.',
    context:'Для работы Web Crypto требуется HTTPS или localhost.'}
};
const $=id=>document.getElementById(id);
const controls=document.querySelector('fieldset');
const randomInt=n=>{
  const limit=256-256%n;
  let v;
  do{v=crypto.getRandomValues(new Uint8Array(1))[0];}while(v>=limit);
  return v%n;
};
const newSeed=()=>crypto.getRandomValues(new BigUint64Array(1))[0].toString();
let lang=navigator.language.toLowerCase().startsWith('ru')?'ru':'en';
let state='loading',worker,current=-1,frames=[],active,clock,playing=false,magic='';
const initial=[2,1,0,0,2,0];
const fields=initial.map((id,i)=>{
  const label=document.createElement('label'),name=document.createElement('span');
  const select=document.createElement('select');
  select.name='trait'+i;
  for(let j=0;j<vocab.en.labels[i].length;j++)select.add(new Option('',String(j)));
  select.add(new Option('','random'));
  select.value=String(id);
  label.append(name,select);$('fields').append(label);
  return select;
});
$('seed').value='512';
const thumbs=Array.from({length:5},(_,i)=>{
  const b=document.createElement('button'),c=document.createElement('canvas');
  c.width=c.height=128;
  if(i===0)c.className='noise';
  b.disabled=true;b.append(c,document.createElement('span'));
  b.onclick=()=>{stop();show(i);};
  $('frames').append(b);
  return b;
});
function translate(){
  const m=messages[lang];
  document.documentElement.lang=lang;
  document.title='Studio Cats · '+m.lead+' '+m.accent;
  for(const key of ['lead','accent','subtitle','privacy','seedName','chooseLabel'])$(key).textContent=m[key];
  for(const key of ['roll','draw','surprise','play','save'])$(key).querySelector('span').textContent=m[key];
  for(const key of ['ru','en'])$(key).setAttribute('aria-pressed',String(key===lang));
  fields.forEach((select,i)=>{
    select.previousElementSibling.textContent=vocab[lang].names[i];
    Array.from(select.options,(option,j)=>option.textContent=vocab[lang].labels[i][j]??m.random);
  });
  thumbs.forEach((btn,i)=>btn.lastChild.textContent=i?m.step+' '+i:m.noise);
  update();
}
function update(){
  const m=messages[lang],ready=state==='ready';
  controls.disabled=!ready&&state!=='failed';
  $('load').hidden=current>=0;
  $('message').textContent=m[state]||'';
  $('choose').hidden=!['local','error'].includes(state);
  $('switchModel').hidden=!ready&&state!=='failed';
  $('switchModel').textContent=magic+' · '+m.chooseLabel;
  $('planeName').textContent=m.plane;
  const fineNoise=current===0&&frames[0]?.planes;
  $('plane').hidden=!fineNoise||playing;
  $('hint').textContent=ready?m.edit:state==='busy'||state==='failed'?m[state]:'';
  $('play').disabled=$('save').disabled=!ready;
  const title=current===4?m.done:current>0?m.step+' '+current:current===0?m.noise:'';
  $('stage').textContent=title+(fineNoise?' · 16×16':'');
  $('portrait').setAttribute('aria-label',active?title+' · '+active.traits.map((v,i)=>vocab[lang].labels[i][v]).join(', '):title);
}
function paint(canvas,frame){
  canvas.width=canvas.height=frame.size;
  canvas.getContext('2d').putImageData(new ImageData(frame.pixels,frame.size,frame.size),0,0);
}
function show(index){
  current=index;
  paint($('portrait'),frames[index]);
  $('portrait').classList.toggle('noise',index===0);
  thumbs.forEach((b,i)=>b.setAttribute('aria-pressed',String(i===index)));
  update();
}
function channel(){
  const f=frames[0];
  if(!f?.planes)return;
  const n=Number($('planeNumber').value);
  $('planeValue').value=n+' / '+f.planes;
  for(let i=0;i<256;i++){
    const v=f.noise[i*f.planes+n-1];
    f.pixels.fill(Math.round(v*255/63),4*i,4*i+3);
  }
  paint(thumbs[0].firstChild,f);
  if(current===0)paint($('portrait'),f);
}
$('planeNumber').oninput=channel;
function stop(){playing=false;clearTimeout(clock);}
function replay(){
  stop();playing=true;
  let index=0;
  function tick(){
    if(!playing)return;
    if(frames[index])show(index++);
    if(index===5){stop();return;}
    clock=setTimeout(tick,frames[index-1]?320:55);
  }
  tick();
}
function draw(){
  const seed=$('seed');
  if(!/^\d{1,20}$/.test(seed.value)||BigInt(seed.value)>0xffffffffffffffffn){
    seed.setCustomValidity(messages[lang].invalid);seed.reportValidity();return;
  }
  for(const s of fields)if(s.value==='random')s.selectedIndex=randomInt(s.options.length-1);
  active={type:'draw',seed:BigInt(seed.value).toString(),traits:fields.map(s=>s.selectedIndex)};
  stop();frames=[];current=-1;state='busy';
  thumbs.forEach(b=>{b.disabled=true;b.firstChild.width=128;b.removeAttribute('aria-pressed');});
  update();
  worker.postMessage(active);
}
function receive({data}){
  if(data.type==='ready'){
    magic=data.magic;
    // A file switch can happen mid-edit. Reuse the last valid draw.
    const seed=$('seed');
    if(!/^\d{1,20}$/.test(seed.value)||BigInt(seed.value)>0xffffffffffffffffn)
      seed.value=active?.seed??'512';
    seed.setCustomValidity('');
    draw();return;
  }
  if(data.type==='error'){
    stop();state=data.stage==='load'?'error':'failed';
    console.error(data.message);update();return;
  }
  if(data.type!=='frame')return;
  const i=data.index;
  frames[i]=data;
  if(!i&&data.planes){
    $('planeNumber').max=data.planes;
    $('planeNumber').value=1;
    channel();
  }
  paint(thumbs[i].firstChild,data);
  if(!i&&!matchMedia('(prefers-reduced-motion: reduce)').matches)replay();
  if(i===4){
    state='ready';thumbs.forEach(b=>b.disabled=false);
    if(!playing)show(4);
    update();
  }
}
function connect(bytes){
  if(worker)worker.terminate();
  stop();current=-1;frames=[];state='loading';
  thumbs.forEach(b=>{b.disabled=true;b.firstChild.width=128;});
  $('portrait').width=128;
  update();
  if(bytes){
    const source=SCD3.workerSource()+'\n('+startStudio.toString()+')();';
    const url=URL.createObjectURL(new Blob([source],{type:'text/javascript'}));
    worker=new Worker(url);URL.revokeObjectURL(url);
  }else worker=new Worker('worker.js?v=9df6461d');
  worker.onmessage=receive;
  worker.onerror=()=>{stop();state='error';current=-1;update();};
  worker.postMessage({type:'load',bytes},bytes?[bytes]:[]);
}
async function localModel(){
  const file=$('file').files[0];
  if(!file)return;
  try {
    if(!window.SCD3)await new Promise((resolve,reject)=>{
      const s=document.createElement('script');
      s.src='infer.js?v=9df6461d';s.onload=resolve;s.onerror=reject;document.head.append(s);
    });
    connect(await file.arrayBuffer());
  }catch{state='error';update();}
  $('file').value='';
}
$('file').onchange=localModel;
$('switchModel').onclick=()=>$('file').click();
$('seed').oninput=()=>$('seed').setCustomValidity('');
$('roll').onclick=()=>{$('seed').setCustomValidity('');$('seed').value=newSeed();draw();};
$('surprise').onclick=()=>{
  fields.forEach(s=>s.value='random');
  $('roll').onclick();
};
$('play').onclick=replay;
document.querySelector('form').onsubmit=e=>{e.preventDefault();draw();};
for(const key of ['en','ru'])$(key).onclick=()=>{lang=key;translate();};
$('save').onclick=()=>{
  const canvas=document.createElement('canvas');
  paint(canvas,frames[4]);
  const link=document.createElement('a');
  link.href=canvas.toDataURL('image/png');link.download='studio-cat-'+active.seed+'.png';
  link.click();
};
for(let i=0;i<148;i++){
  const star=document.createElement('i'),bright=i%11===0;
  if(bright)star.className='bright';
  const size=bright?8+Math.random()*14:1+Math.random()*2;
  const left=bright?(i%2?1+Math.random()*3:96+Math.random()*3):Math.random()*100;
  star.style.cssText='top:'+Math.random()*100+'%;left:'+left+'%;width:'+size+'px;height:'+size+'px;opacity:'+(bright ? .75 : .12+Math.random()*.33);
  $('stars').append(star);
}
translate();
if(!crypto.subtle){state='context';update();}
else if(location.protocol==='file:'){state='local';update();}
else try{connect();}catch{state='error';update();}
