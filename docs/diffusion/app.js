'use strict';
const messages={
  en:{heading:'Draw a kitten from noise',again:'Another like this',surprise:'Random kitten',save:'Save picture',mint:'Mint NFT',other:'RU',
    replay:'Show how it was drawn',traits:'Traits',loading:'Loading the model…',failed:'Could not draw. Try again.',
    local:'Open scd3.bin or scd2.bin from the model folder.',error:'Could not load the model. Check the connection and reload the page, or choose its .bin file.',
    chooseLabel:'Choose model',context:'This browser requires HTTPS or localhost for Web Crypto.'},
  ru:{heading:'Нарисуй котёнка из шума',again:'Ещё такой же',surprise:'Случайный котёнок',save:'Скачать картинку',mint:'Выпустить NFT',other:'EN',
    replay:'Показать, как он рисовался',traits:'Признаки',loading:'Загружаем модель…',failed:'Не удалось нарисовать. Попробуй ещё раз.',
    local:'Открой scd3.bin или scd2.bin из папки model.',error:'Модель не загрузилась. Проверь интернет и обнови страницу или выбери файл .bin.',
    chooseLabel:'Выбрать модель',context:'Для работы Web Crypto требуется HTTPS или localhost.'}
};
const $=id=>document.getElementById(id);
const randomInt=n=>{
  const limit=256-256%n;
  let v;
  do{v=crypto.getRandomValues(new Uint8Array(1))[0];}while(v>=limit);
  return v%n;
};
const newSeed=()=>crypto.getRandomValues(new BigUint64Array(1))[0].toString();
const wait=ms=>new Promise(resolve=>setTimeout(resolve,ms));
let lang=navigator.language.toLowerCase().startsWith('ru')?'ru':'en';
// The first picture ships with the page: assets/first.png is this drawing.
let kitten={traits:[2,2,2,0,4,0],seed:'3034'};
let worker,ready=false,drawing=false,wanted=null,note='',frames=[],inbox=[],wake;
const picker=Traits.picker({tabs:$('tabs'),strip:$('strip'),values:kitten.traits.slice(),
  change:values=>draw({traits:values.slice(),seed:kitten.seed})});

function render(){
  const m=messages[lang],title=Traits.nickname(kitten.traits,lang);
  document.body.dataset.bg=kitten.traits[2];
  $('name').textContent=title;
  $('portrait').setAttribute('aria-label',title+'. '+Traits.describe(kitten.traits,lang));
  $('status').textContent=m[note]||'';
  $('choose').hidden=!['local','error'].includes(note);
}
function translate(){
  const m=messages[lang];
  document.documentElement.lang=lang;
  document.title='Studio Cats · '+m.heading;
  for(const key of ['heading','again','surprise','save','mint','chooseLabel'])$(key).textContent=m[key];
  $('lang').textContent=m.other;$('lang').lang=lang==='ru'?'en':'ru';
  $('lang').ariaLabel=lang==='ru'?'English':'Русский';
  $('sticker').title=m.replay;$('dock').ariaLabel=m.traits;
  picker.translate(lang);render();
}

// Pixels switch over in random order, so each step dissolves into the next.
const small=document.createElement('canvas');small.width=small.height=128;
const pen=small.getContext('2d',{willReadFrequently:true}),live=pen.createImageData(128,128);
const threshold=Float32Array.from({length:16384},Math.random);
let motion=0;
live.data.fill(255);
function flush(){
  pen.putImageData(live,0,0);
  const g=$('portrait').getContext('2d');
  g.imageSmoothingQuality='high';g.drawImage(small,0,0,640,640);
}
function paint({size,pixels},ms){
  cancelAnimationFrame(motion);
  const to=new Uint32Array(16384),source=new Uint32Array(pixels.buffer),scale=size/128;
  for(let i=0;i<16384;i++)to[i]=source[Math.floor((i>>7)*scale)*size+Math.floor((i&127)*scale)];
  const shown=new Uint32Array(live.data.buffer),start=performance.now();
  if(!ms||Traits.calm.matches||document.hidden){shown.set(to);flush();return;}
  const tick=now=>{
    const part=(now-start)/ms;
    for(let i=0;i<16384;i++)if(threshold[i]<=part)shown[i]=to[i];
    flush();
    if(part<1)motion=requestAnimationFrame(tick);
  };
  motion=requestAnimationFrame(tick);
}
async function receive(){
  while(!inbox.length)await new Promise(resolve=>wake=resolve);
  return inbox.shift();
}
async function present(i){
  paint(frames[i],230);
  if(!Traits.calm.matches)await wait(i?250:330);
}
// Only the latest request counts. A newer one cuts the current drawing short.
function draw(next){
  wanted=next;kitten=next;
  if(next.traits.some((v,i)=>v!==picker.values[i]))picker.set(next.traits);
  if(!ready&&(note===''||note==='loading'))note='loading';
  render();pump();
}
async function pump(){
  if(drawing||!ready)return;
  drawing=true;$('sticker').classList.add('drawing');
  while(wanted){
    const job=wanted,next=[];
    wanted=null;inbox=[];
    const from=worker;
    from.postMessage({type:'draw',...job});
    for(let i=0;i<5;i++){
      const frame=await receive();
      if(!frame||from!==worker)break;
      next[i]=frame;
      if(wanted)continue;
      frames[i]=frame;
      await present(i);
    }
    if(ready)note=next.length===5||wanted||from!==worker?'':'failed';
    frames=next.length===5?next:[];
  }
  drawing=false;$('sticker').classList.remove('drawing');render();
}
async function replay(){
  if(drawing)return;
  if(frames.length<5){draw(kitten);return;}
  drawing=true;$('sticker').classList.add('drawing');
  for(let i=0;i<5&&!wanted;i++){await present(i);if(!Traits.calm.matches)await wait(170);}
  drawing=false;$('sticker').classList.remove('drawing');
  if(wanted)pump();
}
function deliver(message){inbox.push(message);wake?.();}
function broken(){ready=false;note='error';deliver(null);render();}
function connect(bytes){
  worker?.terminate();
  ready=false;deliver(null);
  if(bytes){
    const source=SCD3.workerSource()+'\n('+startStudio.toString()+')();';
    const url=URL.createObjectURL(new Blob([source],{type:'text/javascript'}));
    worker=new Worker(url);URL.revokeObjectURL(url);
    note='loading';
  }else worker=new Worker('worker.js?v=c682fada');
  worker.onmessage=({data})=>{
    if(data.type==='ready'){ready=true;note='';draw(wanted??kitten);}
    else if(data.type==='frame')deliver(data);
    else if(data.stage==='load'){console.error(data.message);broken();}
    else {console.error(data.message);deliver(null);}
  };
  worker.onerror=broken;
  worker.postMessage({type:'load',bytes},bytes?[bytes]:[]);
  render();
}
const script=src=>new Promise((resolve,reject)=>{
  const s=document.createElement('script');
  s.src=src;s.onload=resolve;s.onerror=reject;document.head.append(s);
});
$('file').onchange=async()=>{
  const file=$('file').files[0];
  if(!file)return;
  try{
    if(!window.SCD3)await script('infer.js?v=c682fada');
    if(!window.startStudio)await script('worker.js');
    connect(await file.arrayBuffer());
  }catch(error){console.error(error);note='error';render();}
  $('file').value='';
};
$('sticker').onclick=replay;
$('again').onclick=()=>draw({traits:kitten.traits.slice(),seed:newSeed()});
// One in six surprises is a photo, the rest are illustrations.
$('surprise').onclick=()=>draw({seed:newSeed(),
  traits:Traits.vocab.en.labels.map((list,i)=>i===5?Number(randomInt(6)===0):randomInt(list.length))});
$('save').onclick=()=>{
  const link=document.createElement('a');
  if(frames.length===5&&!drawing){
    const canvas=document.createElement('canvas');canvas.width=canvas.height=128;
    canvas.getContext('2d').putImageData(new ImageData(frames[4].pixels,128,128),0,0);
    link.href=canvas.toDataURL('image/png');
  }else if(!ready&&kitten.seed==='3034'&&!wanted)link.href='assets/first.png';
  else return;
  link.download='studio-cat-'+kitten.seed+'.png';link.click();
};
$('lang').onclick=()=>{lang=lang==='ru'?'en':'ru';translate();};
translate();
const first=new Image();
first.onload=()=>{
  if(frames.length)return;
  pen.drawImage(first,0,0);
  const g=$('portrait').getContext('2d');
  g.imageSmoothingQuality='high';g.drawImage(small,0,0,640,640);
  try{live.data.set(pen.getImageData(0,0,128,128).data);}catch{} // file: pages may not read images
};
first.src='assets/first.png';
if(!crypto.subtle)note='context';
else if(location.protocol==='file:')note='local';
else connect();
render();
