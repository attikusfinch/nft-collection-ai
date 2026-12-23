const {load}=require('./core.cjs');
const byId=id=>document.getElementById(id);
const node=(tag,content,parent)=>{
  const el=document.createElement(tag);
  if(content!==null)el.textContent=content;
  parent.append(el);
  return el;
};
const scenes=['Лежит','Сидит','Стоит','На Луне','За обедом',null,'Пират','Повар','Диджей',
  'В библиотеке','В корзине цветов','В снегу','Корона рассвета','Звёздный маг',
  'На орбите','Подсолнухи','Ковбой','Ночь тыкв','Учёный','Розовый сад','Замок из коробок'];
const {queue,sales,models}=JSON.parse(byId('pack').textContent);
byId('pack').remove();
const scene=byId('scene'),coat=byId('coat'),sample=byId('sample'),seed=byId('seed');
const zoom=byId('zoom'),target=byId('target'),slider=byId('slider'),error=byId('error');
const money=value=>value.replace('.',',');
const surfaces=[];
let serial=0;
function bind(){
  for(const [id,label] of scenes.entries())if(label)scene.add(new Option(label,id));
  scene.value='6';
  for(let i=1;i<=64;i++)sample.add(new Option(i+' / 64',i-1));
  sample.add(new Option('Свой',-1));
  for(const [i,s] of sales.entries()){
    const fig=node('figure',null,byId('prints'));
    const button=node('button',null,fig);
    button.type='button';
    button.disabled=true;
    button.setAttribute('aria-label','Сравнить с увеличением, '+s.name);
    const canvas=node('canvas',null,button);
    canvas.width=canvas.height=128;
    const caption=node('figcaption',null,fig);
    node('b',s.name,caption);
    node('small',s.format,caption);
    surfaces.push(canvas);
    if(i>0)target.add(new Option(s.name,i));
    button.onclick=()=>{
      target.value=String(i||2);
      slider.value='50';
      compare();
      zoom.showModal();
      slider.focus();
    };
    const tr=node('tr',null,byId('rows'));
    node('th',s.name,tr).scope='row';
    for(const value of [s.spent,s.fees,s.item,s.collection])node('td',money(value),tr);
    node('td',s.generatorSteps,tr);
    node('p',s.name+' · В NFT '+money(s.item)+' TON, в коллекции '+money(s.collection)+' TON. Шагов TVM — '+s.generatorSteps+'.',byId('breakdown'));
    node('p',s.name+' · Тема '+s.theme+', seed '+s.seed+', газ генератора '+s.gas.toLocaleString('ru-RU')+'.',byId('observations'));
  }
}
function compare(){
  byId('left').getContext('2d').drawImage(surfaces[0],0,0);
  byId('right').getContext('2d').drawImage(surfaces[Number(target.value)],0,0);
  byId('compare').style.setProperty('--cut',slider.value+'%');
  slider.setAttribute('aria-valuetext',slider.value+'% Prism');
}

async function start(){
  bind();
  if(!globalThis.DecompressionStream)throw Error('Нужен браузер с поддержкой DecompressionStream.');
  const render=await load(models);
  models.length=0;
  const theme=()=>3*Number(scene.value)+Number(coat.value);
  const row=()=>queue[theme()>=18?theme()-3:theme()];
  let last=0;
  async function refresh(){
    const generation=++serial;
    error.textContent='';
    if(!seed.validity.valid){
      byId('status').textContent='Оставил предыдущий кадр';
      error.textContent='Введите целое число от 0 до 524287.';
      return;
    }
    const n=Number(seed.value),t=theme();
    const index=row().indexOf(n);
    sample.value=String(index);
    if(index>=0)last=index;
    byId('prints').setAttribute('aria-busy','true');
    const bitmaps=[];
    try{
      const output=render(t,n);
      for(const bytes of output.slice(3)){
        const blob=new Blob([bytes],{type:'image/jpeg'});
        if(globalThis.createImageBitmap)bitmaps.push(await createImageBitmap(blob));
        else{
          const bitmap=new Image(),url=URL.createObjectURL(blob);
          try{bitmap.src=url;await bitmap.decode();}finally{URL.revokeObjectURL(url);}
          bitmaps.push(bitmap);
        }
        if(serial!==generation)return;
      }
      for(let i=0;i<3;i++)surfaces[i].getContext('2d').putImageData(new ImageData(output[i],128,128),0,0);
      bitmaps.forEach((bitmap,i)=>surfaces[3+i].getContext('2d').drawImage(bitmap,0,0));
      byId('status').textContent=scenes[Number(scene.value)]+' · '+coat.selectedOptions[0].text+' · seed '+n;
      for(const canvas of surfaces)canvas.parentElement.disabled=false;
    }catch(e){
      if(serial===generation){
        error.textContent='Кадр не рассчитан. Выберите другой вариант или откройте файл заново.';
        byId('status').textContent='Не удалось обновить снимки';
        console.error(e);
      }
    }finally{
      for(const bitmap of bitmaps)bitmap.close?.();
      if(serial===generation)byId('prints').setAttribute('aria-busy','false');
    }
  }
  const fixed=i=>{seed.value=row()[(i+64)%64];return refresh();};
  scene.onchange=coat.onchange=()=>Number(sample.value)>=0?fixed(Number(sample.value)):refresh();
  sample.onchange=()=>{if(Number(sample.value)<0){seed.select();seed.focus();}else fixed(Number(sample.value));};
  seed.onchange=refresh;
  seed.onkeydown=e=>{if(e.key==='Enter'){e.preventDefault();refresh();}};
  byId('back').onclick=()=>fixed(last-1);
  byId('next').onclick=()=>fixed(last+1);
  byId('random').onclick=()=>{
    let n=Number(seed.value);
    while(n===Number(seed.value))n=crypto.getRandomValues(new Uint32Array(1))[0]&524287;
    seed.value=n;
    refresh();
  };
  slider.oninput=target.onchange=compare;
  await fixed(0);
  byId('controls').disabled=false;
}
start().catch(e=>{
  byId('status').textContent='Не удалось открыть модели';
  byId('prints').setAttribute('aria-busy','false');
  error.textContent='Скачайте HTML целиком и откройте его в современной версии браузера. '+e.message;
  console.error(e);
});
