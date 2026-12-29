'use strict';
// Trait names, nicknames and the picture picker. The studio and the
// testnet mint page share this file.
(()=>{
// Names and order match fusion/demo/lang.cjs. The parity test checks both locales.
const vocab={"ru":{"names":["Окрас","На голове","Фон","Ракурс","На шее","Стиль"],"labels":[["Белый","Чёрный","Рыжий","Серый"],["Без убора","Корона","Очки","Волшебник","Ковбой","Повар","Наушники","Пират","Колпак Санты","Венок","Цилиндр","Шапка"],["Космос","Пляж","Розы","Библиотека","Снег","Подсолнухи","Тыквы","Неоновый город"],["Анфас","Влево","Вправо","С наклоном","Вверх"],["Без украшений","Шарф","Бабочка","Колокольчик","Жемчуг","Бандана","Леи","Кулон"],["Иллюстрация","Фото"]]},"en":{"names":["Coat","Headwear","Setting","View","Neckwear","Style"],"labels":[["White","Black","Ginger","Silver"],["None","Crown","Glasses","Wizard","Cowboy","Chef","Headphones","Pirate","Santa hat","Wreath","Top hat","Beanie"],["Space","Beach","Roses","Library","Snow","Sunflowers","Pumpkins","Neon city"],["Front","Left","Right","Tilted","Up"],["None","Scarf","Bow tie","Bell","Pearls","Bandana","Flower lei","Pendant"],["Illustration","Photo"]]}};
const who={
  ru:['котёнок','король','умник','волшебник','ковбой','повар','диджей','пират','Санта','романтик','джентльмен','лыжник'],
  en:['kitten','king','bookworm','wizard','cowboy','chef','DJ','pirate','Santa','romantic','gentleman','skier']
};
const any={ru:'Случайно',en:'Random'};
const order=[0,1,4,2,3,5];
const calm=matchMedia('(prefers-reduced-motion: reduce)');
const nickname=(traits,lang)=>vocab[lang].labels[0][traits[0]]+' '+who[lang][traits[1]];
const describe=(traits,lang)=>traits.map((v,i)=>vocab[lang].labels[i][v]).join(', ');

// values holds one index per trait. With random:true, -1 leaves it to chance.
function picker({tabs,strip,values,random=false,change}){
  let group=1,lang='en';
  const buttons=order.map(g=>{
    const b=document.createElement('button');
    b.type='button';b.onclick=()=>{group=g;fill();};
    tabs.append(b);
    return b;
  });
  function center(smooth){
    const o=strip.querySelector(':checked')?.parentNode;
    if(o)strip.scrollTo({left:o.offsetLeft-(strip.clientWidth-o.offsetWidth)/2,behavior:smooth&&!calm.matches?'smooth':'auto'});
  }
  function fill(){
    const labels=vocab[lang].labels[group];
    buttons.forEach((b,i)=>{b.textContent=vocab[lang].names[order[i]];b.setAttribute('aria-pressed',String(order[i]===group));});
    strip.setAttribute('aria-label',vocab[lang].names[group]);
    strip.replaceChildren(...[...random?[-1]:[],...labels.keys()].map(v=>{
      const label=document.createElement('label'),input=document.createElement('input');
      const picture=document.createElement('i'),name=document.createElement('span');
      label.className='opt';
      input.type='radio';input.name='trait'+group;input.value=v;input.checked=values[group]===v;
      input.onchange=()=>{values[group]=v;change?.(values);};
      if(v<0){picture.className='any';picture.textContent='?';}
      else picture.style.backgroundPosition=v/11*100+'% '+group/5*100+'%';
      name.textContent=v<0?any[lang]:labels[v];
      label.append(input,picture,name);
      return label;
    }));
    center(false);
  }
  return {
    values,
    set(next){
      next.forEach((v,i)=>values[i]=v);
      for(const input of strip.querySelectorAll('input'))input.checked=Number(input.value)===values[group];
      center(true);
    },
    translate(next){lang=next;fill();}
  };
}
globalThis.Traits={vocab,nickname,describe,picker,calm};
})();
