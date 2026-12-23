let parse,resolve,describe,factors,russian,options;
const {open,held,seedNumber}=require('./core.cjs');
const {ru,en,errorText}=require('./lang.cjs');
const $=id=>document.getElementById(id);
const make=tag=>document.createElement(tag);
const request=$('request'),seed=$('seed'),axis=$('axis'),strip=$('strip');
const payload=JSON.parse($('data').textContent),receipt=payload.receipt;
let lang='ru';
let words=lang==='ru'?ru:en, net, y, number=512n, revision=0, urls=[], toggles=[], singles=[];
let canonical='';
const lc=()=>lang==='ru'?'ru-RU':'en-US';
const amount=n=>n.toLocaleString(lc());
const name=(i,j)=>{
  if(net.wardrobe){
    const hats=lang==='ru'?['Колпак Санты','Венок из роз','Цилиндр','Вязаная шапка']:
      ['Santa hat','Rose wreath','Top hat','Knit beanie'];
    const neck=lang==='ru'?['Жемчуг','Бандана','Цветочные леи','Кулон']:
      ['Pearls','Bandana','Flower lei','Pendant'];
    if(i===1&&j>=8)return hats[j-8];
    if(i===4&&j>=4)return neck[j-4];
  }
  const s=(lang==='ru'?russian:factors)[i][j]||(lang==='ru'?'без украшений':'none');
  return s[0].toUpperCase()+s.slice(1);
};
function error(input,message) {
  for(const f of [request,seed])f.setAttribute('aria-invalid',String(f===input));
  $('error').hidden=!message;
  $('error').textContent=message||'';
  if(input)input.focus();
}
function count(){
  const n=new TextEncoder().encode(request.value).length;
  $('length').textContent=n+' / 112 '+words.byte;
  $('length').style.color=n>112?'var(--warn)':'';
}
function prompt(){
  canonical=describe(y,lang);
  request.value=canonical;
  count();
}
function sync() {
  for(const [i,el] of toggles.entries())el.value=String(y[i]);
  seed.value=String(number);
}
function translate(){
  document.documentElement.lang=lang;
  $('language').textContent=lang==='ru'?'EN':'RU';
  $('language').lang=lang==='ru'?'en':'ru';
  words=lang==='ru'?ru:en;
  for(const el of document.querySelectorAll('[data-t]'))el.textContent=words[el.dataset.t];
  $('size').textContent=net.size+' × '+net.size+' · '+receipt.format;
  $('bill').textContent=words.receipt(receipt);
  $('modelHash').textContent=payload.sha256;
  const size=factors.slice(0,net.n).reduce((a,f)=>a*f.length,1);
  $('scope').textContent=net.wardrobe?words.wardrobe(amount(size)):words.scope(amount(size),amount(size/8));
  if(payload.trial)$('localStatus').textContent=words.trial;
  const ax=axis.value||'0';
  toggles=[];
  $('fields').replaceChildren();
  axis.replaceChildren(new Option(words.random,'-1'));
  for(let i=0;i<net.n;i++){
    const label=make('label'),title=make('span'),select=make('select');
    title.textContent=words.names[i];
    for(let j=0;j<factors[i].length;j++)select.add(new Option(name(i,j),String(j)));
    select.addEventListener('change',()=>{
      y[i]=Number(select.value);
      axis.value=String(i);
      prompt();update();
    });
    label.append(title,select);
    toggles.push(select);
    $('fields').append(label);
    axis.add(new Option(words.names[i],String(i)));
  }
  axis.value=ax;
  if(!request.value || request.value===canonical)prompt();
  count();sync();
}
function title(labels) {
  if(lang==='ru'){
    const noun=['котёнок','в короне','в очках','волшебник','ковбой','повар','диджей','пират','в колпаке Санты','в венке','в цилиндре','в вязаной шапке'];
    return name(0,labels[0])+' '+noun[labels[1]];
  }
  return name(0,labels[0])+' '+['kitten','king','in glasses','wizard','cowboy','chef','DJ','pirate','kitten in a Santa hat','kitten in a rose wreath','kitten in a top hat','kitten in a beanie'][labels[1]];
}
function path(params) {
  return URL.createObjectURL(new Blob([params.file],{type:net.mime}));
}
function show(row,link,verified=false) {
  $('picture').src=link;
  $('picture').alt=describe(row.y,lang);
  $('caption').textContent=title(row.y);
  $('imageHash').textContent=row.sha256;
  $('save').href=link;
  $('save').download='fusion-'+row.seed+'-'+row.y.join('-')+'.'+net.suffix;
  $('split').textContent=verified?words.match:net.wardrobe && row.y[1]>=8 && row.y[4]>=4?words.newPair:words.pair(name(1,row.y[1]),name(2,row.y[2]),held(row.y));
  for(const [i,el] of [...strip.children].entries()){
    el.setAttribute('aria-pressed',String(singles[i]?.sha256===row.sha256));
  }
}
function select(i) {
  ++revision;
  const row=singles[i];
  if(!row)return;
  strip.setAttribute('aria-busy','false');
  y=row.y.slice();
  number=row.seed;
  error();sync();prompt();
  show(row,urls[i]);
  if(window.matchMedia('(max-width:760px)').matches)$('picture').scrollIntoView({block:'center'});
}
async function update(verified=false) {
  sync();error();
  const token=++revision, k=Number(axis.value);
  strip.setAttribute('aria-busy','true');
  $('compareHint').textContent=k<0?words.keepWords:words.keepSeed;
  const base={y:y.slice(),seed:number};
  const choices=options(k,base);
  const start=k<0?0:y[k];
  try {
    const draws=await Promise.all(choices.map(v=>net.run(v.y,v.seed)));
    if(token!==revision)return;
    const result=draws[start];
    if(verified && result.sha256!==receipt.sha256)throw Error('receipt');
    const next=draws.map(path);
    const tiles=draws.map((row,i)=>{
      const btn=make('button'),img=make('img'),label=make(k<0?'small':'b');
      img.src=next[i];img.alt='';
      label.textContent=k<0?String(row.seed):name(k,i);
      btn.type='button';btn.className='sample';
      btn.append(img,label);
      btn.addEventListener('click',()=>select(i));
      return btn;
    });
    strip.style.setProperty('--cols',String(choices.length));
    strip.dataset.n=String(choices.length);
    const old=urls;
    singles=draws;urls=next;
    strip.replaceChildren(...tiles);
    show(result,next[start],verified);
    for(const u of old)URL.revokeObjectURL(u);
  } catch(e){
    if(token===revision)error(null,words.drawError);
    console.error(e.message);
  } finally {
    if(token===revision)strip.setAttribute('aria-busy','false');
  }
}
function apply(){
  let next,labels;
  try {next=seedNumber(seed.value);}
  catch {error(seed,words.numberError);return;}
  try {
    const v=parse(request.value,net.extra);
    // Reproducible local default when a view is missing. The contract
    // draws its own view. Always show the selected value in the menu.
    labels=resolve(v,next,Number(next%5n));
  } catch(e){error(request,errorText(e.message,lang));return;}
  number=next;y=labels;
  canonical=request.value;
  update();
}
function onSeed(){
  if(request.value!==canonical){apply();return;}
  try {number=seedNumber(seed.value);}
  catch {error(seed,words.numberError);return;}
  axis.value='-1';prompt();update();
}
function shuffle(){
  const v=crypto.getRandomValues(new Uint32Array(2));
  seed.value=String((BigInt(v[0])<<32n)|BigInt(v[1]));
  axis.value='-1';onSeed();
}
async function boot(){
  document.documentElement.lang=lang;
  $('status').textContent=words.check;
  net=await open(payload);
  ({parse,resolve,describe,factors,russian,options}=net);
  y=net.extra?[2,4,1,1,1,0]:[2,4,1,1];
  if(net.wardrobe)y=[1,9,1,0,4,0];
  translate();
  request.value=net.wardrobe?describe(y,lang):lang==='ru'?(net.extra?'Рыжий ковбой в шарфе на пляже смотрит влево':'Рыжий ковбой на пляже смотрит влево'):
    (net.extra?'Ginger cowboy with a scarf on a beach looking left':'Ginger cowboy on a beach looking left');
  if(net.wardrobe)axis.value='1';
  canonical=request.value;
  count();
  $('apply').addEventListener('click',apply);
  request.addEventListener('input',count);
  request.addEventListener('keydown',e=>{
    if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();apply();}
  });
  seed.addEventListener('keydown',e=>{
    if(e.key==='Enter'&&!e.isComposing){e.preventDefault();onSeed();}
  });
  seed.addEventListener('change',()=>{
    if(request.value===canonical)onSeed();
  });
  axis.addEventListener('change',()=>update());
  $('shuffle').addEventListener('click',shuffle);
  $('other').addEventListener('click',()=>{
    if(held(y))y[1]=(y[1]+1)%factors[1].length;
    y[2]=(y[1]*3+2)%8;
    axis.value='2';prompt();update();
  });
  $('replay').addEventListener('click',async()=>{
    y=receipt.labels.slice();number=BigInt(receipt.seed);
    axis.value='-1';prompt();
    await update(true);
    $('picture').scrollIntoView({block:'center'});
  });
  $('language').addEventListener('click',()=>{
    lang=lang==='ru'?'en':'ru';translate();update();
  });
  await update();
  $('lab').hidden=false;
  $('status').hidden=true;
  $('language').disabled=false;
}
boot().catch(e=>{
  $('status').textContent=words.loadError;
  console.error(e.message);
});
