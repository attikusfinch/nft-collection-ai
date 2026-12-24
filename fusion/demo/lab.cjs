const {open,draw}=require('./core.cjs');
const {ru,en}=require('./lang.cjs');
const {snow,watch,calm}=require('./scene.cjs');
const $=id=>document.getElementById(id);
let words=ru,net,busy=false,url=null,traits=null;
let selected=[];
// From July on, greet with the year ahead.
const today=new Date(),year=today.getFullYear()+(today.getMonth()>5?1:0);
const issue=$('issue'),customize=$('customize'),panel=$('settings');
function label(i,v){
  if(v<0)return words.random;
  return (i===5&&!net.wardrobe?words.original:words.labels[i])[v];
}
function controls(){
  const count=selected.filter(v=>v!==-1).length;
  issue.textContent=!net?words.loading:busy?words.busy:url?words.again:words.issue;
  issue.disabled=!net||busy;
  customize.hidden=!net;
  customize.disabled=panel.disabled=busy;
  customize.setAttribute('aria-expanded',String(!panel.hidden));
  customize.querySelector('span').textContent=!panel.hidden?words.hide:
    words.customize+(count?' ('+count+')':'');
  $('reset').disabled=!count;
  $('reset').textContent=words.reset;
  $('scene').classList.toggle('busy',busy&&!url);
  $('scene').classList.toggle('open',!!url);
  $('print').hidden=!url;
  $('save').hidden=!url;
  $('picture').hidden=!url;
  if(url){
    $('picture').alt=traits.map((v,i)=>label(i,v)).join(', ');
    $('result').textContent=words.result+'. '+$('picture').alt;
  }
}
function clear(){
  if(url)URL.revokeObjectURL(url);
  url=traits=null;
  $('save').removeAttribute('href');
  $('picture').removeAttribute('src');
  $('result').textContent='';
  $('error').hidden=true;
  controls();
}
function translate(){
  const russian=words===ru;
  document.documentElement.lang=russian?'ru':'en';
  $('language').lang=russian?'en':'ru';
  $('language').textContent=russian?'EN':'RU';
  $('language').setAttribute('aria-label',russian?'Switch to English':'Переключить на русский');
  for(const key of ['notice','caption','licenses'])$(key).textContent=words[key];
  words.wish(year).forEach((text,i)=>{$('wish').children[i].textContent=text;});
  $('save').querySelector('span').textContent=words.save;
  panel.setAttribute('aria-label',words.customize);
  $('fields').replaceChildren();
  selected.forEach((value,i)=>{
    const field=document.createElement('label'),select=document.createElement('select');
    field.textContent=words.names[i];
    for(let j=-1;j<net.factors[i].length;j++)select.add(new Option(label(i,j),String(j)));
    select.value=String(value);
    select.classList.toggle('fixed',value!==-1);
    select.onchange=()=>{
      selected[i]=Number(select.value);
      select.classList.toggle('fixed',selected[i]!==-1);
      clear();
    };
    field.append(select);
    $('fields').append(field);
  });
  controls();
}
function showError(key){
  $('error').textContent=words[key];
  $('error').hidden=false;
}
customize.onclick=()=>{
  panel.hidden=!panel.hidden;
  controls();
  if(!panel.hidden)panel.scrollIntoView({block:'nearest'});
};
$('reset').onclick=()=>{
  selected.fill(-1);
  clear();
  translate();
  $('fields').querySelector('select').focus();
};
$('language').onclick=()=>{words=words===ru?en:ru;translate();};
issue.onclick=async()=>{
  if(!net||busy)return;
  busy=true;
  panel.hidden=true;
  clear();
  try{
    // Let the box rustle before the synchronous inference takes the thread.
    await new Promise(done=>setTimeout(done,calm()?0:620));
    const {y,seed}=draw(net.factors.slice(0,net.n),selected);
    const {file}=await net.run(y,seed);
    url=URL.createObjectURL(new Blob([file],{type:net.mime}));
    traits=y;
    $('picture').src=url;
    await $('picture').decode();
    $('save').href=url;
    $('save').download='studio-cat-'+seed+'.'+net.suffix;
    controls();
    $('scene').scrollIntoView({block:'nearest'});
  }catch{
    clear();
    showError('drawError');
  }finally{
    busy=false;
    controls();
  }
};
$('gift').onclick=()=>issue.click();
snow($('snow'));
watch($('gift'),$('pupils'));
async function boot(){
  translate();
  // The receipt is checked during build and tests. Leave all inference
  // until the visitor explicitly requests their first surprise.
  net=await open(JSON.parse($('data').textContent),{verify:false});
  selected=Array(net.n).fill(-1);
  translate();
}
boot().catch(()=>{issue.hidden=true;showError('loadError');});
