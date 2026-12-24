// Closed bilingual vocabulary. No table of prompt combinations. Ambiguous
// or unknown words must be resolved before accepting a purchase.
function catalog(wardrobe=false) {
const factors = [
  ['white', 'black', 'ginger', 'silver'],
  ['bare', 'crown', 'glasses', 'wizard', 'cowboy', 'chef', 'headphones', 'pirate'],
  ['space', 'beach', 'roses', 'library', 'snow', 'sunflowers', 'pumpkins', 'neon'],
  ['front','left','right','tilted','up'],
  ['none','scarf','bowtie','bell'],
  ['painting','cartoon','photo'],
];
const russian = [
  ['белый','чёрный','рыжий','серый'],
  ['обычный','корона','очки','волшебник','ковбой','повар','наушники','пират'],
  ['космос','пляж','розы','библиотека','снег','подсолнухи','тыквы','неон'],
  ['анфас','влево','вправо','с наклоном','вверх'],
  ['','шарф','бабочка','колокольчик'],
  ['рисунок','мультфильм','фото'],
];
if(wardrobe) {
  factors[1].push('santa','wreath','tophat','beanie');
  russian[1].push('Санта','венок','цилиндр','шапка');
  factors[4].push('pearls','bandana','lei','heart');
  russian[4].push('жемчуг','бандана','леи','сердце');
  factors[5]=['illustration','photo'];
  russian[5]=['иллюстрация','фото'];
  // Every trait left out is drawn by the contract, so "nothing" needs a name.
  russian[4][0]='открытая шея';
}
const aliases = [
  'белый белая белое белого белую белоснежный белоснежная беленький беленькая white',
  'черный черная черное черного черную черненький black charcoal',
  'рыжий рыжая рыжее рыжего рыжую оранжевый рыженький рыженькая ginger orange',
  'серый серая серое серого серую серебристый серебристая silver grey gray',
  'обычный простая простой bare plain',
  'корона корону короне короной король королевский королевская корольком crown crowned king royal',
  'очки очках очками очкастый очкастая glasses eyeglasses spectacles',
  'волшебник волшебника волшебной волшебная волшебную колдун колдуна мага маг чародей wizard magician mage sorcerer',
  'ковбой ковбоя ковбойской ковбойская ковбойскую cowboy western',
  'повар повара поварском поварским поварской шеф шефа chef cook toque',
  'наушниках наушниками наушники диджей диджея диджейских dj headphones headset',
  'пират пирата пиратской пиратская пиратский пиратку треуголке pirate tricorn',
  'космос космосе космический космическом космическая звездах звезд планетами галактика галактике space galaxy planets cosmic',
  'пляж пляже пляжа море моря побережье пальмами пальмы beach ocean tropical seaside',
  'роза розы розах розами роз roses rose',
  'библиотеке библиотека библиотеку книг книгами книгах книги книжной книжный library books bookshelf',
  'снег снегу снегом снега снежный снежном заснеженном зима зимой зимнем зимний снегопад снегопаде снегопада snow snowy winter snowfall',
  'подсолнухи подсолнухами подсолнухах подсолнухов подсолнух sunflower sunflowers',
  'тыквы тыквами тыквах тыкв тыква хэллоуин хэллоуине pumpkins pumpkin halloween',
  'неон неоне неоновом неоновый неоновыми киберпанк неонового neon cyberpunk',
];
const filler = 'а и в во на с со по из под между среди возле у за к для фоне вокруг стиле виде которого рядом '+
  'котенок котенка кот кота кошка кошку котик котика кошечка малыш милая милый милого маленький маленького пушистый пушистого '+
  'нарисуй создай покажи пожалуйста портрет мне картинку смотрит глядит голову головы головой шее шеи шея глядящий смотрящий смотрящая смотрящего looking looks head facing view '+
  'a the an on in among at by under behind to his her its wearing wears and of with kitten kitty cat style as baby cute draw me please portrait little fluffy '+
  'большой больших большая круглых круглые круглыми round large big outer neck around';
const roles = [
  'шляпа шляпе шляпой шляпу колпак колпаке колпаком hat hats',
  'город городе города городом city town',
  'лесу лес лесом леса forest',
  'поле поля полях field',
  'сад саду сада garden',
];
const views = [
  'анфас прямо фронтально front forward straight',
  'влево налево left leftward',
  'вправо направо right rightward',
  'наклоном наклон наклонил наклонив tilted tilt',
  'вверх наверх up upwards upward',
];
const more = [
  'none',
  'шарф шарфе шарфом шарфик шарфике шарфиком scarf muffler',
  'бабочка бабочке бабочкой галстук галстуке бантик бантом бант бантиком bow tie bowtie',
  'колокольчик колокольчиком бубенчик бубенчиком колокольчике bell',
  'рисунок рисунка иллюстрация иллюстрации книжная рисованный нарисованный painting painted illustration storybook',
  'мультик мультфильм мультяшный мультяшная мультика мультфильма мультяшка мультяшное 3д 3d cartoon render animated',
  'фото фотография фотографии фотоснимок фотка реалистичный реалистичное фотореализм photo realistic photograph photography',
];
const modifiers = [
  'красный красном красным красных красными red',
  'синий синей синяя синим синем синюю голубая голубой blue',
  'золотая золотой золотую золотым золотом золотых golden gold',
  'розовых розовыми pink',
  'зеленый зеленом зеленым green',
  'ошейник ошейнике ошейником collar',
];
const additions = wardrobe ? [
  'санта санты санту сантой santa christmas',
  'венок венка венке венком веночек веночке wreath garland',
  'цилиндр цилиндра цилиндре цилиндром tophat top',
  'шапка шапке шапку шапкой шапочка шапочке бини beanie',
  'жемчуг жемчугом жемчуге жемчужное бусы бусах бусами pearls pearl',
  'бандана бандане бандану банданой платок платке платком bandana kerchief',
  'леи лея леях леей лею lei',
  'сердце сердечко сердцем сердечком кулон кулоном кулоне heart pendant',
] : [];
if(wardrobe) {
  more[0]+=' открытая открытой';
  more[4]+=' '+more[5];
  more[5]=more[6];
  more[6]='';
}
const words = new Map();
for (const [i,group] of [...aliases, filler, ...roles, 'без without', 'аксессуаров accessories', ...views, ...more, ...modifiers, ...additions].entries()) {
  for (const word of group.split(/ +/).filter(Boolean)) {
    if (words.has(word) && words.get(word)!==i) throw Error('Duplicate word '+word);
    words.set(word,i);
  }
}
// Match TVM case folding exactly. Unicode case mapping outside the
// accepted alphabet (e.g. U+212A Kelvin sign) can turn invalid bytes into words.
const clean=s=>s.replace(/[A-ZА-ЯЁ]/g,c=>c.toLowerCase()).replaceAll('ё','е');
// In the wardrobe edition -1 marks every trait the contract will draw.
function parse(s,extra=false) {
  if (typeof s!=='string' || new TextEncoder().encode(s).length>112) throw Error('Длина запроса до 112 байт');
  const tokens=clean(s).split(/[\x09\x0a\x0d ,.!?:;\-]+/).filter(Boolean);
  if (!tokens.length && !wardrobe || tokens.length>18) throw Error('В запросе должно быть от 1 до 18 слов');
  const out=extra?[-1,-1,-1,-1,-1,-1]:[-1,-1,-1,-1];
  let flags=0, any=false, modifier=0;
  for (const t of tokens) {
    if (!words.has(t)) throw Error('Слово вне словаря «'+t+'»');
    const i=words.get(t);
    if (modifier) {
      const allowed=[[10,34,46,53],[35],[5,36],[14],[45,49]];
      if (!allowed[modifier-40]?.includes(i)) throw Error('Уточните цвет и предмет');
      modifier=0;
    }
    if (i>=40 && i<45) {modifier=i; continue;}
    if (i===45) {flags|=256;continue;}
    if (i>=33 && !extra) throw Error('У этого варианта модели нет такого признака');
    if (i>=20 && i<28) {
      flags|=1<<(i-20);
      continue;
    }
    any=true;
    const k=i>=50?4:i>=46?1:i<4?0:i<12?1:i<20?2:i<33?3:i<37?4:5, id=i>=50?i-46:i>=46?i-38:i-[0,4,12,28,33,37][k];
    if (out[k]!==-1 && out[k]!==id) throw Error('Два значения одного признака');
    out[k]=id;
  }
  if (modifier) throw Error('После цвета нужен предмет');
  if ((flags&256) && out[4]!==3) throw Error('Уточните вид ошейника');
  if (flags&192) {
    if ((flags&192)!==192 || out[1]>0 || out[4]>0) throw Error('Неоднозначное отрицание');
    any=true;
    out[1]=0;
    if (wardrobe) out[4]=0;
  }
  if (!any && !wardrobe) throw Error('Нужен хотя бы один известный признак');
  if ((flags&2) && ![3,4,5,7,8,10,11].includes(out[1])) throw Error('Уточните вид шляпы');
  const places=[7,4,5,2];
  for (let i=0;i<4;i++) if ((flags&(4<<i)) && out[2]!==places[i]) throw Error('Уточните окружение');
  if (wardrobe) return out;
  if (out[1]<0) out[1]=0;
  if (extra && out[4]<0) out[4]=0;
  if (extra && out[5]<0) out[5]=0;
  return out;
}
function resolve(parsed,seed,angle) {
  if (wardrobe) throw Error('The edition ledger picks open traits');
  const out=parsed.slice();
  const bits=BigInt(seed);
  if (bits<0n||bits>0xffffffffffffffffn) throw Error('seed');
  if (out[0]<0) out[0]=Number((bits>>12n)&3n);
  if (out[2]<0) out[2]=Number((bits>>14n)&7n);
  // An unspecified angle comes from a second TVM random draw, not the seed.
  if (out[3]<0) {
    if (!Number.isInteger(angle)||angle<0||angle>=5) throw Error('view');
    out[3]=angle;
  }
  return out;
}
// Long Russian trait names can exceed the 112-byte wire limit.
// Shorten the style deterministically so every full request fits the wallet.
function describe(labels,lang='ru') {
  const names=lang==='ru'?russian:factors;
  const parts=labels.map((id,i)=>names[i][id]);
  if (lang==='ru' && parts[5]==='иллюстрация' && new TextEncoder().encode(parts.join(' ')).length>112) parts[5]='рисунок';
  if (lang==='ru' && parts[5]==='мультфильм') parts[5]='мультик';
  if (lang==='ru' && wardrobe && parts[5]==='рисунок' && new TextEncoder().encode(parts.join(' ')).length>112) parts[3]=parts[3].replace('с наклоном','наклон');
  if (lang!=='ru' && !wardrobe && parts[4]==='none') parts[4]='';
  return parts.filter(Boolean).join(' ');
}
return {words,parse,resolve,describe,factors,russian};
}
if (typeof module!=='undefined') module.exports={...catalog(),catalog};
