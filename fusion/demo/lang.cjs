const ru={
  wardrobe:n=>n+' сочетаний признаков. Рисунок и мультфильм объединены в иллюстрацию. Новые головные уборы и украшения на шее модель училась рисовать по отдельности. Мелкие детали могут отличаться от запроса.',
  newPair:'Такой головной убор и украшение на шее модель училась рисовать по отдельности',
  local:'Без сети и кошелька',request:'Опишите котёнка',apply:'Нарисовать',
  seed:'Случайное число',shuffle:'Другое число',save:'Скачать',
  hint:'Введите слова из списков ниже на русском или английском. До 18 слов.',
  other:'Попробовать новую пару',heading:'Сравнить варианты',compare:'Что меняем',
  replay:'Повторить тестовый минт',how:'Как проверить результат',licenses:'Лицензии шрифтов',
  simulation:'Здесь всё считается на устройстве. Списание указано для одной тестовой покупки в эмуляторе TON. Настоящие средства не используются.',
  explain:'Слова задают отдельные признаки. Сеть смешивает их со случайным входом и вычисляет изображение целиком. В этом файле нет фотографий и иллюстраций из обучающей выборки.',
  limit:'Словарь ограничен. Неизвестные слова и противоречия отклоняются. Без уточнений выбираются обычные уши, шея без украшений и иллюстрация. Окрас, фон и ракурс могут выпасть случайно.',
  seedNote:'Число можно ввести только здесь. При покупке в эмуляторе контракт выбирает его сам. Если ракурс не указан, контракт выбирает его отдельно. Для повтора сохраните все признаки и число.',
  weights:'SHA-256 весов после распаковки',image:'SHA-256 выбранного файла',
  names:['Окрас','На голове','Фон','Ракурс','На шее','Стиль'],random:'Случайное число',
  byte:'байт',pair:(a,b,held)=>'«'+a+'» и «'+b+'» '+(held?'не встречались вместе при обучении':'могли встречаться вместе при обучении'),
  keepSeed:'Число и остальные признаки остаются прежними. Выберите снимок, чтобы рассмотреть его.',
  keepWords:'Одно описание и шесть последовательных чисел. По нажатию снимок откроется сверху.',
  numberError:'Введите целое число от 0 до 18446744073709551615 без пробелов и нулей в начале.',
  invalid:'Проверьте описание или выберите признаки из списков.',
  receipt:r=>'С кошелька W5 списано '+r.spent.replace('.',',')+' TON, из них комиссии составили '+
    r.fees.replace('.',',')+' TON. Генератор выполнил '+r.generatorSteps+' шагов.',
  scope:(a,b)=>'Из '+a+' сочетаний '+b+' исключили из обучения. В каждой исключённой паре предмет на голове и фон никогда не встречались вместе. Модель может ошибаться. Соседние варианты иногда очень похожи.',
  trial:'Пробные веса',loadError:'Не удалось открыть модель. Сохраните HTML целиком и откройте в современном браузере с поддержкой Web Crypto и DecompressionStream.',
  drawError:'Не удалось вычислить кадр. Повторите выбор или откройте исходный файл заново.',
  check:'Сверяю файл с тестовым минтом…',match:'Файл совпал с изображением в NFT',selected:'Выбранный вариант',
};
const en={
  wardrobe:n=>n+' combinations. Painting and cartoon are merged into illustration. The new headwear and neckwear were learned separately. Small details can differ from the request.',
  newPair:'The model learned these two accessories separately',
  local:'Offline · No wallet required',request:'Describe your kitten',apply:'Draw',
  seed:'Random seed',shuffle:'New seed',save:'Download',
  hint:'Use words from the menus below in English or Russian. Up to 18 words.',
  other:'Try a held-out pair',heading:'Compare variations',compare:'Change',
  replay:'Replay test mint',how:'How to verify a result',licenses:'Font licenses',
  simulation:'This file runs on your device. The amounts refer to one simulated purchase in TON Sandbox. No real funds are used.',
  explain:'The network combines separate word features with noise to draw the complete image. The training images are absent from this file.',
  limit:'Only a limited vocabulary is supported. Unknown words and contradictory requests are rejected. The default is an illustration with bare ears and no neckwear. Coat, setting and view can be chosen at random.',
  seedNote:'Manual seeds are available only here. In the emulator the contract chooses a seed and makes a separate draw if the view is unspecified. Keep all the displayed traits and the seed to replay an image.',
  weights:'SHA-256 of uncompressed weights',image:'SHA-256 of the selected image',
  names:['Coat','Headwear','Setting','View','Neckwear','Style'],random:'Random seed',byte:'bytes',
  pair:(a,b,held)=>'“'+a+'” and “'+b+'” '+(held?'never appeared':'could appear')+' together in training',
  keepSeed:'Only one trait changes. Select a print to see it at a larger size.',
  keepWords:'One prompt, six consecutive seeds. Select a print to see it at a larger size.',
  numberError:'Enter an integer from 0 to 18446744073709551615 with no spaces or leading zeroes.',
  invalid:'Check your description or pick traits from the menus.',
  receipt:r=>'The W5 wallet spent '+r.spent+' TON, including '+r.fees+' TON in fees. The generator ran in '+r.generatorSteps+' steps.',
  scope:(a,b)=>'We excluded '+b+' of '+a+' combinations from training. Each held-out headwear and setting pair was absent across all other traits. Results may miss requested features, and some variants look similar.',
  trial:'Experimental weights',loadError:'Could not verify the model. Save the whole HTML file and open it in a modern browser with Web Crypto and DecompressionStream.',
  drawError:'Unable to compute this image. Try another selection or reopen the original file.',
  check:'Checking the test mint…',match:'The file matches the NFT image',selected:'Selected version',
};
function errorText(message,lang){
  if(lang==='ru')return message;
  const problem=[
    ['Длина','Keep the prompt within 112 UTF-8 bytes.'],
    ['В запросе','Use between 1 and 18 words.'],
    ['Уточните цвет','Use the matching color with a supported item.'],
    ['После цвета','Add an item after the color.'],
    ['Уточните вид ошейника','Specify a collar with a bell.'],
    ['Неоднозначное','Use “without accessories” on its own.'],
    ['Два значения','Choose only one value for each trait.'],
    ['Нужен','Specify at least one trait.'],
    ['Уточните вид шляпы','Choose a wizard, chef, cowboy or pirate hat.'],
    ['Уточните окружение','Specify a listed setting.']
  ];
  if(message.includes('«'))return 'Unknown word '+message.slice(message.indexOf('«'));
  return problem.find(([s])=>message.startsWith(s))?.[1]||en.invalid;
}
module.exports={en,ru,errorText};
