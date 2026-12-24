const fs=require('node:fs'), path=require('node:path'),assert=require('node:assert/strict');
const {beginCell}=require('@ton/core');
const {probe}=require('../turbo/vm.cjs');
const wardrobe=process.argv.includes('--wardrobe');
const {words,parse,resolve,describe,factors,russian}=require('./words.cjs').catalog(wardrobe);
const {lexicon}=require('./lexicon.cjs');
const src=`import "Prompt"
get fun sample(txt:cell,dict:cell):int {return parsePrompt(txt.beginParse(),dict,true,${wardrobe});}
get fun complete(prompt:int,seed:int,angle:int):int {
    val view=(prompt>>12)&15;
    return completePrompt(prompt,seed)|((view==5?angle:view)<<8);
}
fun onInternalMessage() {}
`;
async function main(){
  const {run}=await probe(src,{'Prompt.tolk':fs.readFileSync(path.join(__dirname,'Prompt.tolk'),'utf8')});
  const vocab=lexicon(wardrobe);
  let peak=0,n=0,accepted=0,longest=0,combinations=0;
  let slowest=null;
  const test=async(t,raw=null)=>{
    let expected=-1;
    if (!raw) {
      try {
        const [a,b,c,d,e,f]=parse(t,true);
        expected=((f<0?3:f)<<20)|((e<0?15:e)<<16)|((d<0?5:d)<<12)|((a<0?4:a)<<8)|((b<0?15:b)<<4)|(c<0?8:c);
      } catch {}
    }
    const input=raw??beginCell().storeBuffer(Buffer.from(t)).endCell();
    const {reader,gas}=await run('sample',[input,vocab]);
    assert.equal(reader.readNumber(),expected,t);
    if(expected!==-1){
      accepted++;
      longest=Math.max(longest,Buffer.byteLength(t));
      if(!slowest || slowest.gas<gas)slowest={text:t,gas};
    }
    peak=Math.max(gas,peak);
    n++;
  };
  const positive=[
    ['чЁрный КОТЁНОК в наушниках на пляже', [1,6,1,-1,0,0]],
    ['фото серый пират с красным шарфом в снегу', [3,7,4,-1,1,2]],
    ['black 3D kitten wearing a blue bow tie under a wizard hat', [1,3,-1,-1,2,1]],
    ['чёрный в короне с бубенчиком смотрит вверх', [1,1,-1,4,3,0]],
    ['кот в очках среди книг', [-1,2,3,-1,0,0]],
    ['A kitten looking to the right in a field of sunflowers', [-1,0,5,2,0,0]],
    ['без аксессуаров', [-1,0,-1,-1,0,0]],
    ['3д рыжий в розах с наклоном', [2,0,2,3,0,1]],
    ['white cat wearing a green collar with a golden bell', [0,0,-1,-1,3,0]],
    ['cat in a snowy forest looking left', [-1,0,4,1,0,0]],
    ['cat at a library wearing red headphones', [-1,6,3,-1,0,0]],
    ['A '.repeat(17)+' '.repeat(73)+'CROWN', [-1,1,-1,-1,0,0]],
  ];
  if(wardrobe) {
    // Traits which the text leaves out stay open here.
    for(const [t,ids] of positive) {
      const named=re=>re.test(t.toLowerCase());
      if(ids[1]===0&&!named(/без аксессуаров/))ids[1]=-1;
      if(ids[4]===0&&!named(/без аксессуаров/))ids[4]=-1;
      ids[5]=named(/фото/)?1:named(/3d|3д/)?0:-1;
    }
    for(const t of ['','кот','a cute kitten'])positive.push([t,[-1,-1,-1,-1,-1,-1]]);
    positive.push(['открытая шея',[-1,-1,-1,-1,0,-1]],['none crown',[-1,1,-1,-1,0,-1]]);
    positive.push(['Рыжий кот в венке с жемчугом, рисунок мультфильм',[2,9,-1,-1,4,0]],
      ['кот в цилиндре с сердечком фото',[-1,10,-1,-1,7,1]],
      ['black cat in a green beanie with a bandana',[1,11,-1,-1,5,-1]],
      ['silver santa with lei cartoon',[3,8,-1,-1,6,0]]);
    for(const t of ['heart scarf','wreath headphones','photo cartoon','без аксессуаров бандана']) {
      assert.throws(()=>parse(t,true));
      await test(t);
    }
  }
  for(const [t,labels] of positive) {
    assert.deepEqual(parse(t,true),labels,t);
    await test(t);
    const req=(await run('sample',[beginCell().storeBuffer(Buffer.from(t)).endCell(),vocab])).reader.readNumber();
    if(!wardrobe)for(const seed of [0n,17179893760n,(1n<<64n)-1n]){
      const angle=Number(seed%5n);
      const [a,b,c,d,e,f]=resolve(labels,seed,angle);
      const {reader}=await run('complete',[req,seed,angle]);
      assert.equal(reader.readNumber(),(f<<13)|(e<<11)|(d<<8)|(a<<6)|(b<<3)|c);
    }
  }
  for (const t of ['blacK cat','кот в пальто','стиль','кот в городе','кот в белой короне',
    'кот в шляпе','кот в красном','кот в синем шарфе','black cat with red glasses',
    'white cat in a green collar','black cat with golden headphones','a cat without glasses',
    'without accessories and a bow','cat in a hat and a crown','cat looking left and up',
    'a '.repeat(18)+'white',' '.repeat(108)+'white','коты','белый чёрный котёнок']) {
    assert.throws(()=>parse(t,true),undefined,t);
    await test(t);
  }
  for(const s of ['Белый кот в пиратской шляпе на пляже','серый кот без аксессуаров',
    'ЧЁРНЫЙ КОТ В ОЧКАХ НА ФОНЕ РОЗ', 'фото серый пират с красным шарфом в снегу',
    'black 3D kitten wearing a blue bow tie under a wizard hat','кот в синей бабочке',
    'black white bell', 'cat in green collar with a golden bell','black cat in green collar',
    'розовый кот','кот без аксессуаров с шарфом','кот в синем шарфе', 'blue glasses',
    'white cat red scarf blue bow', '3д чёрный с колокольчиком','ginger photo painting', 'a ginger chef in a snowy forest',
    'чёрный кот в скафандре','кот без очков','кот в шляпе','black white cat','кот',
    'я','', 'aaa '.repeat(28),'A '.repeat(17)+'white',' '.repeat(107)+'white',
    'к'.repeat(56),'x'.repeat(40),'котик '+ 'я'.repeat(52),'a '.repeat(17)+'crown'+' '.repeat(73),
    'white '+' '.repeat(107), '?'.repeat(107)+'white', 'GOLDEN CROWN '.repeat(8).trim(),
    'NEON '.repeat(17)+'CITY', 'A '.repeat(17)+' '.repeat(72)+'CROWN',
    'white '+';'.repeat(101)+'black', 'white '+'?'.repeat(98)+'glasses','белый кот в неоновом городе','коТёноК, в НАУШНИКАХ среди книг!']) await test(s);
  for(const raw of [Buffer.from([0xd0]),Buffer.from([0xd0,0,0]),Buffer.from([0xff,0,0xd0,0xa0])])
    await test('invalid',beginCell().storeBuffer(raw).endCell());
  await test('non-aligned',beginCell().storeUint(1,1).endCell());
  await test('references',beginCell().storeRef(vocab).endCell());
  for(let b=0;b<256;b++) {
    const raw=Buffer.concat([Buffer.from('white'),Buffer.from([b]),Buffer.from('cat')]);
    await test(raw.toString('utf8'),b>=128?beginCell().storeBuffer(raw).endCell():null);
  }
  if (!process.argv.includes('--quick')) {
    for (const w of words.keys()) await test(w.toUpperCase());
    for(const set of [factors,russian]) for(const a of set[0]) for(const b of set[1]) for(const c of set[2])
      for(const d of [...set[3],''])await test([a,b,c,d].join(' '));
    for(const [k,id] of words) {
      if (id>=40)for(const w of ['crown','headphones','bell','scarf','bowtie','roses','collar bell'])await test(k+' '+w);
    }
    const all=process.argv.includes('--all');
    for(const set of [factors,russian]) for(const a of set[0]) for(const b of set[1])
      for(const c of set[2]) for(const d of set[3]) for(const e of set[4]) for(const f of set[5]) {
        if (!all && (set[2].indexOf(c)!==set[1].indexOf(b)||set[3].indexOf(d)!==set[0].indexOf(a)))continue;
        const ids=[a,b,c,d,e,f].map((name,i)=>set[i].indexOf(name));
        const t=describe(ids,set===russian?'ru':'en');
        assert(Buffer.byteLength(t)<=112,t);
        assert.deepEqual(parse(t,true),ids,t);
        combinations++;
        await test(t);
      }
  }
  if(process.argv.includes('--all')&&!process.argv.includes('--quick')) {
    assert.equal(combinations,wardrobe?61440:30720);
    assert(longest<=112 && slowest.gas<=peak && peak<260000);
    const result={checked:n,accepted,rejected:n-accepted,wordCount:words.size,combinations,
      longest,peak,slowest,lexicon:vocab.hash().toString('hex')};
    const dir=path.join(__dirname,'tmp');
    fs.mkdirSync(dir,{recursive:true});
    fs.writeFileSync(path.join(dir,wardrobe?'wardrobe-prompts.json':'prompts.json'),JSON.stringify(result,null,2)+'\n');
  }
  console.log('prompts',n,'word count',words.size,'peak',peak);
}
main().catch(e=>{console.error(e.stack.slice(0,1500));process.exitCode=1;});
