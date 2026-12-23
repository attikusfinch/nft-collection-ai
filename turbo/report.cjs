// Aggregate independent runs only when the price, bytecode, images, supply
// and public state agree. The release report never uses partial probes.
const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path');
const {fromNano,toNano}=require('@ton/core');
const {cases}=require('./suite.cjs');
const {options,name,file}=require('./options.cjs');
const {policy}=require('./collection.cjs');
const {format,imageId}=require('./formats.cjs');
const fixtures=require('./fixtures.json');
const {config}=require('./vm.cjs');
const read=f=>JSON.parse(fs.readFileSync(f,'utf8'));
const tmp=path.join(__dirname,'tmp');
function one(args) {
  const o=options(args),id=name(o),load=k=>read(file(o,k)),budget=policy(o);
  const w=load('upload'),m=w.mint,b=load('burst'),p=load('permissions'),edges=load('boundary');
  const {result:c,timings}=load('crosscheck'),years=load('lifetime');
  assert.equal(years.code,w.code);
  assert.equal(years.itemCode,w.itemCode);
  assert.equal(years.startBalance,m.item);
  assert.equal(years.days,1095);
  assert(years.immutableImage);
  assert.deepEqual(years.transfers.map(x=>x.day),[365,730,1095]);
  assert(years.transfers.every(x=>toNano(x.balance)>=toNano('0.01')));
  assert(years.funding.some(x=>x.dest==='item')&&years.funding.some(x=>x.dest==='collection'));
  require('./rent.cjs').verify(w,years);
  assert(m.full&&m.studio&&m.wallet==='W5R1'&&b.full);
  assert.equal(w.pages,w.confirmed);
  assert.equal(w.code,c.code,id+' changed after verification');
  assert.equal(w.code,b.code,id+' changed after the concurrency test');
  assert.equal(p.variant,id);
  assert.equal(p.normal,m.bound);
  assert.equal(m.price,fromNano(budget.price));
  assert(toNano(m.spent)<=toNano('1')&&toNano(m.bound)<=budget.price);
  assert.equal(toNano(m.spent),toNano(m.fees)+toNano(m.collection)+toNano(m.item));
  assert.equal(toNano(m.spent),toNano(m.price)+toNano(m.walletFees));
  assert.equal(toNano(w.totalSpent),toNano(w.balance)+toNano(w.setupFees));
  assert.equal(m.generatorSteps,budget.steps);
  assert(m.gas<=budget.gas);
  assert.equal(c.count,3840);
  assert.equal(timings.length,3840);
  assert.equal(c.sha256,fixtures[imageId(o)]);
  assert.equal(c.dynamic,o.checksums||o.gif||o.webp||o.jpeg?0:3840);
  assert.deepEqual(c.steps,[budget.steps,budget.steps]);
  assert.equal(c.method??'sample',o.portable?'get_nft_data':o.onRead?'get_nft_content':'sample');
  assert.equal(p.standalone,o.portable);
  assert(p.refunded>=9&&p.denied>=19&&p.transfer&&p.lateDelivery&&p.retryAt===1200);
  assert.equal(b.capacity,8);
  assert.equal(b.outputs.length,8);
  assert.equal(toNano(b.paid),toNano(b.items)+toNano(b.collection)+toNano(b.fees));
  assert(b.pendingCells>=w.state.cells&&b.peakCells>=b.pendingCells&&b.peakCells<65536);
  for(const row of b.outputs)assert(row.tx===m.transactions&&toNano(row.spent)<toNano('1'));
  assert.equal(edges.length,5);
  assert.equal(edges[0].index,3839);
  assert(edges.every((r,i)=>r.tx===m.transactions+(i===0?1:0)&&toNano(r.net)>0n));
  const peak=Math.max(m.peak,b.peakGas,...edges.map(t=>t.peak));
  assert(peak<1000000&&c.peak<950000);
  let extra;
  if(o.freeSeeds){
    extra=load('extra').result;
    assert.equal(extra.count,540);
    assert.equal(extra.code,w.code);
    assert(extra.peak<950000);
    assert.deepEqual(extra.steps,c.steps);
  }
  const {deployFees,uploadFees,setupFees,balance,totalSpent,pages,signed,largestEnvelope,
    deployEnvelope,itemState,state,rent30,itemRent30,itemFundedDays,collectionFundedDays}=w;
  const {theme,seed,price,spent,walletFees,fees,collection,item,gas,profile,transactions,
    generatorSteps,itemGetGas,getGas,bound,sha256,depth}=m;
  return {id,args,code:w.code,itemCode:w.itemCode,ready:w.ready,
    deployment:{pages,signed,largestEnvelope,deployEnvelope,deployFees,uploadFees,setupFees,balance,totalSpent},
    storage:{state,itemState,rent30,itemRent30,itemFundedDays,collectionFundedDays,lifetime:years},
    sale:{theme,seed,price,spent,walletFees,fees,collection,item,gas,profile,transactions,generatorSteps,
      itemGetGas,getGas,bound,sha256,depth,format:format(o),bytes:m.jpegBytes??m.webpBytes??m.gifBytes??m.pngBytes},
    verification:{transactionsPeak:peak,crosscheck:c,extra,rights:p,boundary:edges,
      burst:{capacity:b.capacity,peakCells:b.peakCells,peakGas:b.peakGas,fees:b.fees,paid:b.paid,
        refused:b.extraOrderFees,earlyRetry:b.earlyRetryFees}}};
}
function quality(){
  const o=options([]);
  const checks=read(file(o,'verify')),bounds=read(file(o,'bounds'));
  const delta=read(path.join(tmp,'delta-quality.json'));
  const deltaFidelity=read(path.join(tmp,'delta','evaluation.json'));
  const jpeg=read(path.join(tmp,'jpeg-quality.json'));
  const jpegFidelity=read(path.join(tmp,'jpeg','evaluation.json'));
  const jpeg32=read(path.join(tmp,'jpeg32-quality.json'));
  const jpeg32Fidelity=read(path.join(tmp,'jpeg32','evaluation.json'));
  const decoded=read(path.join(tmp,'decoded.json'));
  const fidelity=read(path.join(tmp,'student','refined.json'));
  const diversity=read(path.join(tmp,'diversity.json'));
  const perception=read(path.join(tmp,'perception.json'));
  const baseline=require('../prism/scores.json');
  require('./edition.cjs').verifyInputs();
  assert.equal(checks.model,fixtures.studentModel);
  assert.equal(checks.pixels,fixtures.studentPixels);
  assert.equal(checks.sha256,fixtures.studentPng);
  assert.equal(checks.tested,3840);
  assert.equal(checks.unique,3840);
  assert.equal(checks.python,true,'Repeat student/verify.cjs with --python=turbo/tmp/student/refined.bin');
  assert.equal(delta.count,3840);
  assert.equal(delta.python,true,'Run delta/check.cjs --census --python=turbo/tmp/delta/evaluation.bin');
  assert.equal(delta.model,fixtures.deltaModel);
  assert.equal(deltaFidelity.model,delta.model);
  assert.equal(deltaFidelity.pixels,delta.pixels);
  assert.equal(delta.sha256,fixtures.deltaWebp);
  assert.equal(delta.pixels,fixtures.deltaPixels);
  assert(delta.bytes.max<=delta.bytes.bound&&delta.bytes.bound<=9000&&delta.maxCells<=100);
  assert.equal(delta.census.uniqueRGB,60*524288);
  assert.equal(delta.census.residuals,60*524288*256);
  assert.equal(delta.census.checkedAgainstJS,960*7);
  assert(delta.census.indices[0]>=0&&delta.census.indices[1]<255);
  assert.equal(deltaFidelity.edition.count,3840);
  assert.equal(deltaFidelity.test.count,11520);
  assert.equal(jpeg.count,3840);
  assert.equal(jpeg.model,fixtures.jpegModel);
  assert.equal(jpeg.sha256,fixtures.jpegImages);
  assert.equal(jpegFidelity.model,jpeg.model);
  assert.equal(jpegFidelity.deltaModel,delta.model);
  assert.equal(jpegFidelity.sha256,jpeg.sha256);
  assert.equal(jpegFidelity.uniqueRGB,jpeg.count);
  assert.equal(jpeg.weights,960*7*384);
  assert(jpeg.bytes.min>=860&&jpeg.bytes.max<=6500);
  assert.equal(jpeg.census.uniqueStreams,60*524288);
  assert.equal(jpeg.census.coefficients,60*524288*384);
  assert.equal(jpeg.census.checkedAgainstJS,960*7);
  assert.equal(jpeg.census.coordinates,64);
  assert(jpeg.census.min>=-127&&jpeg.census.max<=127&&jpeg.census.maxDC<=1023);
  assert(jpeg.census.maxWeightL1<=800);
  assert.equal(jpeg32.count,3840);
  assert.equal(jpeg32.model,fixtures.jpeg32Model);
  assert.equal(jpeg32.sha256,fixtures.jpeg32Images);
  assert.equal(jpeg32Fidelity.model,jpeg32.model);
  assert.equal(jpeg32Fidelity.deltaModel,delta.model);
  assert.equal(jpeg32Fidelity.sha256,jpeg32.sha256);
  assert.equal(jpeg32Fidelity.uniqueRGB,jpeg32.count);
  assert.equal(jpeg32.weights,16*5*32*7);
  assert.equal(jpeg32.masks,960*3*384);
  assert(jpeg32.bytes.min>=860 && jpeg32.bytes.max<=8000);
  assert.equal(jpeg32.census.uniqueStreams,60*524288);
  assert.equal(jpeg32.census.coefficients,60*524288*384);
  assert.equal(jpeg32.census.checkedAgainstJS,960*7);
  assert.equal(jpeg32.census.coordinates,64);
  assert(jpeg32.census.min>=-127 && jpeg32.census.max<=127 && jpeg32.census.maxDC<=1023);
  assert(jpeg32.census.maxWeightL1<=1015);
  // Both metrics below are measured after the final RGB conversion.
  for(const split of ['edition','test']){
    assert.deepEqual(jpeg32Fidelity[split].delta,jpegFidelity[split].delta);
    for(const network of ['jpeg','jpeg32','delta']){
      const report=network==='jpeg32'?jpeg32Fidelity:jpegFidelity;
      const {luminance:l,rgb}=report[split][network];
      assert.equal(l.count,split==='edition'?3840:11520);
      assert(l.ssim>=(network==='delta'?0.975:0.96)&&l.ssim<=1);
      assert(l.studentVariation>0.95*l.baselineVariation);
      assert(rgb.mae>=0&&rgb.mae<(network==='delta'?3:5.2));
    }
  }
  assert.equal(fidelity.model,checks.model);
  assert.equal(fidelity.edition.count,3840);
  assert.equal(fidelity.test.count,11520);
  for(const row of [fidelity.edition,fidelity.test,deltaFidelity.edition,deltaFidelity.test]){
    assert(row.ssim>=0.97&&row.ssim<=1&&row.mae>=0&&row.mae<3);
    assert(row.studentVariation>0.95*row.baselineVariation);
  }
  assert.equal(bounds.seeds,60*524288);
  assert.equal(bounds.sites,60*16*1024);
  assert.equal(decoded.count,3840);
  assert.equal(decoded.webpPalettes,480);
  assert.equal(decoded.webpMatchesPng,2*decoded.count);
  assert.equal(decoded.deltaPalettes,240);
  assert.equal(decoded.deltaMatchesIndices,decoded.count);
  for(const key of ['originalPng','studentPng','studentGif','originalWebp','studentWebp','deltaWebp']){
    assert.equal(decoded.uniqueRGB[key],3840);
    assert.equal(decoded.sha256[key],fixtures[key]);
  }
  assert.equal(diversity.model,checks.model);
  assert.equal(diversity.inputs,bounds.seeds);
  assert.equal(diversity.checkedAgainstJS,3840+60*7);
  assert.equal(diversity.latentPerBank,32768);
  assert.equal(diversity.coordinates,64);
  for(const fmt of [diversity.png,diversity.gif]){
    assert.equal(fmt.fullFrameGroupsChecked,fmt.repeatedSignatures);
    assert.equal(fmt.uniqueRGB,diversity.inputs);
    assert.equal(fmt.duplicates,0);
  }
  assert.equal(perception.model,checks.model);
  assert.equal(perception.delta,delta.model);
  assert.equal(perception.inputs,fixtures.inputs);
  for(const group of ['queues','random','free']){
    for(const network of ['prism','compact','delta']){
      const row=perception[group][network];
      assert.equal(row.n,group==='random'?2000:3840);
      assert(Number.isInteger(row.face_hits)&&row.face_hits>=0&&row.face_hits<=row.n);
      for(const n of group==='random'?[100]:[48,192]){
        const {by_scene,compositions,similar_pairs}=row[n];
        assert.equal(by_scene.length,20);
        assert(by_scene.every(([count,pairs])=>count>0&&count<=n&&pairs>=0&&pairs<=n*(n-1)/2));
        assert.equal(compositions,by_scene.reduce((s,r)=>s+r[0],0)/20);
        assert.equal(similar_pairs,by_scene.reduce((s,r)=>s+r[1],0)/20);
        if(group!=='free'&&network==='prism'){
          const standard=baseline[group].prism[group==='random'?'diversity':n];
          assert.deepEqual(by_scene,standard.by_scene);
        }
      }
    }
  }
  return {checks,bounds,fidelity,decoded,diversity,perception,delta,deltaFidelity,jpeg,jpegFidelity,jpeg32,jpeg32Fidelity};
}
function freeSale(modes,args){
  const opts=options(args),mode=modes.find(m=>m.id===name(opts));
  const sale=read(file(opts,'sellout'));
  assert.equal(sale.code,mode.code);
  assert.equal(sale.ready,mode.ready);
  assert.equal(sale.orders,3840);
  assert.equal(sale.unique,sale.orders);
  assert.equal(sale.refused,60);
  assert.equal(sale.rounds,240);
  assert.equal(sale.draws.length,3840);
  assert.equal(sale.hashOrder,'mint');
  assert.equal(sale.transactions,4*3840+60*3);
  assert.equal(toNano(sale.spent.total),toNano(sale.kept.total)+toNano(sale.fees.total)+toNano(sale.reserve.total));
  assert.equal(sale.bound,mode.sale.bound);
  assert.equal(sale.price,mode.sale.price);
  assert(sale.peakGas<=policy(opts).gas&&sale.stateCells<65536);
  const {queue,themeId}=require('./weights.cjs');
  const image=require('./formats.cjs').expected(opts);
  const hash=require('node:crypto').createHash('sha256');
  const slots=new Set();
  for(const [i,seed] of sale.draws.entries()){
    const o=i>>6,j=i&63,first=j&~3;
    assert.equal(seed&3,j>>4);
    assert(queue[o].slice(first,first+4).some(s=>s>>>15===seed>>>15));
    slots.add([o,j>>4,seed>>>15].join('/'));
    hash.update(image(themeId(o),seed));
  }
  assert.equal(slots.size,3840);
  assert.equal(sale.sha256,hash.digest('hex'));
  return sale;
}
function collect(){
  const modes=cases.map(one);
  const o=options([]),sale=read(file(o,'sellout'));
  const measurements=quality();
  const deltaEdition=freeSale(modes,['--delta']);
  const jpegEdition=freeSale(modes,['--jpeg']);
  const jpeg32Edition=freeSale(modes,['--jpeg32']);
  assert.equal(sale.code,modes[0].code);
  assert.equal(sale.ready,modes[0].ready);
  assert.equal(sale.orders,3840);
  assert.equal(sale.unique,sale.orders);
  assert.equal(sale.refused,60);
  assert.equal(sale.sha256,measurements.checks.sha256);
  assert.equal(sale.transactions,4*3840+60*3);
  assert.equal(sale.price,modes[0].sale.price);
  assert.equal(sale.bound,modes[0].sale.bound);
  assert(sale.peakGas<=policy(o).gas&&sale.stateCells<65536);
  assert.equal(toNano(sale.spent.total),toNano(sale.kept.total)+toNano(sale.fees.total)+toNano(sale.reserve.total));
  const {gas,peak,price,spent,fees,transactions,generatorSteps,seed,theme}=require('../prism/mint.json');
  return {config:config.hash().toString('hex'),limit:1000000,
    baseline:{file:'prism/mint.json',gas,peak,price,spent,fees,transactions,generatorSteps,theme,seed},
    models:modes,edition:sale,deltaEdition,jpegEdition,jpeg32Edition,quality:measurements};
}
if(require.main===module){
  if(process.argv.includes('--check')){
    const id=process.argv.at(-1);
    const args=cases.find(flags=>name(options(flags))===id);
    assert(args,'Unknown test variant');
    const record=one(args);
    console.log(id,record.sale.spent,'TON',record.verification.transactionsPeak,'gas');
  }else{
    const result=collect();
    fs.writeFileSync(path.join(__dirname,'results.json'),JSON.stringify(result,null,2)+'\n');
    fs.copyFileSync(path.join(tmp,'student','refined.png'),path.join(__dirname,'comparison.png'));
    fs.copyFileSync(path.join(tmp,'delta','comparison.png'),path.join(__dirname,'delta-comparison.png'));
    for(const variant of ['jpeg','jpeg32'])
      for(const picture of ['comparison.png','worst.png'])
        fs.copyFileSync(path.join(tmp,variant,picture),path.join(__dirname,variant+'-'+picture));
    require('./costs.cjs').write(result.models);
    console.table(result.models.map(({id,sale,storage})=>({
      id,spent:sale.spent,fees:sale.fees,steps:sale.generatorSteps,storage30:storage.rent30})));
  }
}
module.exports={one,collect,quality};
