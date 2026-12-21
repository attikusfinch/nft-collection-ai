// Reference sampler. State is shared by callers like the collection's draws map.
const assert=require("node:assert/strict");
const queue=require("./queue.json"),fs=require("node:fs");
function drawQueue(rows,rand=Math.random){
  const state=rows.map(row=>({issued:0,left:[],reserved:Array.from({length:16},(_,k)=>row.filter(s=>s>>>15===k).map(s=>s&32767))}));
  function pick(a){return a.splice(Math.floor(rand()*a.length),1)[0]}
  return function draw(scene,coat=-1){
    const start=3*(scene-(scene>5?1:0));
    if(coat===-1){
      const n=state.slice(start,start+3).map(s=>s.issued);
      coat=pick([0,1,2].filter(i=>n[i]===Math.min(...n)));
    }
    const i=start+coat,s=state[i],j=s.issued;
    if(j===524288)return null;
    const prefix=j<64;
    if(!s.left.length)s.left=Array.from({length:prefix?4:16},(_,idx)=>idx);
    s.issued++;
    const pos=pick(s.left);
    let seed;
    if(prefix)seed=rows[i][j-j%4+pos];
    else {
      const round=j>>4,alt=s.reserved[pos].indexOf(round);
      seed=pos*32768+(alt<0?round:alt);
    }
    return {theme:scene*3+coat,seed};
  }
}
module.exports=drawQueue;
if(require.main===module){
  let x=749733;const random=()=>{x=(Math.imul(x,1664525)+1013904223)>>>0;return x/4294967296};
  const next=drawQueue(queue,random);
  const cat=require("../spectrum/filtered/catalog.cjs")(),old=cat.deck(random);
  const data={};
  for(let s=0;s<cat.scenes.length;s++){
    if(!cat.scenes[s])continue;
    const b=3*(s-(s>5?1:0));
    const ids=[];
    for(let n=0;n<192;n++){
      const {theme,seed}=next(s);
      const pos=queue[b+theme%3].indexOf(seed);
      assert.equal(pos>>2,Math.floor(n/12));
      ids.push([theme,seed]);
    }
    assert.equal(new Set(ids.map(([k,r])=>k*524288+r)).size,192);
    const prev=Array.from({length:12},()=>Array.from({length:192},()=>{const {theme,seed}=old(s);return [theme,seed]}));
    data[s]={ids,prev};
    for(let c=0;c<3;c++){
      const seen=new Uint8Array(524288);
      for(const r of queue[b+c])seen[r]=1;
      for(let j=64;j<524288;j++){
        const {seed,theme}=next(s,c);
        assert.equal(theme,s*3+c);assert.equal(seen[seed],0);seen[seed]=1;
      }
      assert.equal(next(s,c),null);
    }
    assert.equal(next(s),null);
  }
  fs.writeFileSync(__dirname+"/trials.json",JSON.stringify(data));
  console.log("Exhausted all 31,457,280 pairs without reuse");
}