const assert=require('node:assert/strict');
const {beginCell}=require('@ton/core');
const {probe}=require('../turbo/vm.cjs');
const {grid,packGroup,stitch,biasLoader,storeBias}=require('./grid.cjs');
const {seq,plane}=require('./kernel.cjs');
const {gather}=require('./test-kernel.cjs');
const {load}=require('./model.cjs');
const read=t=>seq(t.remaining,()=>t.readBigNumber());
async function main() {
  const {layers,views,extra}=load(process.argv[2]);
  for(const l of layers.filter(v=>v.shift)) {
    const m=l.side/4, d=l.input, q=Math.floor(d/l.shift), k=d+'x'+q;
    const n=d*4<=255?4:2;
    const {run}=await probe(grid(l)+packGroup(l,n)+`
get fun phase(xs:array<int>):cell {return phase${k}(xs);}
get fun storeGroup(xs:array<int>):cell {return save${k}n${n}(xs);}
get fun sample(a:cell,b:cell,c:cell,e:cell,local:cell,f:int):array<int> {
    return gather${k}(a,(f&1)!=0,b,(f&2)!=0,c,(f&4)!=0,e,(f&8)!=0,local);
}
fun onInternalMessage() {}
`);
    const x=Uint8Array.from({length:d*l.side*l.side},(_,i)=>((i*73)^Math.floor(i/31)^Math.floor(i/613))&63);
    const planes=seq(m*m,p=>plane(x,l.side,d,p,0,d,l.laneOrder));
    const buf=[];
    for(let i=0;i<m*m;i+=n) {
      const group=await run('storeGroup',[planes.slice(i,i+n).flat()]);
      if(i===0) console.log('put',n,d,'gas',group.gas);
      const root=group.reader.readCell();
      for(let j=0;j<n;j++) {
        if(i===0) assert(root.refs[j].equals((await run('phase',[planes[j]])).reader.readCell()));
        buf.push(root.refs[j]);
      }
    }
    let worst=0;
    for(let i=0;i<m*m;i++) {
      const r=Math.floor(i/m),c=i%m;
      const get=(x,y)=>buf[((x+m)%m)*m+(y+m)%m];
      const flags=Number(c===0)+2*(c===m-1)+4*(r===0)+8*(r===m-1);
      const q=await run('sample',[get(r,c-1),get(r,c+1),get(r-1,c),get(r+1,c),get(r,c),flags]);
      worst=Math.max(worst,q.gas);
      assert.deepEqual(read(q.reader.readTuple()),gather(l,x,i),'phase '+i+' '+k);
    }
    console.log('read',d,m*m,'phases gas at most',worst);
  }
  for(const n of new Set(layers.filter(l=>l.words).map(l=>l.rows>192?l.rows/2:l.rows))) {
    const {run}=await probe(stitch(n)+biasLoader(n,views,extra)+`
get fun sum(a:cell,b:cell,c:cell${extra?',d:cell,e:cell,f:cell':views?',d:cell':''}):array<int>{return biases${n}(a,b,c${extra?',d,e,f':views?',d':''});}
get fun echo(xs:array<int>):array<int>{return reload${n}(retain${n}(xs));}
fun onInternalMessage() {}
`);
    const lists=seq(extra?6:views?4:3,i=>seq(n,j=>BigInt(i*641+j*13+29)<<200n));
    const res=await run('sum',lists.map(xs=>storeBias(xs)));
    assert.deepEqual(read(res.reader.readTuple()),seq(n,i=>lists.reduce((s,v)=>s+v[i],0n)));
    const echo=await run('echo',[lists[1]]);
    assert.deepEqual(read(echo.reader.readTuple()),lists[1]);
    console.log('biases',n,'gas',res.gas,'retain+reload',echo.gas);
  }
}
main().catch(e=>{console.error(e.stack.slice(0,1600));process.exitCode=1;});
