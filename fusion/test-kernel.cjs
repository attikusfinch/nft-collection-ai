const assert = require('node:assert/strict');
const {probe} = require('../turbo/vm.cjs');
const {load,noise} = require('./model.cjs');
const {compile,certify,plane,embedding,seq} = require('./kernel.cjs');
const {tags,viewCode,runLayer} = require('./infer.cjs');
const src=`
fun evalWords(b:array<int>,x:array<int>,code:cell):array<int> asm "CTOS" "BLESS" "EXECUTE"
fun evalPlain(x:array<int>,code:cell):array<int> asm "CTOS" "BLESS" "EXECUTE"
get fun withWords(b:array<int>,x:array<int>,code:cell):array<int>{return evalWords(b,x,code);}
get fun plain(x:array<int>,code:cell):array<int>{return evalPlain(x,code);}
fun onInternalMessage() {}
`;
function gather(l,x,phase) {
  const g = l.shift ? Math.floor(l.input/l.shift) : 0;
  if (!g) return plane(x,l.side,l.input,phase,0,l.input,l.laneOrder);
  const s=l.side,d=l.input, a=new Uint8Array(x);
  for (let j=0;j<s*s;j++) for (let i=0;i<4*g;i++) {
    const adj=i<g ? (j%s ? j-1 : -1) : i<2*g ? (j%s===s-1 ? -1 : j+1)
      : i<3*g ? j-s : j+s;
    a[j*d+i]=adj<0 || adj>=s*s ? 0 : x[adj*d+i];
  }
  return plane(a,s,d,phase,0,d,l.laneOrder);
}
function expected(l,out,p) {
  if (!l.shuffle) return plane(out,l.side,l.rows,p,0,l.rows,l.laneOrder);
  const m=l.side/4,r=Math.floor(p/m),c=p%m;
  const k=l.growth??2;
  return seq(k*k,q=>plane(out,l.side*k,l.rows/(k*k),(k*r+Math.floor(q/k))*k*m+k*c+(q%k),0,l.rows/(k*k),l.laneOrder)).flat();
}
async function main() {
  const model=load(process.argv[2]);
  const {run}=await probe(src);
  const y=model.extra?[3,4,1,3,2,1]:model.views?[3,4,1,3]:[3,4,1], seed=0xd923fbb4cd52n;
  let data=noise(model,seed), total=0, ncell=0;
  const code=viewCode(model,data);
  for (const [i,l] of model.layers.entries()) {
    const cert=certify(l);
    for (const k in cert) assert.equal(cert[k],model.meta.certificate[i][k]);
    const out=runLayer(l,data,y,code);
    const size=l.side*l.side/16;
    const n=l.rows>192 ? l.rows/2 : l.rows;
    let gas=0;
    for (let first=0; first<l.rows;first+=n) {
      const opts={...model.meta.runtime,first,count:n,branch:y[l.route],ratio:process.argv.some(s=>s.startsWith('--ratio='))?Number(process.argv.find(s=>s.startsWith('--ratio=')).slice(8)):undefined,chunk:process.argv.includes('--unrolled')?n:undefined};
      const kernel=compile(l,opts);
      ncell+=kernel.cells;
      let peak=0;
      for (let p=0;p<size;p++) {
        if (process.argv.includes('--quick') && p) break;
        const prog=i===0&&p ? compile(l,{...opts,phase:p}) : kernel;
        const x=i===0 ? Array.from(data,BigInt) : gather(l,data,p);
        const args=[x,prog.code];
        if (l.words) {
          const tokens=tags(y,model.viewCodes,code).map(k=>embedding(l,prog.selected,p,k));
          args.unshift(tokens[0].map((_,j)=>tokens.reduce((v,t)=>v+t[j],0n)));
        }
        const {reader,gas:cost}=await run(l.words?'withWords':'plain',args,3000000);
        peak=Math.max(cost,peak);
        const result=reader.readTuple();
        for (const [j,v] of expected(l,out,p).slice(first,first+n).entries())
          assert.equal(result.readBigNumber(),v,l.name+' phase '+p+' slot '+(j+first));
        assert.equal(result.remaining,0);
      }
      console.log(l.name,first,n,'rows,',kernel.defs,'defs, ratio',kernel.ratio,'chunk',kernel.chunk,kernel.cells,'cells, gas',peak,'x',size);
      gas+=peak*size;
    }
    total+=gas;
    data=out;
  }
  console.log('kernel gas',total,'code cells',ncell);
}
if (require.main===module) main().catch(e=>{console.error(e.stack.slice(0,2000));process.exitCode=1;});
module.exports={gather,expected};
