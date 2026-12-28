'use strict';
const fs=require('node:fs'),path=require('node:path');
const vm=require('node:vm');
const assert=require('node:assert/strict');
const {generate}=require('./flow-random.cjs');
const {infer,noise,readModel,certify,runLayer,tags,shapes}=require('./infer.js');

function checkEdges(shape) {
  const bytes=generate({...shape,place:['UP1'],edge:['UP1','RGB']});
  const header=JSON.parse(bytes.subarray(8,8+bytes.readUInt32LE(4)));
  const layers=shapes(header);
  assert.deepEqual(layers.slice(4).map(l=>[l.edge,l.sites]),[['repeat',64],[undefined,1],['repeat',1]]);
  header.layers[0].edge='repeat';
  assert.throws(()=>shapes(header),/L1 edge/);
  delete header.layers[0].edge;
  header.layers[6].edge='wrap';
  assert.throws(()=>shapes(header),/RGB edge/);

  // Four identity taps isolate the shifted sources, including corners.
  const l={input:4,side:4,rows:4,sites:1,growth:1,levels:63,shift:4,
    w:Int8Array.from({length:16},(_,i)=>Number(i%5===0)),b:[0,0,0,0],k:[0,0,0,0]};
  const x=Uint8Array.from({length:64},(_,i)=>1+i%63);
  const repeat=runLayer({...l,edge:'repeat'},x),zero=runLayer(l,x);
  for(let r=0;r<4;r++)for(let c=0;c<4;c++) {
    for(const [i,[y,z]] of [[r,c-1],[r,c+1],[r-1,c],[r+1,c]].entries()) {
      const offset=(4*r+c)*4+i;
      const clamp=v=>Math.min(3,Math.max(0,v));
      const value=x[(4*clamp(y)+clamp(z))*4+i];
      assert.equal(repeat[offset],value);
      assert.equal(zero[offset],y===clamp(y)&&z===clamp(z)?value:0);
    }
  }
}

async function main() {
  const shape={C:8,H1:24,H2:24,U:4,V:4,A:12,B:8,T:3,p:[63,1],shift:4};
  checkEdges(shape);
  const data=generate({...shape,place:['UP1'],edge:'repeat'}),m=readModel(data),seed=0x9abcdef012345678n,y=[3,9,7,0,6,1];
  const context={TextDecoder,crypto};
  vm.runInNewContext(fs.readFileSync(path.join(__dirname,'infer.js'),'utf8'),context);
  const api=context.SCD2;
  const states=new Map();
  const result=await infer(m,y,seed,(name,x,t)=>states.set(name+t,x));
  assert.deepEqual(Uint8Array.from(await api.infer(api.readModel(data),y,seed)),result);
  let x=await noise(shape.C,seed,0);
  for(let t=0;t<shape.T-1;t++) {
    const z=states.get('L3'+t),p=shape.p[t];
    x=Uint8Array.from(x,(v,i)=>Math.floor((v*p+z[i]*(64-p)+32)/64));
    assert.deepEqual(states.get('Euler'+(t+1)),x);
  }
  const [l,,,last]=m.layers;
  const invalid=l.word.slice();
  invalid[0]++;
  assert.throws(()=>certify({...l,word:invalid},m.T),/unit/);
  const carry=l.word.slice();
  carry[0]=2000;
  assert.throws(()=>certify({...l,word:carry},m.T),/carry/);
  const w=l.w.slice();
  w.fill(-128,w.length-l.input);
  assert.throws(()=>certify({...l,w},m.T),/matrix 5/);
  const b=last.b.slice(),s=last.s.slice();
  b[b.length-1]=32000;s[s.length-1]=-128;
  assert.throws(()=>certify({...last,b,s},m.T),/lane bound/);
  // One unshifted latent skip and one tap that changes across experts.
  const zero={...last,w:new Int8Array(last.w.length),word:new Int16Array(last.word.length),
    b:new Int16Array(last.b.length),s:new Int8Array(last.s.length),k:new Uint8Array(last.rows)};
  const input=new Uint8Array(64*last.input);
  input[last.input-last.rows]=40;
  input[last.input-1]=9;
  zero.s[2*last.rows]=2;
  zero.w[((2*8+7)*last.rows)*last.input+last.input-1]=1;
  // shift=4 reads the last channel from the next row.
  input[9*last.input-1]=7;
  assert.equal(runLayer(zero,input,tags(y,seed),2)[0],23);
  assert.equal(runLayer(zero,input,tags([3,9,6,0,6,1],seed),2)[0],16);
  console.log('SCD2 classic script parity, edge modes, Euler, experts, unshifted skip and certificate checks passed');
}
main().catch(e=>{console.error(e.stack.slice(0,1200));process.exitCode=1;});
