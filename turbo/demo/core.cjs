// Browser and Node share the scalar decoders. No RPC, canvas or wallet
// dependency is needed to compare raw model outputs.
const prism=require('../../compact/sandbox/infer.cjs');
const compact=require('../student/infer.cjs');
const delta=require('../delta/infer.cjs');
const jpeg=require('../jpeg/infer.cjs');
const jpeg32=require('../jpeg32/infer.cjs');

// A 32-bit word fits five base85 characters. This alphabet needs no
// escaping in an HTML script containing JSON. The tail is zero-padded.
const alphabet='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!#$%()*+,-./:;=?@[]^_{}';
function decode85(encoded){
  const [size,data]=encoded;
  if(data.length!==5*Math.ceil(size/4))throw Error('Invalid stream length');
  const codes=new Int16Array(128).fill(-1);
  for(let i=0;i<alphabet.length;i++)codes[alphabet.charCodeAt(i)]=i;
  const out=new Uint8Array(4*Math.ceil(size/4));
  const view=new DataView(out.buffer);
  for(let i=0,j=0;i<data.length;j+=4){
    let v=0;
    for(let k=0;k<5;k++){
      const code=codes[data.charCodeAt(i++)];
      if(!(code>=0))throw Error('Bad character');
      v=v*85+code;
    }
    if(v>4294967295)throw Error('Overflow');
    view.setUint32(j,v);
  }
  return out.subarray(0,size);
}
async function unpack(encoded){
  const bytes=decode85(encoded);
  const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}
async function load(payload){
  const [a,b,c,d,j,p,s]=await Promise.all(payload.map(unpack));
  // Keep byte planes together during compression. Undo the permutation
  // once, before passing the original weights to the scalar decoders.
  const restore=(data,offset,count,stride)=>{
    const saved=data.slice(offset,offset+count*stride);
    let k=0;
    for(let i=0;i<stride;i++)for(let n=0;n<count;n++)data[offset+i+n*stride]=saved[k++];
  };
  restore(c,114688,960*1024,6);
  restore(j,4,960,7*384);
  for(let i=3;i<p.length;i++)p[i]+=p[i-3];
  const table=a.subarray(0,256),dm=delta.parse(d),jm=jpeg.parse(j),sm=jpeg32.parse(s);
  if(a.length!==3069120||a.length!==b.length||c.length!==6012928||p.length!==60*3072)
    throw Error('Incomplete model');
  function render(theme,seed){
    const o=theme>=18?theme-3:theme;
    const light=(seed^(seed>>>7)^(seed>>>14))&3;
    const offset=(4*o+light)*768;
    function rgba(indices,display){
      const data=new Uint8ClampedArray(4*indices.length);
      for(let i=0;i<indices.length;i++){
        const src=offset+3*display(indices[i]);
        data[4*i]=p[src];
        data[4*i+1]=p[src+1];
        data[4*i+2]=p[src+2];
        data[4*i+3]=255;
      }
      return data;
    }
    return [
      rgba(prism(seed>>>15&1?b:a,theme,seed),x=>x),
      rgba(compact(c,table,theme,seed),x=>Math.max(0,Math.min(255,2*x-128))),
      rgba(delta.decode(dm,table,theme,seed),x=>delta.display(dm.scale,x)),
      jpeg.decode(jm,table,theme,seed),
      jpeg32.decode(sm,table,theme,seed)
    ];
  }
  return render;
}
module.exports={load,alphabet,decode85};
