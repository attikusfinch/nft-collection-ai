function infer(bytes,theme,seed) {
  if (!Number.isInteger(theme)||theme<0||theme>=63||Math.floor(theme/3)===5||
    !Number.isInteger(seed)||seed<0||seed>=524288) throw Error("Invalid request");
  const view=new DataView(bytes.buffer,bytes.byteOffset,bytes.length);
  let pos=256+63*32;
  const bank=Math.floor((theme>=18?theme-3:theme)/15);
  const dense=(d,n,shared,last=false)=>{
    const g=shared?0:bank, groups=shared?1:4;
    const weight=new Int8Array(bytes.buffer,bytes.byteOffset+pos+g*d*n,d*n);
    pos+=groups*d*n;
    const mult=Array.from({length:n},(_,i)=>view.getUint32(pos+(g*n+i)*4,true));
    pos+=groups*n*4;
    const bias=Array.from({length:n},(_,i)=>Number(view.getBigInt64(pos+(g*n+i)*8,true)));
    pos+=groups*n*8;
    return (x,y)=>{
      for(let j=0;j<n;j++){
        let dot=0;
        for(let k=0;k<d;k++)dot+=x[k]*weight[j*d+k];
        y[j]=Math.min(last?(j%4===0?31:7):63,Math.max(0,Math.floor((dot*mult[j]+bias[j])/262144)));
      }
      return y;
    };
  };
  let x=new Uint8Array(64);
  for(let j=0;j<32;j++){
    seed=(1664525*seed+1013904223)>>>0;
    x[j]=bytes[seed>>>24];
    x[j+32]=bytes[256+32*theme+j];
  }
  for(const n of [128,128,1024]) x=dense(x.length,n,n===128)(x,new Uint8Array(n));
  for(const [side,d,h] of [[4,64,32],[8,32,16],[16,16,4]]){
    const f=dense(d*4,h*4,false,side===16), z=new Uint8Array(4*side*side*h);
    const input=new Uint8Array(4*d),output=new Uint8Array(4*h);
    for(let i=0;i<side;i++) for(let j=0;j<side;j++){
      for(let p=0;p<4;p++){
        const shift=(a,b)=>side===8?Math.max(0,a-b):Math.min(side-1,a+b);
        const src=(shift(i,p>>1)*side+shift(j,p&1))*d;
        input.set(x.subarray(src,src+d),p*d);
      }
      f(input,output);
      for(let p=0;p<4;p++){
        const off=(side===8?3-p:p)*h;
        const dst=((i*2+(p>>1))*side*2+2*j+(p&1))*h;
        z.set(output.subarray(off,off+h),dst);
      }
    }
    x=z;
  }
  const out=new Uint8Array(16384);
  for(let k=0;k<1024;k++){
    const j=4*k,code=(x[j]<<9)|(x[j+1]<<6)|(x[j+2]<<3)|x[j+3];
    const src=pos+code*16,dst=512*(k>>5)+4*(k&31);
    for(let r=0;r<4;r++)out.set(bytes.subarray(src+4*r,src+4*r+4),dst+128*r);
  }
  return out;
}
module.exports=infer;