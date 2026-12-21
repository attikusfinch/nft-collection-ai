function infer(bytes,theme,seed) {
  if (!Number.isInteger(theme)||theme<0||theme>=63||Math.floor(theme/3)===5||
    !Number.isInteger(seed)||seed<0||seed>=524288) throw Error("Invalid request");
  const view=new DataView(bytes.buffer,bytes.byteOffset,bytes.length);
  const mode=seed>>>18,style=(seed>>>16)&3;
  seed &= 65535;
  const baseSize=2781408; const header=256+63*32;
  let pos=header+mode*(baseSize-header)/2;
  const bank=Math.floor((theme>=18?theme-3:theme)/15);
  const dense=(d,n,shared,last=false)=>{
    const g=shared?0:bank, groups=shared?1:4;
    const weight=new Int8Array(bytes.buffer,bytes.byteOffset+pos+g*d*n,d*n);
    pos+=groups*d*n;
    const mult=Array.from({length:n},(_,i)=>view.getUint32(pos+(g*n+i)*4,true));
    pos+=groups*n*4;
    const bias=Array.from({length:n},(_,i)=>Number(view.getBigInt64(pos+(g*n+i)*8,true)));
    pos+=groups*n*8;
    return (x,y,skip)=>{
      for(let j=0;j<n;j++){
        let dot=0;
        for(let k=0;k<d;k++)dot+=x[k]*weight[j*d+k];
        y[j]=Math.min(last?255:63,Math.max(0,Math.floor((dot*mult[j]+bias[j])/262144)+(skip?skip[j]-128:0)));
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
  {x[0]=(style&1)*63;x[1]=(style>>1)*63;}
  for(let i=0;i<2;i++) x=dense(x.length,128,true)(x,new Uint8Array(128));
  const plan=new Uint8Array(256);
  plan.set(x);
  dense(128,128,false)(x,plan.subarray(128));
  x=dense(256,1024,false)(plan,new Uint8Array(1024));
  for(const [side,d,h] of [[4,64,32],[8,32,16],[16,16,16]]){
    const f=dense(d*4,h*4,false,side===16), z=new Uint8Array(4*side*side*h);
    const input=new Uint8Array(4*d),output=new Uint8Array(4*h);
    for(let i=0;i<side;i++) for(let j=0;j<side;j++){
      for(let p=0;p<4;p++){
        const shift=(a,b)=>side===8?Math.max(0,a-b):Math.min(side-1,a+b);
        const src=(shift(i,p>>1)*side+shift(j,p&1))*d;
        input.set(x.subarray(src,src+d),p*d);
      }
      f(input,output);
      if(side===16){
        for(let r=0;r<8;r++)z.set(output.subarray(r*8,r*8+8),128*(8*i+r)+8*j);
        continue;
      }
      for(let p=0;p<4;p++){
        const off=(side===8?3-p:p)*h;
        const dst=((i*2+(p>>1))*side*2+2*j+(p&1))*h;
        z.set(output.subarray(off,off+h),dst);
      }
    }
    x=z;
  }
  pos=baseSize;
  const hidden=dense(80,64,true), correction=dense(64,64,true,true);
  const ordinal=theme-(theme>=18?3:0);
  let offset=pos+577*(ordinal*8+style*2+mode);
  const origin=bytes[offset++];
  const top=(origin>>4)*8, left=(origin&15)*8;
  const input=new Uint8Array(80), h=new Uint8Array(64), result=new Uint8Array(64);
  const original=new Uint8Array(64);
  for(let y=0;y<48;y+=8)for(let u=0;u<48;u+=8){
    const base=128*(top+y)+left+u;
    for(let r=0;r<8;r++) original.set(x.subarray(base+128*r,base+128*r+8),8*r);
    for(let i=0;i<64;i++) input[i]=original[i]>>2;
    input.set(bytes.subarray(offset,offset+16),64);
    offset+=16;
    correction(hidden(input,h),result,original);
    for(let r=0;r<8;r++) x.set(result.subarray(8*r,8*r+8),base+128*r);
  }
  return x;
}
module.exports=infer;