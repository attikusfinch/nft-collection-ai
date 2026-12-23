// The fitted projections supply all three DC scans of a progressive JPEG.
// The high-frequency coefficients are coded once for each learned pose.
function parse(raw){
  if(String.fromCharCode(...raw.subarray(0,4))!=='SCJ2')throw Error('Invalid JPEG model');
  let off=4;
  function signed(n){
    const values=new Int8Array(raw.buffer,raw.byteOffset+off,n);
    off+=n;
    return values;
  }
  const weights=signed(960*7*384),dc=signed(960*384),adjust=signed(960*12);
  const headers=raw.subarray(off,off+240*456);
  off+=headers.length;
  const sizes=new DataView(raw.buffer,raw.byteOffset+off,1920);
  off+=1920;
  const ends=[];
  for(let i=0;i<960;i++){
    const n=sizes.getUint16(2*i,true);
    ends.push(raw.subarray(off,off+n));
    off+=n;
  }
  if(off!==raw.length)throw Error('Invalid JPEG scan sizes');
  return {weights,dc,adjust,headers,ends};
}

function encode(value){
  const k=32-Math.clz32(Math.abs(value));
  if(k>7)throw Error('DC magnitude overflow');
  const amplitude=value<0?(1<<k)-1+value:value;
  return 256-(2<<k)+amplitude;
}

function scan(model,table,theme,seed){
  if(!Number.isInteger(seed)||seed<0||seed>=524288||!Number.isInteger(theme)||
      theme<0||theme>=63||theme>=15&&theme<=17)throw Error('Invalid input');
  const o=theme>=18?theme-3:theme;
  const pos=16*o+(seed>>>15),light=(seed^(seed>>>7)^(seed>>>14))&3;
  const z=new Int32Array(7);
  let n=seed&65535;
  for(let i=0;i<9;i++){
    n=(Math.imul(n,1664525)+1013904223)>>>0;
    if(i>=2)z[i-2]=table[n>>>24]-32;
  }
  const data=new Uint8Array(404);
  let j=0;
  for(let c=0;c<3;c++){
    if(c>0){
      data.set([255,218,0,8,1,c+1,0,0,0,0],j);
      j+=10;
    }
    const start=c===0?0:c===1?256:320;
    const end=c===0?256:start+64;
    let previous=-model.adjust[(4*pos+light)*3+c];
    for(let i=start;i<end;i++){
      let dot=64;
      for(let k=0;k<7;k++)dot+=z[k]*model.weights[384*(7*pos+k)+i];
      const value=model.dc[pos*384+i]+(dot>>7);
      data[j++]=encode(value-previous);
      previous=value;
    }
  }
  return {pos,data,light,o};
}
function decode(model,table,theme,seed){
  const {pos,data,light,o}=scan(model,table,theme,seed);
  const at=456*(4*o+light);
  const end=model.ends[pos];
  const jpeg=new Uint8Array(860+end.length);
  jpeg.set(model.headers.subarray(at,at+456));
  jpeg.set(data,456);
  jpeg.set(end,860);
  return jpeg;
}
module.exports={parse,decode,scan,encode};
