'use strict';
// Hosted pages import infer.js directly. The file: fallback creates a
// Blob worker using the same two functions and accepts a local .bin.
function startStudio() {
  let model;
  function noiseFrame(values,channels) {
    // Tile the 8x8 activation planes without inventing image pixels.
    // The release candidate has 64 planes, one for each channel.
    const n=Math.ceil(Math.sqrt(channels)),size=n*8;
    const pixels=new Uint8ClampedArray(size*size*4);
    for(let i=0;i<channels;i++)for(let p=0;p<64;p++) {
      const row=(i/n|0)*8+(p>>3),col=i%n*8+(p&7);
      const offset=4*(row*size+col);
      pixels.fill(Math.round(values[p*channels+i]*255/63),offset,offset+3);
      pixels[offset+3]=255;
    }
    return {size,pixels};
  }
  function emit(index,rgb) {
    let frame;
    if(index===0)frame=noiseFrame(rgb,model.C);
    else {
      const pixels=new Uint8ClampedArray(128*128*4);
      for(let i=0,j=0;i<rgb.length;i+=3,j+=4){
        pixels[j]=rgb[i]; pixels[j+1]=rgb[i+1]; pixels[j+2]=rgb[i+2]; pixels[j+3]=255;
      }
      frame={size:128,pixels};
    }
    postMessage({type:'frame',index,...frame},[frame.pixels.buffer]);
  }
  self.onmessage=async({data})=>{
    try {
      if(data.type==='load'){
        let bytes=data.bytes;
        if(!bytes){
          const response=await fetch('../model/scd2.bin',{cache:'no-cache'});
          if(!response.ok)throw Error('Model '+response.status);
          bytes=await response.arrayBuffer();
        }
        const parsed=SCD2.readModel(bytes);
        if(parsed.magic!=='SCD2'||parsed.T!==4)throw Error('Expected four-step SCD2');
        if(!crypto.subtle)throw Error('Web Crypto unavailable');
        model=parsed;
        postMessage({type:'ready'});
        return;
      }
      const decoder=model.layers.slice(4);
      const result=await SCD2.infer(model,data.traits,BigInt(data.seed),(name,x,t)=>{
        if(name==='noise')emit(0,x);
        // The intermediate previews decode the predicted clean latent.
        // Euler continues on the original tensors. The final pass is
        // decoded exactly once by infer itself.
        if(name==='L3'&&t+1<model.T)emit(t+1,SCD2.decode(decoder,x));
      });
      emit(4,result);
    }catch(error){postMessage({type:'error',stage:data.type,message:String(error)});}
  };
}
if(typeof importScripts==='function'){
  importScripts('../tvm/infer.js');
  startStudio();
}
