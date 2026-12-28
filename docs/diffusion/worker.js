'use strict';
// Hosted pages import infer.js directly. The file: fallback creates a
// Blob worker using the same two functions and accepts a local .bin.
function startStudio() {
  let model;
  function noiseFrame(values,channels) {
    if(model.magic==='SCD3'){
      // Same pixel shuffle as the decoder, without running any weights.
      // Save every plane for inspection, with one real value per pixel.
      const noise=SCD3.unfold(values),planes=channels/4;
      const pixels=new Uint8ClampedArray(16*16*4);
      for(let i=0;i<256;i++){
        pixels.fill(Math.round(noise[i*planes]*255/63),4*i,4*i+3);
        pixels[4*i+3]=255;
      }
      return {size:16,pixels,noise,planes};
    }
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
          const response=await fetch('scd3.bin?v=9df6461d',{cache:'no-cache'});
          if(!response.ok)throw Error('Model '+response.status);
          bytes=await response.arrayBuffer();
        }
        const parsed=SCD3.readModel(bytes);
        if(!['SCD2','SCD3'].includes(parsed.magic)||parsed.T!==4)throw Error('Expected four-step SCD2 or SCD3');
        if(!crypto.subtle)throw Error('Web Crypto unavailable');
        model=parsed;
        postMessage({type:'ready',magic:model.magic});
        return;
      }
      const decoder=model.layers.slice(4);
      const result=await SCD3.infer(model,data.traits,BigInt(data.seed),(name,x,t)=>{
        if(name==='noise')emit(0,x);
        // The intermediate previews decode the predicted clean latent.
        // Euler continues on the original tensors. The final pass is
        // decoded exactly once by infer itself.
        if(name==='L3'&&t+1<model.T)emit(t+1,SCD3.decode(decoder,x));
      });
      emit(4,result);
    }catch(error){postMessage({type:'error',stage:data.type,message:String(error)});}
  };
}
if(typeof importScripts==='function'){
  importScripts('infer.js?v=9df6461d');
  startStudio();
}
