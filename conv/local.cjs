// Shared 2x2 convolution. Load a neighborhood once, reuse it for all four phases.
// Each position stores a 20-bit correction and its 16-lane words in channel order.
function local(k) {
  const last = k === 4;
  const inputs = [], mac = [];
  for (let j=0;j<k;j++) {
    if (j%(k/4)===0) {
      inputs.push("var v"+j+"=p"+(j/(k/4))+".beginParse(); offset+=v"+j+".loadUint(20);");
    }
    inputs.push("val x"+(k-1-j)+"=v"+(j-j%(k/4))+".loadUint(246);");
    if(j>0 && j%4===0) mac.push("s=s.loadRef().beginParse();");
    mac.push("val w"+j+"=s.loadUint(252);");
    mac.push("a+=mulDivFloor(x"+j+",w"+j+" & mask,1<<240)&65535;");
    mac.push("b+=mulDivFloor(x"+j+",(w"+j+">>6) & mask,1<<240)&65535;");
  }
  return `
fun conv${k}(p0:cell,p1:cell,p2:cell,p3:cell,weights:cell,mask:int):${last?"int":"array<cell>"} {
    var offset=0;
    ${inputs.join("\n")}
    var cursor=weights.beginParse();
    ${last?"var result=0; var width=5;":"var result:array<cell> = []; repeat(4){var block=beginCell(); var sum=0;"}
    repeat(${last?1:k/8}) {
        var coeff=cursor;
        var page=cursor.loadRef();
        cursor=cursor.loadRef().beginParse();
        ${last?"":"var packed=0;"}
        repeat(8) {
            var a= -offset;
            var b= -offset;
            var s=page.beginParse();
            ${mac.join("\n")}
            a=max(0,min(${last?"(1<<width)-1":"63"},(a*coeff.loadUint(20)+coeff.loadInt(40))>>18));
            b=max(0,min(${last?"7":"63"},(b*coeff.loadUint(20)+coeff.loadInt(40))>>18));
            page=s.loadRef();
            ${last?"result=(result<<(width+3))|(a<<3)|b; width=8-width;":"packed=(packed<<32)|(a<<16)|b; sum+=a+b;"}
        }
        ${last?"":"block.storeUint(packed,246);"}
    }
    ${last?"":"result.push(beginCell().storeUint(sum<<5,20).storeSlice(block.endCell().beginParse()).endCell());}"}
    return result;
}
`;
}
module.exports = [16,8,4].map(local).join("\n");