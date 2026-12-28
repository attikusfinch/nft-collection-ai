import "@stdlib/gas-payments"
import "network"
import "Parameters"

// One outstanding STEP only. Its small initial gas limit is raised after
// authenticating both sender and checkpoint. The remaining credit never
// travels in a message.
fun ticket():coins {return calculateGasFee(0,25000);}
fun envelope():coins {return calculateForwardFee(0,1024,2);}
fun delivery():coins {return ITEM_VALUE+calculateForwardFee(0,420000,590);}
fun quote(k:int,slack:bool):coins {
    val n=STEPS-k;
    val gas=calculateGasFee(0,remainingGas(k))+n*calculateGasFee(0,100);
    return delivery()+n*envelope()+(slack?(gas*105+99)/100:(gas as int));
}
fun costBound():coins {
    return quote(0,true)+calculateGasFee(0,360000)+3*envelope()+ticket();
}
fun annual(extra:int):coins {
    return calculateStorageFee(0,365*86400,STATE_BITS+extra*1023,STATE_CELLS+extra);
}
