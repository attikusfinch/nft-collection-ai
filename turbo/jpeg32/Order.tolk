import "shared"
import "strategy"
import "render"
import "Edition"

// There is no intermediate generator state. The same dictionary entry
// reserves the buyer, immutable parameters and time of the last attempt.
const DIRECT_IMAGE = true

struct Order {
    buyer: address
    theme: uint8
    seed: uint19
    updated:uint32 = 0
}

@inline
fun Order.stamp(mutate self) {self.updated=blockchain.now();}
@inline
fun Order.updatedAt(self):int {return self.updated;}

@inline
fun Order.request(self,index:int,pages:Model):cell {
    val seed=self.seed;
    var b=beginCell();
    if(ON_READ){b.storeUint(index,12);}
    b.storeUint(self.theme,8).storeUint(seed,19);
    if(ON_READ){return b.endCell();}
    val o=ordinal(self.theme);
    val light=(seed^(seed>>7)^(seed>>14))&3;
    val pose=selectPose(pages,o,seed);
    val bank=selectBank(pages,o,seed);
    val h=header(pages.mustGet(HEADERS+light),o);
    if(PORTABLE){return b.storeRef(bank).storeRef(pose).storeRef(h).endCell();}
    val scans=jpegScans(seed,pose,light,bank);
    return b.storeRef(assembleHeader(scans,h)).endCell();
}
