// In multi-step sales the timeout belongs to the separate running job.
const DIRECT_IMAGE = false

struct Order {
    buyer: address
    theme: uint8
    seed: uint19
}

@inline
fun Order.stamp(mutate self) {}
@inline
fun Order.updatedAt(self):int {return 0;}

@inline
fun Order.request(self,index:int,_pages:map<uint10,cell>):cell {
    return beginCell().storeUint(self.theme,8).storeUint(self.seed,19).storeUint(index,64).endCell();
}
