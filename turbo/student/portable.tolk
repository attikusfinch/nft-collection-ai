import "Orders"
import "render"
import "kernel"
import "shared"

// This item can reconstruct all TEP-64 metadata without reading any other
// contract. Only the selected network branch travels with the token.
fun renderItem(index:int,content:cell):cell {
    var s=content.beginParse();
    val theme=s.loadUint(8);
    val seed=s.loadUint(19);
    val tail=WEBP ? beginCell().endCell() : GIF ? beginCell().storeUint(0x0181003b,32).endCell() : beginCell().storeSlice(s.loadBits(64)).storeUint(0x0000000049454e44ae426082,96).endCell();
    val table=s.loadRef();
    val pose=s.loadRef();
    val net=s.loadRef();
    val head=s.loadRef();
    s.assertEnd();
    val pixels=render(latent(seed,table),pose,net,tail,true);
    return itemMetadata(index,theme,seed,withHeader(pixels,head));
}
