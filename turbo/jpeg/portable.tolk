import "Orders"
import "render"
import "kernel"
import "shared"

fun renderItem(index:int,content:cell):cell {
    var s=content.beginParse();
    val theme=s.loadUint(8);
    val seed=s.loadUint(19);
    val table=s.loadRef();
    val pose=s.loadRef();
    val head=s.loadRef();
    s.assertEnd();
    val light=(seed^(seed>>7)^(seed>>14))&3;
    val scans=jpegScans(latent(seed,table),pose,light);
    return itemMetadata(index,theme,seed,withHeader(scans,head));
}
