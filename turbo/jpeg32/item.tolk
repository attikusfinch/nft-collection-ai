import "Orders"
import "Edition"
import "strategy"
import "render"

// The default item holds an entire JPEG snake at mint time. Rebuilding
// name, traits and description in the getter saves paid compute and cells.
fun renderItem(index:int,content:cell):cell {
    var s=content.beginParse();
    val theme=s.loadUint(8);
    val seed=s.loadUint(19);
    var image=s.loadRef();
    if(PORTABLE){
        val pose=s.loadRef();
        val head=s.loadRef();
        val light=(seed^(seed>>7)^(seed>>14))&3;
        image=assembleHeader(jpegScans(seed,pose,light,image),head);
    }
    s.assertEnd();
    return itemMetadata(index,theme,seed,image);
}
