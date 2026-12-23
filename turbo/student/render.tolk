import "kernel"
import "lanes"

// The same decoder is linked into the collection and, for portable NFTs,
// the item's getter. Rows are prepended from bottom right to top left.
fun render(z:Latent,features:cell,net:cell,tail:cell,compact:bool):cell {
    val pose=features.beginParse();
    var image=tail;
    var section=4;
    repeat(4) {
        section-=1;
        var cursor=child(pose,section);
        val weights=child(net.beginParse(),section).beginParse();
        var i=4;
        repeat(4) {
            i-=1;
            (image,cursor)=stripe(z,cursor,child(weights,i),image,compact);
        }
    }
    return image;
}
