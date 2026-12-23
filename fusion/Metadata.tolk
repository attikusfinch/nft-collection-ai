import "@stdlib/strings"
import "Parameters"
import "network"

struct Config {
    owner: address
    itemCode: cell
    profile: cell
    lexicon: cell
}

fun destination(cfg:Config,index:int):AutoDeployAddress {
    val data=beginCell().storeUint(index,64).storeAddress(contract.getAddress()).endCell();
    return {workchain:0,stateInit:{code:cfg.itemCode,data}};
}

fun attribute(label:slice,value:slice,next:cell?):cell {
    var b=beginCell().storeSlice("{\"trait_type\":\"".beginParse()).storeSlice(label)
        .storeSlice("\",\"value\":\"".beginParse()).storeSlice(value).storeSlice("\"}".beginParse());
    if (next==null) {b.storeUint(93,8);}
    else {b.storeUint(44,8).storeRef(next);}
    return b.endCell();
}

fun itemMetadata(i:int,attrs:int,seed:int,image:cell):cell {
    val coats=array<slice> ["white".beginParse(),"black".beginParse(),"ginger".beginParse(),"silver".beginParse()];
    val gear=array<slice> ["bare".beginParse(),"crown".beginParse(),"glasses".beginParse(),"wizard".beginParse(),
        "cowboy".beginParse(),"chef".beginParse(),"headphones".beginParse(),"pirate".beginParse(),
        "santa".beginParse(),"wreath".beginParse(),"tophat".beginParse(),"beanie".beginParse()];
    val scene=array<slice> ["space".beginParse(),"beach".beginParse(),"roses".beginParse(),"library".beginParse(),
        "snow".beginParse(),"sunflowers".beginParse(),"pumpkins".beginParse(),"neon".beginParse()];
    val views=array<slice> ["front".beginParse(),"left".beginParse(),"right".beginParse(),
        "tilted".beginParse(),"up".beginParse()];
    val necks=array<slice> ["none".beginParse(),"scarf".beginParse(),"bowtie".beginParse(),"bell".beginParse(),
        "pearls".beginParse(),"bandana".beginParse(),"lei".beginParse(),"heart".beginParse()];
    val styles=HAS_WARDROBE ? array<slice> ["illustration".beginParse(),"photo".beginParse()] : array<slice> ["painting".beginParse(),"cartoon".beginParse(),"photo".beginParse()];
    val c=coats.get((attrs>>6)&3);
    val g=gear.get(((attrs>>3)&7)|((attrs>>12)&8));
    val w=scene.get(attrs&7);
    val a7=HAS_EXTRA ? attribute("Style".beginParse(),styles.get(HAS_WARDROBE ? (attrs>>14)&1 : attrs>>13),null) : null;
    val a6=HAS_EXTRA ? attribute("Neckwear".beginParse(),necks.get((attrs>>11)&(HAS_WARDROBE ? 7 : 3)),a7) : null;
    val a5=HAS_VIEW ? attribute("View".beginParse(),views.get((attrs>>8)&7),a6) : null;
    val a4=attribute("Setting".beginParse(),w,a5);
    val a3=attribute("Accessory".beginParse(),g,a4);
    val a2=attribute("Coat".beginParse(),c,a3);
    val a1=attribute("Seed".beginParse(),seed.toDecimalString().beginParse(),a2);
    var fields:map<uint256,cell> = [];
    fields.set("name".sha256(),beginCell().storeUint(0,8).storeSlice("Studio Cats Fusion #".beginParse())
        .storeSlice(i.toDecimalString().beginParse()).endCell());
    val intro=FRAME_SIZE==256?"256x256 neural kitten / ".beginParse():FRAME_SIZE==128?"128x128 neural kitten / ".beginParse():"64x64 neural kitten / ".beginParse();
    fields.set("description".sha256(),beginCell().storeUint(0,8).storeSlice(intro)
        .storeSlice(c).storeSlice(" / ".beginParse()).storeSlice(g).storeSlice(" / ".beginParse())
        .storeSlice(w).storeSlice(" / TVM".beginParse()).endCell());
    fields.set("attributes".sha256(),beginCell().storeUint(0,8).storeUint(91,8).storeRef(a1).endCell());
    fields.set("image_data".sha256(),CHUNKED_IMAGE?image:beginCell().storeUint(0,8).storeRef(image).endCell());
    return beginCell().storeUint(0,8).storeDict(fields.toLowLevelDict()).endCell();
}

fun issue(cfg:Config,index:int,buyer:address,metadata:cell) {
    val body=beginCell().storeUint(0x494e4954,32).storeUint(index,64)
        .storeAddress(buyer).storeRef(metadata).endCell();
    createMessage({bounce:BounceMode.Only256BitsOfBody,dest:destination(cfg,index),
        value:ITEM_VALUE,body}).send(SEND_MODE_PAY_FEES_SEPARATELY | SEND_MODE_BOUNCE_ON_ACTION_FAIL);
}

fun fieldsOf(profile:cell):map<uint256,cell> {
    var s=profile.beginParse();
    assert(s.loadUint(8)==0) throw 410;
    return createMapFromLowLevelDict<uint256,cell>(s.loadDict());
}

fun editProfile(mutate cfg:Config,name:cell,image:cell) {
    var label=name.beginParse();
    assert(label.loadUint(8)==0 && label.remainingRefsCount()==0) throw 410;
    val bits=label.remainingBitsCount();
    assert(bits>0 && bits<=768 && bits%8==0) throw 410;
    var part=image.beginParse();
    assert(part.loadUint(8)==0) throw 410;
    assert(part.preloadUint(64)==0x68747470733a2f2f || part.preloadUint(56)==0x697066733a2f2f) throw 410;
    var size=0;
    var depth=0;
    while (true) {
        depth+=1;
        val n=part.remainingBitsCount();
        assert(depth<=4 && n>0 && n%8==0) throw 410;
        size+=n/8;
        if (part.remainingRefsCount()==0) {break;}
        assert(part.remainingRefsCount()==1) throw 410;
        part=part.loadRef().beginParse();
    }
    assert(size>8 && size<=500) throw 410;
    var fields=fieldsOf(cfg.profile);
    fields.set("name".sha256(),name);
    fields.set("image".sha256(),image);
    cfg.profile=beginCell().storeUint(0,8).storeDict(fields.toLowLevelDict()).endCell();
}
