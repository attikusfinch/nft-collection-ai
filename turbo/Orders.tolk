import "@stdlib/strings"
import "Edition"
import "Order"

const EDITION_SIZE = 60 * THEME_LIMIT

// TEP-66. The collection owner receives 5% on participating marketplaces.
const ROYALTY_NUMERATOR = 5
const ROYALTY_DENOMINATOR = 100

// Per theme draw state. Orders 0..63 follow the offline queue, shuffled inside
// each consecutive quartet; later orders shuffle the 16 slots in each round.
struct Draw {
    issued: uint20
    taken: uint16
}
// Immutable queue of one theme, encoded from its 64 seeds (see collection.cjs):
// order:    64 x (slot:uint4, k:uint2), queue position p at bit 6p; seed p is
//           (slot << 15) | low, where low is the k-th (0..3) reserved low part
//           of that slot in order of appearance in the queue.
// reserved: 16 x 4 x uint15, slot s at bit 60s, its k-th low part at +15k.
struct Queue {
    order: bits384
    reserved: cell
}
struct Fixed {
    metadata: cell
    queue: map<uint8, Queue>
}
struct Collection {
    owner: address
    generator: address
    next: uint64
    price: coins
    itemCode: cell
    fixed: Cell<Fixed>
    minted: uint32
    pending: map<uint64, Order>
    draws: map<uint8, Draw>
}

fun issued(s: Collection, theme: int): int {
    val entry = s.draws.get(theme);
    return entry.isFound ? entry.loadValue().issued : 0;
}

// Prefer the least used coat when the user gives only the scene.
fun chooseCoat(s: Collection, base: int): int {
    var best = THEME_LIMIT + 1;
    var chosen = base;
    var ties = 0;
    var i = base;
    repeat(3) {
        val n = issued(s,i);
        if (n < best) { best = n; chosen = i; ties = 1; }
        else if (n == best) {
            ties += 1;
            if (random.range(ties) == 0) { chosen = i; }
        }
        i += 1;
    }
    return chosen;
}

fun queueOf(state: Collection, theme: int): Queue {
    return state.fixed.load().queue.mustGet(theme >= 18 ? theme - 3 : theme, 409);
}

fun reservedLow(q: Queue, slot: int, k: int): int {
    var r = q.reserved.beginParse();
    r.skipBits(60*slot + 15*k);
    return r.loadUint(15);
}

// Seed at queue position pos (0..63) of the theme.
fun queueSeed(q: Queue, pos: int): int {
    var o = q.order as slice;
    o.skipBits(6*pos);
    val slot = o.loadUint(4);
    val k = o.loadUint(2);
    return (slot << 15) | reservedLow(q, slot, k);
}

// Random untaken position among the low `size` bits of `taken`.
fun pickUntaken(taken: int, size: int, left: int): int {
    var rank = random.range(left);
    var slot = -1;
    var j = 0;
    repeat(size) {
        if ((taken & (1 << j)) == 0) {
            if (rank == 0) { slot = j; }
            rank -= 1;
        }
        j += 1;
    }
    assert (slot >= 0) throw 407;
    return slot;
}

fun drawSeed(mutate state: Collection, theme: int): int {
    val old = state.draws.get(theme);
    var d: Draw = old.isFound ? old.loadValue() : {issued:0,taken:0};
    assert(d.issued < THEME_LIMIT) throw 406;
    val q = queueOf(state, theme);
    var seed = 0;
    if (d.issued < 64) {
        val left = 4 - (d.issued % 4);
        val j = pickUntaken(d.taken, 4, left);
        seed = queueSeed(q, (d.issued & ~3) + j);
        d.taken = left == 1 ? 0 : (d.taken | (1 << j));
    } else {
        val left = 16 - (d.issued % 16);
        val slot = pickUntaken(d.taken, 16, left);
        val round = d.issued / 16;
        var low = round;
        var k = 0;
        repeat(4) {
            if (reservedLow(q, slot, k) == round) { low = k; }
            k += 1;
        }
        seed = (slot << 15) | low;
        d.taken = left == 1 ? 0 : (d.taken | (1 << slot));
    }
    d.issued += 1;
    state.draws.set(theme,d);
    return seed;
}

fun attribute(label: slice, value: slice, next: cell?): cell {
    var b = beginCell().storeSlice("{\"trait_type\":\"".beginParse()).storeSlice(label)
        .storeSlice("\",\"value\":\"".beginParse()).storeSlice(value).storeSlice("\"}".beginParse());
    if (next != null) { b.storeUint(44,8).storeRef(next); }
    else { b.storeUint(93,8); }
    return b.endCell();
}

fun destination(code: cell, index: int): AutoDeployAddress {
    val data = beginCell().storeUint(index, 64).storeAddress(contract.getAddress()).endCell();
    return { workchain: 0, stateInit: { code, data } };
}

fun metadataFields(metadata: cell): map<uint256, cell> {
    var data = metadata.beginParse();
    assert (data.loadUint(8) == 0) throw 410;
    return createMapFromLowLevelDict<uint256, cell>(data.loadDict());
}

// TEP-64 snake values. Keep the name in a single cell and bound the URI chain.
fun checkImageUri(image: cell) {
    var part = image.beginParse();
    assert (part.loadUint(8) == 0) throw 410;
    assert (part.preloadUint(64) == 0x68747470733a2f2f || part.preloadUint(56) == 0x697066733a2f2f) throw 410;
    var size = 0;
    repeat (4) {
        val n = part.remainingBitsCount();
        assert (n > 0 && n % 8 == 0) throw 410;
        size += n / 8;
        if (part.remainingRefsCount() == 0) {
            assert (size > 8 && size <= 500) throw 410;
            return;
        }
        assert (part.remainingRefsCount() == 1) throw 410;
        part = part.loadRef().beginParse();
    }
    throw 410;
}

@inline
fun itemMetadata(i:int, theme:int, seed:int, png:cell): cell {
    var fields: map<uint256, cell> = [];
    fields.set("name".sha256(), beginCell().storeUint(0, 8).storeSlice("Studio Cats #".beginParse())
        .storeSlice(i.toDecimalString().beginParse()).endCell());
    val poses = array<slice> ["lying".beginParse(), "sitting".beginParse(), "standing".beginParse(), "on the Moon".beginParse(), "eating".beginParse(), "".beginParse(), "pirate".beginParse(), "chef".beginParse(), "DJ".beginParse(), "in the library".beginParse(), "in a flower basket".beginParse(), "in the snow".beginParse(), "Crown of Dawn".beginParse(), "Star Mage".beginParse(), "Orbit Keeper".beginParse(), "Sunflowers".beginParse(), "Cowboy".beginParse(), "Pumpkin Night".beginParse(), "Scholar".beginParse(), "Rose Garden".beginParse(), "Cardboard Castle".beginParse()];
    val coats = array<slice> ["white".beginParse(), "black".beginParse(), "ginger".beginParse()];
    val a4 = attribute("Coat".beginParse(), coats.get(theme%3), null);
    val a3 = attribute("Scene".beginParse(), poses.get(theme/3), a4);
    val a1 = attribute("Seed".beginParse(), seed.toDecimalString().beginParse(), a3);
    fields.set("attributes".sha256(), beginCell().storeUint(0,8).storeUint(91,8).storeRef(a1).endCell());
    fields.set("description".sha256(), beginCell().storeUint(0, 8)
        .storeSlice("128x128 ".beginParse()).storeSlice(coats.get(theme % 3))
        .storeSlice(" kitten, ".beginParse()).storeSlice(poses.get(theme / 3))
        .storeSlice(", seed ".beginParse()).storeSlice(seed.toDecimalString().beginParse()).endCell());
    fields.set("image_data".sha256(), beginCell().storeUint(0, 8).storeRef(png).endCell());
    return beginCell().storeUint(0, 8).storeDict(fields.toLowLevelDict()).endCell();
}

@inline
fun sendItem(state: Collection, i:int, o:Order, content:cell) {
    val body = beginCell().storeUint(0x494e4954, 32).storeUint(i, 64).storeAddress(o.buyer).storeRef(content).endCell();
    createMessage({bounce: BounceMode.Only256BitsOfBody, dest: destination(state.itemCode, i),
        value: ITEM_VALUE, body}).send(SEND_MODE_PAY_FEES_SEPARATELY | SEND_MODE_BOUNCE_ON_ACTION_FAIL);
}

@inline
fun issue(state: Collection, i:int, o:Order, theme:int, seed:int, png:cell) {
    sendItem(state,i,o,itemMetadata(i,theme,seed,png));
}

@inline
fun drawOrder(mutate state:Collection, requested:int):(int,int) {
    var theme=requested;
    random.initialize();
    if (theme == 255) {
        // Reservoir sampling among themes with remaining capacity.
        var options = 0;
        var k = 0;
        repeat (60) {
            val candidate = k < 15 ? k : k + 3;
            if (issued(state, candidate) < THEME_LIMIT) {
                options += 1;
                if (random.range(options) == 0) { theme = candidate; }
            }
            k += 1;
        }
        assert (options > 0) throw 406;
    } else if (theme >= 128 && theme <= 148 && theme != 133) {
        theme = chooseCoat(state,(theme-128)*3);
    }
    assert (theme < 63 && (theme < 15 || theme > 17)) throw 404;
    val seed = drawSeed(mutate state,theme);
    return (theme,seed);
}

@inline
fun editProfile(mutate state:Collection,name:cell,image:cell) {
    var label = name.beginParse();
    assert (label.loadUint(8) == 0 && label.remainingRefsCount() == 0) throw 410;
    val bits = label.remainingBitsCount();
    assert (bits > 0 && bits <= 768 && bits % 8 == 0) throw 410;
    checkImageUri(image);
    var fixed = state.fixed.load();
    var fields = metadataFields(fixed.metadata);
    fields.set("name".sha256(), name);
    fields.set("image".sha256(), image);
    fixed.metadata = beginCell().storeUint(0,8).storeDict(fields.toLowLevelDict()).endCell();
    state.fixed = fixed.toCell();
}

@inline
fun supplyOf(state:Collection):(int,int,int,int) {
    var sold = 0;
    var k = 0;
    repeat (60) {
        val theme = k < 15 ? k : k + 3;
        if (issued(state, theme) >= THEME_LIMIT) {
            sold |= 1 << theme;
        }
        k += 1;
    }
    return (state.minted, state.next, EDITION_SIZE, sold);
}
