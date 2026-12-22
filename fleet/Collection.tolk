import "@stdlib/strings"

// Fleet collection: N (2..12) generators, each with its own model and queues.
// Orders of one theme go round-robin over generators: shard = number of
// earlier orders of that theme % N. Every (shard, theme) pair draws seeds from
// its own queue exactly like the single-generator variety collection.

struct Order {
    buyer: address
    theme: uint8
    seed: uint19
    shard: uint8
}

// Draw state of one (shard, theme). Orders 0..63 follow the offline queue,
// shuffled inside each consecutive quartet; later orders shuffle the 16 slots
// in each round.
struct Draw {
    issued: uint20
    taken: uint16
}
// Immutable queue of one theme of one generator (see collection.cjs):
// order:    64 x (slot:uint4, k:uint2), queue position p at bit 6p; seed p is
//           (slot << 15) | low, where low is the k-th (0..3) reserved low part
//           of that slot in order of appearance in the queue.
// reserved: 16 x 4 x uint15, slot s at bit 60s, its k-th low part at +15k.
struct Queue {
    order: bits384
    reserved: cell
}
struct Shard {
    generator: address
    queue: map<uint8, Queue>
}
struct Fixed {
    metadata: cell
    itemCode: cell
    count: uint8
    shards: map<uint8, Shard>
    index: map<address, uint8>
}
struct Collection {
    owner: address
    next: uint64
    price: coins
    fixed: Cell<Fixed>
    pending: map<uint64, Order>
    // key (shard << 8) | theme
    draws: map<uint16, Draw>
    // orders per theme over all generators
    totals: map<uint8, uint23>
}

fun drawKey(shard: int, theme: int): int { return (shard << 8) | theme; }

fun issued(s: Collection, theme: int): int {
    val entry = s.totals.get(theme);
    return entry.isFound ? entry.loadValue() : 0;
}

fun shardIssued(s: Collection, shard: int, theme: int): int {
    val entry = s.draws.get(drawKey(shard, theme));
    return entry.isFound ? entry.loadValue().issued : 0;
}

// Prefer the least used coat when the user gives only the scene.
fun chooseCoat(s: Collection, base: int): int {
    var best = 8000000;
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

fun shardOf(f: Fixed, shard: int): Shard {
    return f.shards.mustGet(shard, 409);
}

fun queueOf(f: Fixed, shard: int, theme: int): Queue {
    return shardOf(f, shard).queue.mustGet(theme >= 18 ? theme - 3 : theme, 409);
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

// Picks the generator of the next order of the theme and draws its seed.
fun drawSeed(mutate state: Collection, f: Fixed, theme: int): (int, int) {
    val total = issued(state, theme);
    val shard = total % f.count;
    val key = drawKey(shard, theme);
    val old = state.draws.get(key);
    var d: Draw = old.isFound ? old.loadValue() : {issued:0,taken:0};
    assert(d.issued < 16*32768) throw 406;
    val q = queueOf(f, shard, theme);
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
    state.draws.set(key, d);
    state.totals.set(theme, total + 1);
    return (shard, seed);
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

fun onInternalMessage(in: InMessage) {
    var s = in.body;
    if (s.isEmpty()) { return; }
    val op = s.loadUint(32);
    if (op != 0x504e4721) { s.loadUint(64); }
    var state = Collection.fromCell(contract.getData());
    if (op == 0x41434b21) {
        val i = s.loadUint(64);
        assert (destination(state.fixed.load().itemCode, i).addressMatches(in.senderAddress)) throw 401;
        state.pending.delete(i);
        contract.setData(state.toCell());
        return;
    }
    if (op == 0x57495448) {
        assert (in.senderAddress == state.owner) throw 401;
        reserveGramsOnBalance(500000000, RESERVE_MODE_EXACT_AMOUNT);
        createMessage({bounce: BounceMode.NoBounce, dest: state.owner, value: 0})
            .send(SEND_MODE_CARRY_ALL_BALANCE);
        return;
    }
    val f = state.fixed.load();
    if (op == 0x504e4721) {
        val sender = f.index.get(in.senderAddress);
        assert (sender.isFound) throw 401;
        val shard = sender.loadValue();
        val theme = s.loadUint(8);
        val seed = s.loadUint(19);
        val i = s.loadUint(64);
        val order = state.pending.get(i);
        if (!order.isFound) { return; }
        val o = order.loadValue();
        // Only the generator the order was routed to may answer it.
        assert (o.shard == shard) throw 410;
        assert (theme == o.theme && seed == o.seed) throw 408;
        val png = s.loadRef();
        s.assertEnd();
        var fields: map<uint256, cell> = [];
        fields.set("name".sha256(), beginCell().storeUint(0, 8).storeSlice("Studio Cats #".beginParse())
            .storeSlice(i.toDecimalString().beginParse()).endCell());
        val poses = array<slice> ["lying".beginParse(), "sitting".beginParse(), "standing".beginParse(), "on the Moon".beginParse(), "eating".beginParse(), "".beginParse(), "pirate".beginParse(), "chef".beginParse(), "DJ".beginParse(), "in the library".beginParse(), "in a flower basket".beginParse(), "in the snow".beginParse(), "Crown of Dawn".beginParse(), "Star Mage".beginParse(), "Orbit Keeper".beginParse(), "Sunflowers".beginParse(), "Cowboy".beginParse(), "Pumpkin Night".beginParse(), "Scholar".beginParse(), "Rose Garden".beginParse(), "Cardboard Castle".beginParse()];
        val coats = array<slice> ["white".beginParse(), "black".beginParse(), "ginger".beginParse()];
        val a5 = attribute("Generator".beginParse(), (shard as int).toDecimalString().beginParse(), null);
        val a4 = attribute("Coat".beginParse(), coats.get(theme%3), a5);
        val a3 = attribute("Scene".beginParse(), poses.get(theme/3), a4);
        val a1 = attribute("Seed".beginParse(), seed.toDecimalString().beginParse(), a3);
        fields.set("attributes".sha256(), beginCell().storeUint(0,8).storeUint(91,8).storeRef(a1).endCell());
        fields.set("description".sha256(), beginCell().storeUint(0, 8)
            .storeSlice("128x128 ".beginParse()).storeSlice(coats.get(theme % 3))
            .storeSlice(" kitten, ".beginParse()).storeSlice(poses.get(theme / 3))
            .storeSlice(", seed ".beginParse()).storeSlice((o.seed as int).toDecimalString().beginParse()).endCell());
        fields.set("image_data".sha256(), beginCell().storeUint(0, 8).storeRef(png).endCell());
        val content = beginCell().storeUint(0, 8).storeDict(fields.toLowLevelDict()).endCell();
        val body = beginCell().storeUint(0x494e4954, 32).storeUint(i, 64).storeAddress(o.buyer).storeRef(content).endCell();
        createMessage({bounce: BounceMode.Only256BitsOfBody, dest: destination(f.itemCode, i),
            value: 100000000, body}).send(SEND_MODE_PAY_FEES_SEPARATELY | SEND_MODE_BOUNCE_ON_ACTION_FAIL);
        return;
    }
    assert (op == 0x4d494e54 || op == 0x52455452) throw 400;
    assert (in.senderAddress.getWorkchain() == 0) throw 403;
    assert (in.valueCoins >= state.price) throw 402;
    var i = state.next;
    var order: Order;
    if (op == 0x4d494e54) {
        var theme = s.loadUint(8);
        s.assertEnd();
        random.initialize();
        if (theme == 255) {
            theme = random.range(60);
            if (theme >= 15) { theme += 3; }
        } else if (theme >= 128 && theme <= 148 && theme != 133) {
            theme = chooseCoat(state,(theme-128)*3);
        }
        assert (theme < 63 && (theme < 15 || theme > 17)) throw 404;
        val (shard, seed) = drawSeed(mutate state, f, theme);
        order = {buyer:in.senderAddress, theme, seed, shard};
        state.pending.set(i, order);
        state.next += 1;
        contract.setData(state.toCell());
    } else {
        i = s.loadUint(64);
        s.assertEnd();
        order = state.pending.mustGet(i, 405);
    }
    if (in.valueCoins > state.price + 1000000) {
        createMessage({bounce:BounceMode.NoBounce, dest:in.senderAddress,
            value:in.valueCoins - state.price}).send(SEND_MODE_REGULAR);
    }
    val request = beginCell().storeUint(0x41555241, 32).storeUint(order.theme, 8)
        .storeUint(order.seed, 19).storeUint(i, 64).endCell();
    createMessage({bounce:BounceMode.Only256BitsOfBody, dest:shardOf(f, order.shard).generator, value:7200000000,
        body:request}).send(SEND_MODE_PAY_FEES_SEPARATELY | SEND_MODE_BOUNCE_ON_ACTION_FAIL);
}
fun onBouncedMessage(_in: InMessageBounced) {}

get fun get_collection_data(): (int, cell, address) {
    val s = Collection.fromCell(contract.getData());
    return (s.next, s.fixed.load().metadata, s.owner);
}
get fun get_nft_address_by_index(index: int): address {
    return destination(Collection.fromCell(contract.getData()).fixed.load().itemCode, index).calculateAddress();
}
get fun get_nft_content(_index: int, individualContent: cell): cell { return individualContent; }
get fun get_mint_price(): int { return Collection.fromCell(contract.getData()).price; }
get fun is_pending(index: int): bool { return Collection.fromCell(contract.getData()).pending.exists(index); }
// Generator shard of a pending order, -1 when the order is not pending.
get fun get_order_shard(index: int): int {
    val o = Collection.fromCell(contract.getData()).pending.get(index);
    return o.isFound ? o.loadValue().shard as int : -1;
}
// Orders of a theme over all generators.
get fun get_issued(theme: int): int { return issued(Collection.fromCell(contract.getData()), theme); }
get fun get_shard_issued(shard: int, theme: int): int {
    return shardIssued(Collection.fromCell(contract.getData()), shard, theme);
}
get fun get_generator_count(): int { return Collection.fromCell(contract.getData()).fixed.load().count; }
get fun get_generator(shard: int): address {
    return shardOf(Collection.fromCell(contract.getData()).fixed.load(), shard).generator;
}
// Queue seed at position pos (0..63) of a theme of one generator.
get fun get_queue_seed(shard: int, theme: int, pos: int): int {
    assert (pos >= 0 && pos < 64) throw 409;
    return queueSeed(queueOf(Collection.fromCell(contract.getData()).fixed.load(), shard, theme), pos);
}
