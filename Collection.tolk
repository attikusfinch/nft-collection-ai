import "@stdlib/strings"


struct Order {
    buyer: address
    theme: uint8
    seed: uint19
}

// One shoe of directions per coat. A round uses every direction once.
struct Draw {
    issued: uint20
    taken: uint16
    start: uint16
    step: uint16
}
struct Collection {
    owner: address
    generator: address
    next: uint64
    price: coins
    itemCode: cell
    metadata: cell
    pending: map<uint64, Order>
    draws: map<uint8, Draw>
}

fun issued(s: Collection, theme: int): int {
    val entry = s.draws.get(theme);
    return entry.isFound ? entry.loadValue().issued : 0;
}

// Prefer the least used coat when the user gives only the scene.
fun chooseCoat(s: Collection, base: int): int {
    var best = 600000;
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

fun drawSeed(mutate state: Collection, theme: int): int {
    val count = 16;
    val old = state.draws.get(theme);
    var d: Draw;
    if (old.isFound) { d = old.loadValue(); }
    else { d = {issued:0,taken:0,start:random.range(32768),step:2*random.range(16384)+1}; }
    assert(d.issued < count*32768) throw 406;
    val left = count - (d.issued % count);
    var rank = random.range(left);
    var slot = -1;
    var j = 0;
    repeat(count) {
        if ((d.taken & (1 << j)) == 0) {
            if (rank == 0) { slot = j; }
            rank -= 1;
        }
        j += 1;
    }
    assert (slot >= 0) throw 407;
    // Every step is odd, hence cycles through all 2^15 coordinate pairs.
    val point = (d.start + (d.issued / count)*d.step + 6337*slot) & 32767;
    d.taken = left == 1 ? 0 : (d.taken | (1 << slot));
    d.issued += 1;
    state.draws.set(theme,d);
    return (slot << 15) | point;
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
        assert (destination(state.itemCode, i).addressMatches(in.senderAddress)) throw 401;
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
    if (op == 0x504e4721) {
        assert (in.senderAddress == state.generator) throw 401;
        val theme = s.loadUint(8);
        val seed = s.loadUint(19);
        val i = s.loadUint(64);
        val order = state.pending.get(i);
        if (!order.isFound) { return; }
        val o = order.loadValue();
        assert (theme == o.theme && seed == o.seed) throw 408;
        val png = s.loadRef();
        s.assertEnd();
        var fields: map<uint256, cell> = [];
        fields.set("name".sha256(), beginCell().storeUint(0, 8).storeSlice("Studio Cats #".beginParse())
            .storeSlice(i.toDecimalString().beginParse()).endCell());
        val poses = array<slice> ["lying".beginParse(), "sitting".beginParse(), "standing".beginParse(), "on the Moon".beginParse(), "eating".beginParse(), "".beginParse(), "pirate".beginParse(), "chef".beginParse(), "DJ".beginParse(), "in the library".beginParse(), "in a flower basket".beginParse(), "in the snow".beginParse(), "Crown of Dawn".beginParse(), "Star Mage".beginParse(), "Orbit Keeper".beginParse(), "Sunflowers".beginParse(), "Cowboy".beginParse(), "Pumpkin Night".beginParse(), "Scholar".beginParse(), "Rose Garden".beginParse(), "Cardboard Castle".beginParse()];
        val coats = array<slice> ["white".beginParse(), "black".beginParse(), "ginger".beginParse()];
        val a4 = attribute("Coat".beginParse(), coats.get(theme%3), null);
        val a3 = attribute("Scene".beginParse(), poses.get(theme/3), a4);
        val a1 = attribute("Direction".beginParse(), ((seed>>15)+1).toDecimalString().beginParse(), a3);
        fields.set("attributes".sha256(), beginCell().storeUint(0,8).storeUint(91,8).storeRef(a1).endCell());
        fields.set("description".sha256(), beginCell().storeUint(0, 8)
            .storeSlice("128x128 ".beginParse()).storeSlice(coats.get(theme % 3))
            .storeSlice(" kitten, ".beginParse()).storeSlice(poses.get(theme / 3))
            .storeSlice(", seed ".beginParse()).storeSlice((o.seed as int).toDecimalString().beginParse()).endCell());
        fields.set("image_data".sha256(), beginCell().storeUint(0, 8).storeRef(png).endCell());
        val content = beginCell().storeUint(0, 8).storeDict(fields.toLowLevelDict()).endCell();
        val body = beginCell().storeUint(0x494e4954, 32).storeUint(i, 64).storeAddress(o.buyer).storeRef(content).endCell();
        createMessage({bounce: BounceMode.Only256BitsOfBody, dest: destination(state.itemCode, i),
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
        val seed = drawSeed(mutate state,theme);
        order = {buyer:in.senderAddress, theme, seed};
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
    createMessage({bounce:BounceMode.Only256BitsOfBody, dest:state.generator, value:1450000000,
        body:request}).send(SEND_MODE_PAY_FEES_SEPARATELY | SEND_MODE_BOUNCE_ON_ACTION_FAIL);
}
fun onBouncedMessage(_in: InMessageBounced) {}

get fun get_collection_data(): (int, cell, address) {
    val s = Collection.fromCell(contract.getData());
    return (s.next, s.metadata, s.owner);
}
get fun get_nft_address_by_index(index: int): address {
    return destination(Collection.fromCell(contract.getData()).itemCode, index).calculateAddress();
}
get fun get_nft_content(_index: int, individualContent: cell): cell { return individualContent; }
get fun get_mint_price(): int { return Collection.fromCell(contract.getData()).price; }
get fun is_pending(index: int): bool { return Collection.fromCell(contract.getData()).pending.exists(index); }