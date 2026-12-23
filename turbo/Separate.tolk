import "Edition"
import "Orders"

fun onInternalMessage(in: InMessage) {
    var s = in.body;
    if (s.isEmpty()) { return; }
    val op = s.loadUint(32);
    val query = op == 0x504e4721 ? 0 : s.loadUint(64);
    var state = Collection.fromCell(contract.getData());
    if (op == 0x45444954) { // EDIT: only the collection name and image URI
        assert (in.senderAddress == state.owner) throw 401;
        val name = s.loadRef();
        val image = s.loadRef();
        s.assertEnd();
        editProfile(mutate state,name,image);
        contract.setData(state.toCell());
        return;
    }
    if (op == 0x693d3950) { // get_royalty_params
        s.assertEnd();
        val report = beginCell().storeUint(0xa8cb00ad, 32).storeUint(query, 64)
            .storeUint(ROYALTY_NUMERATOR, 16).storeUint(ROYALTY_DENOMINATOR, 16)
            .storeAddress(state.owner).endCell();
        createMessage({bounce: BounceMode.NoBounce, dest: in.senderAddress, value: 0, body: report})
            .send(SEND_MODE_CARRY_ALL_REMAINING_MESSAGE_VALUE);
        return;
    }
    if (op == 0x41434b21) {
        val i = s.loadUint(64);
        assert (destination(state.itemCode, i).addressMatches(in.senderAddress)) throw 401;
        if (!state.pending.exists(i)) { return; }
        state.pending.delete(i);
        state.minted += 1;
        contract.setData(state.toCell());
        return;
    }
    if (op == 0x57495448) {
        assert (in.senderAddress == state.owner) throw 401;
        s.assertEnd();
        assert (contract.getOriginalBalance() > 500000000) throw 402;
        reserveGramsOnBalance(500000000, RESERVE_MODE_EXACT_AMOUNT | RESERVE_MODE_BOUNCE_ON_ACTION_FAIL);
        createMessage({bounce: BounceMode.NoBounce, dest: state.owner, value: 0})
            .send(SEND_MODE_CARRY_ALL_BALANCE | SEND_MODE_BOUNCE_ON_ACTION_FAIL);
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
        issue(state,i,o,theme,seed,png);
        return;
    }
    assert (op == 0x4d494e54 || op == 0x52455452) throw 400;
    assert (in.senderAddress.getWorkchain() == 0) throw 403;
    assert (in.valueCoins >= state.price) throw 402;
    var i = state.next;
    var order: Order;
    if (op == 0x4d494e54) {
        assert (i < EDITION_SIZE) throw 406;
        val requested = s.loadUint(8);
        s.assertEnd();
        val (theme,seed)=drawOrder(mutate state,requested);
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
    createMessage({bounce:BounceMode.Only256BitsOfBody, dest:state.generator, value:GENERATOR_VALUE,
        body:request}).send(SEND_MODE_PAY_FEES_SEPARATELY | SEND_MODE_BOUNCE_ON_ACTION_FAIL);
}
fun onBouncedMessage(_in: InMessageBounced) {}

get fun get_collection_data(): (int, cell, address) {
    val s = Collection.fromCell(contract.getData());
    return (s.next, s.fixed.load().metadata, s.owner);
}
get fun get_collection_profile(): (cell, cell) {
    val fields = metadataFields(Collection.fromCell(contract.getData()).fixed.load().metadata);
    return (fields.mustGet("name".sha256()), fields.mustGet("image".sha256()));
}
get fun get_nft_address_by_index(index: int): address {
    return destination(Collection.fromCell(contract.getData()).itemCode, index).calculateAddress();
}
get fun get_nft_content(_index: int, individualContent: cell): cell { return individualContent; }
// Reserved numbers include work in progress. Only an item ACK counts as a mint.
// The bit mask uses wire theme IDs, skipping 15..17 like the mint request.
get fun get_supply(): (int, int, int, int) {
    val state = Collection.fromCell(contract.getData());
    return supplyOf(state);
}

get fun get_mint_price(): int { return Collection.fromCell(contract.getData()).price; }
get fun royalty_params(): (int, int, address) {
    return (ROYALTY_NUMERATOR, ROYALTY_DENOMINATOR, Collection.fromCell(contract.getData()).owner);
}
get fun is_pending(index: int): bool { return Collection.fromCell(contract.getData()).pending.exists(index); }
get fun get_issued(theme: int): int { return issued(Collection.fromCell(contract.getData()), theme); }
// Queue seed at position pos (0..63) of a theme (theme numbering as in orders).
get fun get_queue_seed(theme: int, pos: int): int {
    assert (pos >= 0 && pos < 64) throw 409;
    return queueSeed(queueOf(Collection.fromCell(contract.getData()), theme), pos);
}
