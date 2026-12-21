fun onInternalMessage(in: InMessage) {
    var s = in.body;
    if (s.isEmpty()) { return; }
    val op = s.loadUint(32);
    val query = s.loadUint(64);
    var data = contract.getData().beginParse();
    val index = data.loadUint(64);
    val parent = data.loadAddress();
    if (op == 0x494e4954) { // INIT
        assert (in.senderAddress == parent) throw 401;
        if (data.isEmpty()) {
            val buyer = s.loadAddress();
            val content = s.loadRef();
            s.assertEnd();
            contract.setData(beginCell().storeUint(index, 64).storeAddress(parent)
                .storeAddress(buyer).storeRef(content).endCell());
        }
        // Duplicate delivery may resend an ACK but cannot reset ownership.
        val ack = beginCell().storeUint(0x41434b21, 32).storeUint(query, 64).storeUint(index, 64).endCell();
        createMessage({bounce: BounceMode.NoBounce, dest: parent, value: 2000000, body: ack})
            .send(SEND_MODE_PAY_FEES_SEPARATELY);
        return;
    }
    if (op == 0x2fcb26a2) {
        val report = beginCell().storeUint(0x8b771735, 32).storeUint(query, 64)
            .storeUint(index, 256).storeAddress(parent).endCell();
        createMessage({bounce: BounceMode.NoBounce, dest: in.senderAddress, value: 0, body: report})
            .send(SEND_MODE_CARRY_ALL_REMAINING_MESSAGE_VALUE);
        return;
    }
    assert (op == 0x5fcc3d14 && !data.isEmpty()) throw 400;
    val owner = data.loadAddress();
    assert (in.senderAddress == owner) throw 401;
    val next = s.loadAddress();
    val response = s.loadAddressOpt();
    assert (next.getWorkchain() == 0) throw 403;
    s.loadMaybeRef();
    val amount = s.loadCoins();
    assert (in.valueCoins >= amount + 5000000) throw 402;
    var check = s;
    if (check.loadUint(1) == 1) { check.loadRef(); check.assertEnd(); }
    reserveGramsOnBalance(max(10000000, contract.getOriginalBalance() - in.valueCoins), RESERVE_MODE_EXACT_AMOUNT);
    if (amount > 0) {
        val notice = beginCell().storeUint(0x05138d91, 32).storeUint(query, 64)
            .storeAddress(owner).storeSlice(s).endCell();
        createMessage({bounce: BounceMode.NoBounce, dest: next, value: amount, body: notice})
            .send(SEND_MODE_PAY_FEES_SEPARATELY | SEND_MODE_BOUNCE_ON_ACTION_FAIL);
    }
    if (response != null) {
        assert (response.getWorkchain() == 0) throw 403;
        val excess = beginCell().storeUint(0xd53276db, 32).storeUint(query, 64).endCell();
        createMessage({bounce: BounceMode.NoBounce, dest: response, value: 0, body: excess})
            .send(SEND_MODE_CARRY_ALL_BALANCE | SEND_MODE_BOUNCE_ON_ACTION_FAIL);
    }
    contract.setData(beginCell().storeUint(index, 64).storeAddress(parent)
        .storeAddress(next).storeRef(data.loadRef()).endCell());
}
fun onBouncedMessage(_in: InMessageBounced) {}

get fun get_nft_data(): (int, int, address, address?, cell?) {
    var data = contract.getData().beginParse();
    val i = data.loadUint(64);
    val parent = data.loadAddress();
    if (data.isEmpty()) { return (0, i, parent, null, null); }
    return (-1, i, parent, data.loadAddress(), data.loadRef());
}
