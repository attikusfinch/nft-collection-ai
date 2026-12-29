import "@stdlib/gas-payments"

// Deploys one StateInit that is too large for a comfortable wallet request.
// The wallet funds this address. Anyone may then deliver the committed cell.
// It goes to the only address it can create, together with the full balance.
fun onInternalMessage(_in: InMessage) {}
fun onBouncedMessage(_in: InMessageBounced) {}
fun onExternalMessage(body: slice) {
    var data = contract.getData().beginParse();
    val expected = data.loadUint(256);
    val minimum = data.loadCoins();
    val init = body.loadRef();
    body.assertEnd();
    assert (init.hash() == expected) throw 403;
    assert (contract.getOriginalBalance() >= minimum) throw 402;
    acceptExternalMessage();
    // int_msg_info without bounce, zero amount and fees, StateInit in a ref, empty body.
    val msg = beginCell().storeUint(0x10, 6).storeUint(4, 3).storeInt(0, 8).storeUint(expected, 256)
        .storeCoins(0).storeUint(0, 1 + 4 + 4 + 64 + 32).storeUint(3, 2).storeRef(init).storeUint(0, 1).endCell();
    sendRawMessage(msg, SEND_MODE_CARRY_ALL_BALANCE | SEND_MODE_DESTROY);
}
