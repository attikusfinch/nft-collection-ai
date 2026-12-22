// One temporary address per large page. Only the funding W5 can finish it.
// The small first subtree is in StateInit. The remaining subtree arrives later.
fun onInternalMessage(in: InMessage) {
    var state = contract.getData().beginParse();
    val wallet = state.loadAddress();
    assert (in.senderAddress == wallet) throw 401;
    if (in.body.isEmpty()) { return; }
    val generator = state.loadAddress();
    val expected = state.loadUint(256);
    val first = state.loadRef();
    var rest = in.body;
    val tail = rest.loadRef().beginParse();
    rest.assertEnd();
    val page = beginCell().storeRef(first).storeSlice(tail).endCell();
    val upload = beginCell().storeSlice(state.loadRef().beginParse()).storeRef(page).endCell();
    assert (upload.hash() == expected) throw 403;
    createMessage({dest:generator, bounce:BounceMode.NoBounce, value:0, body:upload})
        .send(SEND_MODE_CARRY_ALL_BALANCE | SEND_MODE_DESTROY);
}
fun onBouncedMessage(_in: InMessageBounced) {}
