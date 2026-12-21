// The immutable model occupies pages 0..230. A bounded set of eight
// in-flight slots reduces message volume. If all slots are busy, use the original
// payload format for the entire job. Only self-messages can consume a slot.
module.exports=(g,patch)=>{
  g=patch(g,"// Per-request data travels with internal messages. No shared writable session.","// Jobs occupy one of eight transient slots or travel in the message.");
  g=patch(g,"var j: Job;","var j: Job;\n    var slot=0;");
  g=patch(g,"req.assertEnd();",`req.assertEnd();
        var attempt=0;
        while (slot==0 && attempt<8) {
            val candidate=232+((query+attempt)&7);
            if (!state.pages.exists(candidate)) { slot=candidate; }
            attempt+=1;
        }`);
  g=patch(g,`        assert (op == 0x434f4e54 && in.senderAddress == contract.getAddress()) throw 401;
        j = Job.fromCell(req.loadRef());`,`        assert (in.senderAddress == contract.getAddress()) throw 401;
        if (op == 0x534c4f54) {
            slot=req.loadUint(8);
            assert (slot>=232 && slot<240) throw 401;
            j=Job.fromCell(state.pages.mustGet(slot));
        } else {
            assert (op == 0x434f4e54) throw 401;
            j=Job.fromCell(req.loadRef());
        }
        req.assertEnd();`);
  g=patch(g,"if (j.row == 128) {",`if (j.row == 128) {
            if (slot!=0) {
                state.pages.delete(slot);
                contract.setData(state.toCell());
            }`);
  // Only the message fallback pays to forward grid cells. Cached jobs can
  // share the immutable grid across all remaining render steps.
  g=patch(g,`                j.grid.delete(row*16+col);
                j.grid.delete(row*16+col+1);`,`                if(slot==0){
                    j.grid.delete(row*16+col);
                    j.grid.delete(row*16+col+1);
                }`);
  return patch(g,"    sendTo(contract.getAddress(), beginCell().storeUint(0x434f4e54, 32).storeRef(j.toCell()).endCell());",`    if (slot!=0) {
        state.pages.set(slot,j.toCell());
        contract.setData(state.toCell());
        sendTo(contract.getAddress(),beginCell().storeUint(0x534c4f54,32).storeUint(slot,8).endCell());
    } else {
        sendTo(contract.getAddress(),beginCell().storeUint(0x434f4e54,32).storeRef(j.toCell()).endCell());
    }`);
};