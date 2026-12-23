import "shared"
import "strategy"

fun onInternalMessage(in:InMessage) {
    var req=in.body;
    if(req.isEmpty()){return;}
    var state=Store.fromCell(contract.getData());
    val op=req.loadUint(32);
    if(op==0x55504c44) {
        assert(state.count<PAGE_COUNT && in.body.hash()==state.expected) throw 403;
        state.expected=req.loadUint(256);
        state.pages.set(state.count as uint10,req.loadRef());
        req.assertEnd();
        state.count+=1;
        contract.setData(state.toCell());
        return;
    }
    if(op==0x57495448) {
        req.loadUint(64);
        req.assertEnd();
        assert(in.senderAddress==state.admin) throw 401;
        assert(contract.getOriginalBalance()>STORAGE_RESERVE) throw 402;
        reserveGramsOnBalance(STORAGE_RESERVE,RESERVE_MODE_EXACT_AMOUNT | RESERVE_MODE_BOUNCE_ON_ACTION_FAIL);
        createMessage({bounce:BounceMode.NoBounce,dest:state.admin,value:0})
            .send(SEND_MODE_CARRY_ALL_BALANCE | SEND_MODE_BOUNCE_ON_ACTION_FAIL);
        return;
    }
    assert(state.count==PAGE_COUNT) throw 409;
    var slot=0;
    var job:Job;
    if(op==0x41555241) {
        assert(in.valueCoins>=INPUT_MIN) throw 402;
        job=start(mutate req,in.senderAddress,state.pages);
        var attempt=0;
        while(slot==0 && attempt<4) {
            val candidate=FIRST_SLOT+((job.query+attempt)&3);
            if(!state.pages.exists(candidate)) { slot=candidate; }
            attempt+=1;
        }
    } else {
        assert(in.senderAddress==contract.getAddress()) throw 401;
        if(op==0x534c4f54) {
            slot=req.loadUint(10);
            assert(slot>=FIRST_SLOT) throw 401;
            job=Job.fromCell(state.pages.mustGet(slot));
        } else {
            assert(op==0x434f4e54) throw 401;
            job=Job.fromCell(req.loadRef());
        }
        req.assertEnd();
    }
    if(advance(mutate job,state.pages)) {
        if(slot!=0){
            state.pages.delete(slot);
            contract.setData(state.toCell());
        }
        val seed=job.seed;
        val light=(seed^(seed>>7)^(seed>>14))&3;
        val png=prefix(job.image,state.pages.mustGet(HEADERS+light),ordinal(job.theme));
        val answer=beginCell().storeUint(0x504e4721,32).storeUint(job.theme,8)
            .storeUint(seed,19).storeUint(job.query,64).storeRef(png).endCell();
        sendTo(job.buyer,answer);
        return;
    }
    if(slot!=0) {
        state.pages.set(slot,job.toCell());
        contract.setData(state.toCell());
        sendTo(contract.getAddress(),beginCell().storeUint(0x534c4f54,32).storeUint(slot,10).endCell());
    } else {
        sendTo(contract.getAddress(),beginCell().storeUint(0x434f4e54,32).storeRef(job.toCell()).endCell());
    }
}
fun onBouncedMessage(_in:InMessageBounced) {}
get fun get_admin():address { return Store.fromCell(contract.getData()).admin; }
get fun get_upload_count():int { return Store.fromCell(contract.getData()).count; }
