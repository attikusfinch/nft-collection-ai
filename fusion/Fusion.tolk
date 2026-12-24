import "network"
import "Parameters"
import "Metadata"
import "Prompt"
import "Ledger"
import "@stdlib/gas-payments"
import "Fees"

const EDITION_SIZE=3840
const MAX_JOBS=8
const RETRY_AFTER=1200
const RESERVE=1000000000

struct Order {
    buyer: address
    attrs: uint16
    seed: uint64
    updated: uint32
    job: Cell<Inference>?
}

struct Collection {
    count: uint16
    expected: uint256
    next: uint12
    minted: uint12
    cfg: Cell<Config>
    pages: Pages
    orders: map<uint12,Order>
    taken: Taken
}

fun state():Collection {return Collection.fromCell(contract.getData());}
fun bounceable():bool asm "INMSG_BOUNCE"

fun reply(dest:address,body:cell) {
    createMessage({bounce:BounceMode.NoBounce,dest,value:0,body})
        .send(SEND_MODE_CARRY_ALL_REMAINING_MESSAGE_VALUE);
}
fun decline(dest:address,reason:int) {
    if(bounceable()) {throw reason;}
    reply(dest,beginCell().endCell());
}

fun protect(inbound:coins) {
    reserveGramsOnBalance(max(0,contract.getOriginalBalance()-inbound),
        RESERVE_MODE_EXACT_AMOUNT | RESERVE_MODE_BOUNCE_ON_ACTION_FAIL);
}

fun runStep(mutate root:Collection,i:int,mutate order:Order,mutate job:Inference) {
    val image=advance(mutate job,root.pages);
    order.updated=blockchain.now();
    if (image!=null) {
        order.job=null;
        root.orders.set(i as uint12,order);
        contract.setData(root.toCell());
        issue(root.cfg.load(),i,order.buyer,itemMetadata(i,order.attrs,order.seed,image));
        return;
    }
    val saved=job.toCell();
    order.job=saved;
    root.orders.set(i as uint12,order);
    contract.setData(root.toCell());
    val body=beginCell().storeUint(0x53544550,32).storeUint(i,12).storeUint(saved.hash(),256).endCell();
    // The step sends only a commitment and carries its own execution funds.
    createMessage({bounce:BounceMode.NoBounce,dest:contract.getAddress(),value:0,body})
        .send(SEND_MODE_CARRY_ALL_BALANCE | SEND_MODE_BOUNCE_ON_ACTION_FAIL);
}

fun onInternalMessage(in:InMessage) {
    var s=in.body;
    if(s.isEmpty()) {return;}
    var root=state();
    val op=s.loadUint(32);
    if(op==0x55504c44) {
        assert(root.count<PAGE_COUNT && root.expected==in.body.hash()) throw 403;
        root.expected=s.loadUint(256);
        root.pages.set(root.count as uint10,s.loadRef());
        s.assertEnd();
        root.count+=1;
        contract.setData(root.toCell());
        return;
    }
    if(op==0x53544550) {
        assert(in.senderAddress==contract.getAddress()) throw 401;
        val index=s.loadUint(12);
        val digest=s.loadUint(256);
        s.assertEnd();
        val record=root.orders.get(index);
        if(!record.isFound){return;}
        var order=record.loadValue();
        if(order.job==null || order.job!.hash()!=digest) {return;}
        var job=order.job!.load();
        assert(job.attrs==order.attrs && job.seed==order.seed && (job.seed&4095)==index) throw 408;
        protect(in.valueCoins);
        runStep(mutate root,index,mutate order,mutate job);
        return;
    }
    val query=s.loadUint(64);
    var cfg=root.cfg.load();
    if(op==0x41434b21) {
        val i=s.loadUint(64);
        s.assertEnd();
        assert(i<EDITION_SIZE && destination(cfg,i).addressMatches(in.senderAddress)) throw 401;
        if(root.orders.exists(i as uint12)) {
            root.orders.delete(i as uint12);
            root.minted+=1;
            contract.setData(root.toCell());
        }
        return;
    }
    if(op==0x45444954) {
        assert(in.senderAddress==cfg.owner) throw 401;
        val name=s.loadRef();
        val image=s.loadRef();
        s.assertEnd();
        editProfile(mutate cfg,name,image);
        root.cfg=cfg.toCell();
        contract.setData(root.toCell());
        return;
    }
    val outstanding=root.next-root.minted;
    if(op==0x57495448) {
        assert(in.senderAddress==cfg.owner) throw 401;
        s.assertEnd();
        val reserve=RESERVE+outstanding*ITEM_VALUE;
        assert(contract.getOriginalBalance()>reserve) throw 402;
        reserveGramsOnBalance(reserve,RESERVE_MODE_EXACT_AMOUNT | RESERVE_MODE_BOUNCE_ON_ACTION_FAIL);
        createMessage({bounce:BounceMode.NoBounce,dest:cfg.owner,value:0})
            .send(SEND_MODE_CARRY_ALL_BALANCE | SEND_MODE_BOUNCE_ON_ACTION_FAIL);
        return;
    }
    if(op==0x693d3950) {
        s.assertEnd();
        reply(in.senderAddress,beginCell().storeUint(0xa8cb00ad,32).storeUint(query,64)
            .storeUint(5,16).storeUint(100,16).storeAddress(cfg.owner).endCell());
        return;
    }
    assert(op==0x4d494e54 || op==0x52455452) throw 400;
    assert(in.senderAddress.getWorkchain()==0) throw 403;
    if(in.valueCoins<PRICE){decline(in.senderAddress,402);return;}
    if(root.count!=PAGE_COUNT || root.expected!=0){decline(in.senderAddress,409);return;}
    val floor=costBound();
    val payment=op==0x52455452 ? (max(floor,PRICE) as coins) : (PRICE as coins);
    if (floor>payment || in.valueCoins<payment) {reply(in.senderAddress,beginCell().endCell());return;}
    var i=root.next;
    var order:Order;
    if (op==0x4d494e54) {
        if(i>=EDITION_SIZE){decline(in.senderAddress,406);return;}
        if(outstanding>=MAX_JOBS){reply(in.senderAddress,beginCell().endCell());return;}
        val parsed=parsePrompt(s,cfg.lexicon,HAS_EXTRA,HAS_WARDROBE);
        if(parsed<0){decline(in.senderAddress,404);return;}
        random.initialize();
        // Index bits prevent seed reuse in the entire edition. The buyer
        // controls the words only. Retries keep the seed and original owner.
        val seed=(random.range(1<<52)<<12)|i;
        val view=(parsed>>12)&15;
        if (!HAS_VIEW && view!=5) {decline(in.senderAddress,404);return;}
        val angle=HAS_VIEW && !HAS_WARDROBE ? (view==5 ? random.range(5) : view) : 0;
        val attrs=HAS_WARDROBE ? claim(mutate root.taken,parsed) : completePrompt(parsed,seed)|(angle<<8);
        // Nothing has been stored yet. A sold combination costs only fees.
        if(attrs<0){decline(in.senderAddress,411);return;}
        order={buyer:in.senderAddress,attrs,seed,updated:0,job:null};
        root.next+=1;
    } else {
        val index=s.loadUint(64);
        s.assertEnd();
        if(index>=root.next){decline(in.senderAddress,405);return;}
        i=index;
        val record=root.orders.get(i as uint12);
        if(!record.isFound){decline(in.senderAddress,405);return;}
        order=record.loadValue();
        if(blockchain.now()<order.updated+RETRY_AFTER){reply(in.senderAddress,beginCell().endCell());return;}
    }
    protect(in.valueCoins);
    if(in.valueCoins>payment+1000000){
        createMessage({bounce:BounceMode.NoBounce,dest:in.senderAddress,value:in.valueCoins-payment})
            .send(SEND_MODE_REGULAR);
    }
    var job=initInference(order.attrs,order.seed);
    runStep(mutate root,i,mutate order,mutate job);
}
fun onBouncedMessage(_in:InMessageBounced) {}

get fun get_admin():address {return state().cfg.load().owner;}
get fun get_upload_count():int {return state().count;}
get fun get_collection_data():(int,cell,address) {
    val root=state();
    val cfg=root.cfg.load();
    return (root.next,cfg.profile,cfg.owner);
}
get fun get_collection_profile():(cell,cell) {
    val fields=fieldsOf(state().cfg.load().profile);
    val image=fields.get("image".sha256());
    return (fields.mustGet("name".sha256()),image.isFound ? image.loadValue() : beginCell().storeUint(0,8).endCell());
}
get fun get_nft_address_by_index(index:int):address {
    return destination(state().cfg.load(),index).calculateAddress();
}
get fun get_nft_content(_index:int,individualContent:cell):cell {return individualContent;}
get fun get_cost_bound():int {return costBound();}
get fun get_retry_price():int {return max(costBound(),PRICE);}
get fun get_supply():(int,int,int,int) {
    val root=state();
    return (root.minted,root.next,EDITION_SIZE,0);
}
get fun get_mint_price():int {return PRICE;}
get fun royalty_params():(int,int,address) {return (5,100,state().cfg.load().owner);}
get fun is_pending(index:int):bool {
    return index>=0 && index<EDITION_SIZE && state().orders.exists(index as uint12);
}
get fun get_prompt(txt:cell):int {return parsePrompt(txt.beginParse(),state().cfg.load().lexicon,HAS_EXTRA,HAS_WARDROBE);}
get fun is_taken(attrs:int):bool {return isTaken(state().taken,attrs);}
