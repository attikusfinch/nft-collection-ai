import "network"
import "Parameters"
import "Metadata"
import "Prompt"
import "Unique"
import "Fees"
import "@stdlib/gas-payments"

const EDITION_SIZE=3840
const MAX_JOBS=8
const RETRY_AFTER=1200
const STALE=604800
const PRICE_CAP=5000000000

struct Order {
    buyer: address
    attrs: uint18
    seed: uint64
    updated: uint32
    progress: uint32
    segment: uint16
    credit: coins
    checkpoint: cell
}
struct Ledger {
    taken: Taken
    free: map<uint4,uint240>
    // ACK missing after a week. Keep a commitment to buyer and metadata.
    receipts: map<uint10,ReceiptGroup>
}
struct Receipt {
    buyer: address
    metadataHash: uint256
}
// Four consecutive indices share one dictionary leaf. One receipt fits
// inline alongside three optional refs. There are at most 960 groups.
struct ReceiptGroup {
    a: Receipt?
    b: Cell<Receipt>?
    c: Cell<Receipt>?
    d: Cell<Receipt>?
}
fun receipt(ledger:Ledger,i:int):Receipt? {
    val found=ledger.receipts.get((i>>2) as uint10);
    if(!found.isFound){return null;}
    val group=found.loadValue();
    val k=i&3;
    if(k==0){return group.a;}
    val ref=k==1?group.b:(k==2?group.c:group.d);
    return ref==null?null:ref!.load();
}
fun putReceipt(mutate ledger:Ledger,i:int,r:Receipt?) {
    val key=(i>>2) as uint10;
    val found=ledger.receipts.get(key);
    var group:ReceiptGroup=found.isFound?found.loadValue():{a:null,b:null,c:null,d:null};
    val k=i&3;
    if(k==0){group.a=r;}
    else {
        val ref:Cell<Receipt>?=r==null?null:r!.toCell();
        if(k==1){group.b=ref;}
        else if(k==2){group.c=ref;}
        else{group.d=ref;}
    }
    if(group.a==null && group.b==null && group.c==null && group.d==null){
        ledger.receipts.delete(key);
    }else{ledger.receipts.set(key,group);}
}
fun bitWidth(x:int):int asm "UBITSIZE"
struct Collection {
    count: uint16
    expected: uint256
    next: uint12
    minted: uint12
    active: uint4
    price: coins
    locked: coins
    pending: address?
    cfg: Cell<Config>
    pages: Pages
    orders: map<uint12,Cell<Order>>
    ledger: Cell<Ledger>
}

fun state():Collection {return Collection.fromCell(contract.getData());}
fun save(root:Collection) {contract.setData(root.toCell());}
fun reserve(root:Collection):coins {
    // At most three new cells per expired index, capped by both full maps.
    return annual(min(ARCHIVE_CELLS,3*(root.next-root.minted-root.active)))+root.locked+
        root.active*ticket()+contract.getStorageDuePayment();
}
fun refund(to:address) {
    createMessage({bounce:BounceMode.NoBounce,dest:to,value:0})
        .send(SEND_MODE_CARRY_ALL_REMAINING_MESSAGE_VALUE | SEND_MODE_IGNORE_ERRORS);
}
fun sendExact(to:address,v:coins) {
    if(v>0) {
        createMessage({bounce:BounceMode.NoBounce,dest:to,value:v})
            .send(SEND_MODE_PAY_FEES_SEPARATELY | SEND_MODE_BOUNCE_ON_ACTION_FAIL);
    }
}
fun persist(mutate root:Collection,i:uint12,order:Order) {
    root.orders.set(i,order.toCell());
    save(root);
}
fun scheduleStep(mutate root:Collection,i:uint12,order:Order) {
    // Serialize once. The next STEP compares the stored cell's hash
    // directly, before deserializing a potentially obsolete order.
    val saved=order.toCell();
    root.orders.set(i,saved);
    save(root);
    val body=beginCell().storeUint(0x53544550,32).storeUint(i,12)
        .storeUint(saved.hash(),256).endCell();
    createMessage({bounce:BounceMode.NoBounce,dest:contract.getAddress(),value:ticket(),body})
        .send(SEND_MODE_PAY_FEES_SEPARATELY | SEND_MODE_BOUNCE_ON_ACTION_FAIL);
}
fun retryCharge(order:Order):coins {
    val need=order.segment==STEPS?delivery():quote(order.segment,true);
    return max(0,need-order.credit)+calculateGasFee(0,45000)+2*envelope()+ticket();
}
fun relayPrice():coins {return delivery()+calculateGasFee(0,45000)+envelope();}
fun runStep(mutate root:Collection,i:uint12,digest:int) {
    val found=root.orders.get(i);
    if(!found.isFound){return;}
    val saved=found.loadValue();
    if(saved.hash()!=digest){return;}
    var o=saved.load();
    // A delayed dispatch must not restart an order once EXPR is valid.
    if(o.segment>=STEPS || (blockchain.now()>=o.progress+STALE &&
        blockchain.now()>=o.updated+RETRY_AFTER)){return;}
    val due=quote(o.segment,false);
    if(o.credit<due || contract.getOriginalBalance()<root.locked+contract.getStorageDuePayment()){return;}
    setGasLimitToMaximum();
    var job=Inference.fromCell(o.checkpoint);
    val image=advance(mutate job,root.pages);
    o.segment+=1;
    o.updated=blockchain.now();
    o.progress=o.updated;
    val debit=due-(image==null?quote(o.segment,false):(0 as coins));
    root.locked-=debit;
    o.credit-=debit;
    if(image==null){
        o.checkpoint=job.toCell();
        scheduleStep(mutate root,i,o);
    }else{
        assert(o.segment==STEPS) throw 408;
        o.checkpoint=itemMetadata(i,o.attrs,o.seed,image);
        persist(mutate root,i,o);
        issue(root.cfg.load(),i,o.buyer,o.checkpoint);
    }
}

// Only the exact next page in the StateInit commitment can buy gas.
// After the final link even a replay of the entire chain is rejected.
fun onExternalMessage(body:slice) {
    var root=state();
    assert(root.count<PAGE_COUNT && root.expected!=0 && body.hash()==root.expected) throw 403;
    var s=body;
    assert(s.loadUint(32)==0x55504c44) throw 403;
    root.expected=s.loadUint(256);
    val page=s.loadRef();
    s.assertEnd();
    assert((root.count+1==PAGE_COUNT)==(root.expected==0)) throw 403;
    // External import has already been priced at this point. Refuse
    // before ACCEPT unless a year of rent and the upload gas fit.
    assert(contract.getOriginalBalance()>=reserve(root)+calculateGasFee(0,25000)) throw 402;
    acceptExternalMessage();
    root.pages.set(root.count as uint10,page);
    root.count+=1;
    save(root);
}

fun onInternalMessage(in:InMessage) {
    var s=in.body;
    if(s.isEmpty()){return;}
    val who=in.senderAddress;
    val value=in.valueCoins;
    val op=s.loadUint(32);
    var root=state();
    if(op==0x53544550) {
        assert(who==contract.getAddress()) throw 401;
        val index=s.loadUint(12);
        val digest=s.loadUint(256);
        s.assertEnd();
        runStep(mutate root,index,digest);
        return;
    }
    if(op==0x4d494e54 && s.remainingBitsCount()<68){refund(who);return;}
    val query=s.loadUint(64);
    var cfg=root.cfg.load();
    if(op==0x41434b21) {
        val i=s.loadUint(64);
        s.assertEnd();
        assert(i<root.next && query==i && destination(cfg,i).addressMatches(who)) throw 401;
        val index=i as uint12;
        val found=root.orders.get(index);
        if(found.isFound){
            val order=found.loadValue().load();
            assert(order.segment==STEPS) throw 405;
            root.locked-=order.credit;
            root.orders.delete(index);
            root.active-=1;
        }else{
            var ledger=root.ledger.load();
            if(receipt(ledger,index)==null){return;}
            putReceipt(mutate ledger,index,null);
            root.ledger=ledger.toCell();
        }
        root.minted+=1;
        save(root);
        return;
    }
    if(op==0x693d3950) {
        s.assertEnd();
        val body=beginCell().storeUint(0xa8cb00ad,32).storeUint(query,64)
            .storeUint(5,16).storeUint(100,16).storeAddress(cfg.owner).endCell();
        createMessage({bounce:BounceMode.NoBounce,dest:who,value:0,body})
            .send(SEND_MODE_CARRY_ALL_REMAINING_MESSAGE_VALUE);
        return;
    }
    assert(who.getWorkchain()==0) throw 403;
    if(op==0x57495448 || op==0x50524943 || op==0x50524f50 || op==0x45444954) {
        assert(who==cfg.owner) throw 401;
        if(op==0x57495448) {
            s.assertEnd();
            val keep=reserve(root);
            assert(contract.getOriginalBalance()>keep+calculateGasFee(0,25000)+envelope()) throw 402;
            reserveGramsOnBalance(keep,RESERVE_MODE_EXACT_AMOUNT | RESERVE_MODE_BOUNCE_ON_ACTION_FAIL);
            createMessage({bounce:BounceMode.NoBounce,dest:who,value:0})
                .send(SEND_MODE_CARRY_ALL_BALANCE | SEND_MODE_BOUNCE_ON_ACTION_FAIL);
            return;
        }
        if(op==0x50524943) {
            val price=s.loadCoins();
            assert(price>=costBound() && price<=PRICE_CAP) throw 402;
            root.price=price;
        }else if(op==0x50524f50){
            val proposed=s.loadAddress();
            assert(proposed.getWorkchain()==0) throw 403;
            root.pending=proposed;
        }else{
            val name=s.loadRef();
            val image=s.loadRef();
            editProfile(mutate cfg,name,image);
            root.cfg=cfg.toCell();
        }
        s.assertEnd();
        save(root);
        return;
    }
    if(op==0x41434350) {
        assert(root.pending!=null && root.pending! == who) throw 401;
        s.assertEnd();
        cfg.owner=who;
        root.cfg=cfg.toCell();
        root.pending=null;
        save(root);
        return;
    }
    if(op==0x4d494e54) {
        // Validate the entire VarUInteger length before consuming funds.
        if(s.remainingBitsCount()!=4+8*s.preloadUint(4) || s.remainingRefsCount()!=1){
            refund(who);return;
        }
        val ceiling=s.loadCoins();
        val price=root.price;
        if(root.count!=PAGE_COUNT || root.expected!=0 || root.active>=MAX_JOBS ||
            price>ceiling || price>PRICE_CAP || value<price || price<costBound() ||
            contract.getOriginalBalance()-value<reserve(root)) {
            refund(who);return;
        }
        var ledger=root.ledger.load();
        val free=ledger.free.findFirst();
        var i=root.next;
        if(free.isFound){
            val key=free.getKey();
            val word=free.loadValue() as int;
            val low=word & (-word);
            i=(240*key+bitWidth(low)-1) as uint12;
            if(word==low){ledger.free.delete(key);}
            else{ledger.free.set(key,(word-low) as uint240);}
        }else{
            if(i>=EDITION_SIZE){refund(who);return;}
            root.next+=1;
        }
        val parsed=parsePrompt(s.loadRef().beginParse(),cfg.lexicon,true,true);
        if(parsed<0){refund(who);return;}
        random.initialize();
        val seed=(random.range(1<<52)<<12)|i;
        val visible=claim(mutate ledger.taken,parsed);
        if(visible<0){refund(who);return;}
        val attrs=visible|((seed>>62)<<16);
        val credit=quote(0,true);
        val now=blockchain.now();
        val order:Order={buyer:who,attrs,seed,updated:now,progress:now,segment:0,credit,
            checkpoint:initInference(attrs,seed).toCell()};
        root.ledger=ledger.toCell();
        root.active+=1;
        root.locked+=credit;
        sendExact(who,value-price);
        scheduleStep(mutate root,i,order);
        return;
    }
    if(op==0x52455452 || op==0x45585052) {
        val i=s.loadUint(12);
        val found=root.orders.get(i);
        if(!found.isFound){refund(who);return;}
        var order=found.loadValue().load();
        val now=blockchain.now();
        if(op==0x45585052) {
            s.assertEnd();
            assert(now>=order.progress+STALE && now>=order.updated+RETRY_AFTER &&
                value>=calculateGasFee(0,35000)+envelope()) throw 405;
            var ledger=root.ledger.load();
            if(order.segment<STEPS) {
                val slot=slotOf(order.attrs);
                val key=(slot/240) as uint7;
                ledger.taken.words.set(key,(ledger.taken.words.mustGet(key) & ~(1<<(slot%240))) as uint240);
                val bucket=(i/240) as uint4;
                val free=ledger.free.get(bucket);
                val word=free.isFound?(free.loadValue() as int):0;
                ledger.free.set(bucket,(word | (1<<(i%240))) as uint240);
            }else{
                putReceipt(mutate ledger,i,{buyer:order.buyer,metadataHash:order.checkpoint.hash()});
            }
            // Return unspent execution credit, including bounced funds.
            sendExact(order.buyer,order.credit);
            root.ledger=ledger.toCell();
            root.active-=1;
            root.locked-=order.credit;
            root.orders.delete(i);
            save(root);
            return;
        }
        val ceiling=s.loadCoins();
        s.assertEnd();
        val charge=retryCharge(order);
        // Bind a sponsor's payment to this draw, even across index reuse.
        if(query!=order.seed || now<order.updated+RETRY_AFTER || now>=order.progress+STALE ||
            value<charge || ceiling<charge ||
            contract.getOriginalBalance()-value<root.locked+contract.getStorageDuePayment()) {
            refund(who);return;
        }
        order.updated=now;
        sendExact(who,value-charge);
        if(order.segment==STEPS){
            val used=min(order.credit,delivery());
            root.locked-=used;
            order.credit-=used;
            persist(mutate root,i,order);
            issue(cfg,i,order.buyer,order.checkpoint);
        }else{
            val extra=max(0,quote(order.segment,true)-order.credit);
            order.credit+=extra;
            root.locked+=extra;
            scheduleStep(mutate root,i,order);
        }
        return;
    }
    if(op==0x52454c59) {
        val i=s.loadUint(12);
        val buyer=s.loadAddress();
        val metadata=s.loadRef();
        s.assertEnd();
        val proof=receipt(root.ledger.load(),i);
        if(proof==null || value<relayPrice()){refund(who);return;}
        val record=proof!;
        if(record.buyer!=buyer || record.metadataHash!=metadata.hash()){refund(who);return;}
        issue(cfg,i,buyer,metadata);
        sendExact(who,value-relayPrice());
        return;
    }
    throw 400;
}

fun onBouncedMessage(in:InMessageBounced) {
    var s=in.bouncedBody;
    if(s.remainingBitsCount()<128){return;}
    s.skipBouncedPrefix();
    if(s.loadUint(32)!=0x494e4954){return;}
    val i=s.loadUint(64);
    var root=state();
    if(i>=root.next || !destination(root.cfg.load(),i).addressMatches(in.senderAddress)){return;}
    val found=root.orders.get(i as uint12);
    if(!found.isFound){
        val proof=receipt(root.ledger.load(),i);
        if(proof!=null){refund(proof!.buyer);}
        return;
    }
    var order=found.loadValue().load();
    if(order.segment!=STEPS){return;}
    val returned=max(0,in.valueCoins-calculateGasFee(0,25000));
    order.credit+=returned;
    root.locked+=returned;
    persist(mutate root,i as uint12,order);
}

get fun get_admin():address {return state().cfg.load().owner;}
get fun get_pending_owner():address? {return state().pending;}
get fun get_upload_count():int {return state().count;}
get fun get_collection_data():(int,cell,address) {
    val root=state();
    val cfg=root.cfg.load();
    return (root.next,cfg.profile,cfg.owner);
}
get fun get_nft_address_by_index(index:int):address {
    return destination(state().cfg.load(),index).calculateAddress();
}
get fun get_nft_content(_index:int,individualContent:cell):cell {return individualContent;}
get fun get_cost_bound():int {return costBound();}
get fun get_retry_price(index:uint12):int {return retryCharge(state().orders.mustGet(index).load());}
get fun get_relay_price():int {return relayPrice();}
get fun get_reserve():int {return reserve(state());}
get fun get_supply():(int,int,int,int) {
    val root=state();
    return (root.minted,root.next,EDITION_SIZE,root.active);
}
get fun get_order(index:uint12):Order {return state().orders.mustGet(index).load();}
get fun get_mint_price():int {return state().price;}
get fun get_price_cap():int {return PRICE_CAP;}
get fun royalty_params():(int,int,address) {return (5,100,state().cfg.load().owner);}
get fun is_pending(index:uint12):bool {return state().orders.exists(index);}
get fun get_prompt(txt:cell):int {return parsePrompt(txt.beginParse(),state().cfg.load().lexicon,true,true);}
get fun is_taken(attrs:int):bool {return isTaken(state().ledger.load().taken,attrs);}
