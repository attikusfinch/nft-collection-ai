import "Orders"
import "Order"
import "Edition"
import "shared"
import "lanes"
import "strategy"
import "@stdlib/gas-payments"

// The collection itself runs the TVM decoder. Only the NFT ever receives
// the image. Self-messages contain an index and a commitment to a saved step.
const MAX_JOBS = 8
const RETRY_AFTER = 1200
const THEMES = ((1<<63)-1) ^ (7<<15)

struct Work {
    updated: uint32
    job: Cell<Job>?
}
struct Studio {
    count: uint16
    expected: uint256
    available: uint6
    live: uint63
    sale: Cell<Collection>
    pages: Model
    jobs: map<uint64, Work>
}

fun width(x:int):int asm "UBITSIZE"
fun bounceable():bool asm "INMSG_BOUNCE"

// Well-formed paid requests should also get change back when the wallet
// used a non-bounceable destination. Preserve exit codes for bouncing ones.
fun decline(dest:address,reason:int) {
    if(bounceable()){throw reason;}
    sendTo(dest,beginCell().endCell());
}

// Select a uniform rank in the unsold theme mask. Even at the very end of
// the sale this takes no dictionary scans and never needs a rejection loop.
fun studioOrder(mutate root:Studio, mutate sale:Collection, requested:int):(int,int) {
    random.initialize();
    var theme=requested;
    if(theme==255) {
        assert(root.available>0) throw 406;
        var live=root.live;
        repeat(random.range(root.available)) {live&=live-1;}
        theme=width(live&(-live))-1;
    } else if(theme>=128 && theme<=148 && theme!=133) {
        theme=chooseCoat(sale,(theme-128)*3);
    }
    assert(theme<63 && (theme<15 || theme>17)) throw 404;
    var seed=0;
    var n=0;
    if(DIRECT_IMAGE){
        // For free seeds the shuffle only needs the slot. The two low
        // round bits below guarantee uniqueness without the reserved lows.
        val old=sale.draws.get(theme);
        var d:Draw=old.isFound?old.loadValue():{issued:0,taken:0};
        n=d.issued+1;
        assert(n<=THEME_LIMIT) throw 406;
        val left=4-(d.issued&3);
        var remaining=15^d.taken;
        repeat(random.range(left)){remaining&=remaining-1;}
        val next=remaining&(-remaining);
        val pos=(d.issued&~3)+width(next)-1;
        var q=queueOf(sale,theme).order as slice;
        q.skipBits(6*pos);
        seed=q.preloadUint(4)<<15;
        sale.draws.set(theme,{issued:n,taken:left==1?0:d.taken|next});
    }else{
        seed=drawSeed(mutate sale,theme);
        n=issued(sale,theme);
    }
    if(n==THEME_LIMIT) {
        root.available-=1;
        root.live&=~(1<<theme);
    }
    if(FREE_SEEDS) {
        // Each slot occurs once in each of four rounds, guaranteed on export.
        // Two round bits ensure distinct seeds, even if the RNG repeats.
        return (theme,(seed&0x78000)|(random.range(8192)<<2)|((n-1)>>4));
    }
    return (theme,seed);
}

fun saleData(): Collection { return Studio.fromCell(contract.getData()).sale.load(); }

fun storeSale(mutate root:Studio, sale:Collection) {
    root.sale=sale.toCell();
    contract.setData(root.toCell());
}

// Budget the item, TVM execution, the outgoing NFT message and self-messages.
// Also protect the pre-existing balance in the action phase on every step.
fun costBound():coins {
    val delivery=ON_READ ? calculateForwardFee(0,12000,48) :
        DIRECT_IMAGE ? (PORTABLE ? calculateForwardFee(0,127000,160) : calculateForwardFee(0,74000,100)) :
        JPEG_SALE ? (PORTABLE ? calculateForwardFee(0,100000,150) : calculateForwardFee(0,70000,115)) :
        DELTA_SALE && !PORTABLE ? calculateForwardFee(0,88000,140) : calculateForwardFee(0,154000,320);
    return ITEM_VALUE+delivery+calculateGasFee(0,GAS_BUDGET)+
        (STEPS-1)*(calculateForwardFee(0,1024,2)+calculateGasFee(0,100));
}

fun protectBalance(inbound:coins) {
    reserveGramsOnBalance(max(0,contract.getOriginalBalance()-inbound),
        RESERVE_MODE_EXACT_AMOUNT | RESERVE_MODE_BOUNCE_ON_ACTION_FAIL);
}

fun runStep(mutate root:Studio, mutate j:Job) {
    val index=j.query;
    if (advance(mutate j,root.pages)) {
        val sale=root.sale.load();
        val order=sale.pending.mustGet(index,405);
        assert (order.theme==j.theme && order.seed==j.seed) throw 408;
        val light=(j.seed^(j.seed>>7)^(j.seed>>14))&3;
        val png=prefix(j.image,root.pages.mustGet(HEADERS+light),ordinal(j.theme));
        // Keep the timeout until a real item has acknowledged its INIT.
        root.jobs.set(index,{updated:blockchain.now(),job:null});
        contract.setData(root.toCell());
        issue(sale,index,order,j.theme,j.seed,png);
        return;
    }
    val job=j.toCell();
    root.jobs.set(index,{updated:blockchain.now(),job});
    contract.setData(root.toCell());
    val body=beginCell().storeUint(0x53544550,32).storeUint(index,12).storeUint(job.hash(),256).endCell();
    // RAWRESERVE isolates the prior balance. After any change is sent the
    // remaining payment follows this job, including concurrent requests.
    createMessage({bounce:BounceMode.NoBounce,dest:contract.getAddress(),value:0,body})
        .send(SEND_MODE_CARRY_ALL_BALANCE | SEND_MODE_BOUNCE_ON_ACTION_FAIL);
}

fun onInternalMessage(in:InMessage) {
    var s=in.body;
    if (s.isEmpty()) { return; }
    val op=s.loadUint(32);
    var root=Studio.fromCell(contract.getData());
    if (op==0x55504c44) {
        assert (root.count<PAGE_COUNT && in.body.hash()==root.expected) throw 403;
        root.expected=s.loadUint(256);
        root.pages.set(root.count as uint10,s.loadRef());
        s.assertEnd();
        root.count+=1;
        contract.setData(root.toCell());
        return;
    }
    if (op==0x53544550) {
        assert (!DIRECT_IMAGE && in.senderAddress==contract.getAddress()) throw 401;
        val index=s.loadUint(12);
        val expected=s.loadUint(256);
        s.assertEnd();
        val entry=root.jobs.get(index);
        if (!entry.isFound) { return; }
        val work=entry.loadValue();
        if (work.job==null || work.job!.hash()!=expected) { return; }
        var job=work.job!.load();
        assert (job.query==index) throw 408;
        protectBalance(in.valueCoins);
        runStep(mutate root,mutate job);
        return;
    }
    var sale=root.sale.load();
    val query=s.loadUint(64);
    if (op==0x45444954) {
        assert (in.senderAddress==sale.owner) throw 401;
        val name=s.loadRef();
        val image=s.loadRef();
        s.assertEnd();
        editProfile(mutate sale,name,image);
        storeSale(mutate root,sale);
        return;
    }
    if (op==0x693d3950) {
        s.assertEnd();
        val reply=beginCell().storeUint(0xa8cb00ad,32).storeUint(query,64)
            .storeUint(ROYALTY_NUMERATOR,16).storeUint(ROYALTY_DENOMINATOR,16).storeAddress(sale.owner).endCell();
        sendTo(in.senderAddress,reply);
        return;
    }
    if (op==0x41434b21) {
        val i=s.loadUint(64);
        s.assertEnd();
        assert (destination(sale.itemCode,i).addressMatches(in.senderAddress)) throw 401;
        if (!sale.pending.exists(i)) { return; }
        sale.pending.delete(i);
        if(!DIRECT_IMAGE){root.jobs.delete(i);}
        sale.minted+=1;
        storeSale(mutate root,sale);
        return;
    }
    val outstanding=sale.next-sale.minted;
    if (op==0x57495448) {
        assert (in.senderAddress==sale.owner) throw 401;
        s.assertEnd();
        val reserve=STORAGE_RESERVE+outstanding*ITEM_VALUE;
        assert (contract.getOriginalBalance()>reserve) throw 402;
        reserveGramsOnBalance(reserve,RESERVE_MODE_EXACT_AMOUNT | RESERVE_MODE_BOUNCE_ON_ACTION_FAIL);
        createMessage({bounce:BounceMode.NoBounce,dest:sale.owner,value:0})
            .send(SEND_MODE_CARRY_ALL_BALANCE | SEND_MODE_BOUNCE_ON_ACTION_FAIL);
        return;
    }
    assert (op==0x4d494e54 || op==0x52455452) throw 400;
    assert (in.senderAddress.getWorkchain()==0) throw 403;
    if(in.valueCoins<sale.price){decline(in.senderAddress,402);return;}
    if(root.count!=PAGE_COUNT || root.expected!=0){decline(in.senderAddress,409);return;}
    val floor=costBound();
    // A fee increase can pause new sales. Already-paid buyers can still
    // finish their reserved orders by supplying the current execution cost.
    val payment=op==0x52455452 ? (max(floor,sale.price) as coins) : sale.price;
    if(payment<floor || in.valueCoins<payment) {
        sendTo(in.senderAddress,beginCell().endCell());
        return;
    }
    var i=sale.next;
    var order:Order;
    if (op==0x4d494e54) {
        val requested=s.loadUint(8);
        s.assertEnd();
        if(i>=EDITION_SIZE){decline(in.senderAddress,406);return;}
        if(requested!=255){
            var mask=0;
            if(requested<63 && (requested<15 || requested>17)){
                mask=1<<requested;
            } else if(requested>=128 && requested<=148 && requested!=133){
                mask=7<<((requested-128)*3);
            } else {decline(in.senderAddress,404);return;}
            if((mask&root.live)==0){decline(in.senderAddress,406);return;}
        }
        if (outstanding>=MAX_JOBS) {
            // Refund before drawing a seed, even for a non-bounceable transfer.
            sendTo(in.senderAddress,beginCell().endCell());
            return;
        }
        val (theme,seed)=studioOrder(mutate root,mutate sale,requested);
        order={buyer:in.senderAddress,theme,seed};
        if(DIRECT_IMAGE){order.stamp();}
        sale.pending.set(i,order);
        sale.next+=1;
        root.sale=sale.toCell();
    } else {
        i=s.loadUint(64);
        s.assertEnd();
        val pending=sale.pending.get(i);
        if(!pending.isFound){decline(in.senderAddress,405);return;}
        order=pending.loadValue();
        if(DIRECT_IMAGE){
            if(blockchain.now()<order.updatedAt()+RETRY_AFTER){
                sendTo(in.senderAddress,beginCell().endCell());
                return;
            }
            order.stamp();
            sale.pending.set(i,order);
            root.sale=sale.toCell();
        }else{
            val active=root.jobs.get(i);
            if (active.isFound && blockchain.now()<active.loadValue().updated+RETRY_AFTER) {
                sendTo(in.senderAddress,beginCell().endCell());
                return;
            }
        }
    }
    protectBalance(in.valueCoins);
    if (in.valueCoins>payment+1000000) {
        createMessage({bounce:BounceMode.NoBounce,dest:in.senderAddress,value:in.valueCoins-payment})
            .send(SEND_MODE_REGULAR);
    }
    if(DIRECT_IMAGE){
        val content=order.request(i,root.pages);
        contract.setData(root.toCell());
        sendItem(sale,i,order,content);
        return;
    }
    if(PORTABLE && JPEG_SALE) {
        val seed=order.seed;
        val light=(seed^(seed>>7)^(seed>>14))&3;
        val head=header(root.pages.mustGet(HEADERS+light),ordinal(order.theme));
        var part=beginCell().storeUint(order.theme,8).storeUint(seed,19).endCell().beginParse();
        val asset=start(mutate part,order.buyer,root.pages);
        val data=beginCell().storeUint(order.theme,8).storeUint(seed,19)
            .storeRef(root.pages.mustGet(120)).storeRef(asset.pair!).storeRef(head).endCell();
        root.jobs.set(i,{updated:blockchain.now(),job:null});
        contract.setData(root.toCell());
        sendItem(sale,i,order,data);
        return;
    }
    if(PORTABLE && !JPEG_SALE) {
        val o=ordinal(order.theme);
        val seed=order.seed;
        val group=2*((seed>>15)&1)+(seed>>18);
        val net=child(root.pages.mustGet(120+group).beginParse(),o/15);
        val light=(seed^(seed>>7)^(seed>>14))&3;
        val head=header(root.pages.mustGet(HEADERS+light),o);
        var part=beginCell().storeUint(order.theme,8).storeUint(seed,19).endCell().beginParse();
        val asset=start(mutate part,order.buyer,root.pages);
        assert(!asset.dynamic) throw 408;
        var individual=beginCell().storeUint(order.theme,8).storeUint(seed,19);
        if(!NO_PNG_SUMS){individual.storeUint(asset.image.beginParse().preloadUint(64),64);}
        val data=individual.storeRef(root.pages.mustGet(124)).storeRef(asset.pair!).storeRef(net).storeRef(head).endCell();
        root.jobs.set(i,{updated:blockchain.now(),job:null});
        contract.setData(root.toCell());
        sendItem(sale,i,order,data);
        return;
    }
    if(ON_READ) {
        // TEP-62 stores the generator inputs in the item. Clients call
        // get_nft_content on the collection to obtain the TEP-64 metadata.
        val content=beginCell().storeUint(i,12).storeUint(order.theme,8).storeUint(order.seed,19).endCell();
        root.jobs.set(i,{updated:blockchain.now(),job:null});
        contract.setData(root.toCell());
        sendItem(sale,i,order,content);
        return;
    }
    var request=order.request(i,root.pages).beginParse();
    var job=start(mutate request,order.buyer,root.pages);
    runStep(mutate root,mutate job);
}
fun onBouncedMessage(_in:InMessageBounced) {}

get fun get_admin():address { return saleData().owner; }
get fun get_upload_count():int { return Studio.fromCell(contract.getData()).count; }
get fun get_collection_data():(int,cell,address) {
    val sale=saleData();
    return (sale.next,sale.fixed.load().metadata,sale.owner);
}
get fun get_collection_profile():(cell,cell) {
    val fields=metadataFields(saleData().fixed.load().metadata);
    return (fields.mustGet("name".sha256()),fields.mustGet("image".sha256()));
}
get fun get_nft_address_by_index(index:int):address {
    return destination(saleData().itemCode,index).calculateAddress();
}
get fun get_nft_content(index:int,individualContent:cell):cell {
    if(!ON_READ){return individualContent;}
    val root=Studio.fromCell(contract.getData());
    var s=individualContent.beginParse();
    assert(s.loadUint(12)==index && index<root.sale.load().next) throw 404;
    var j=start(mutate s,contract.getAddress(),root.pages);
    assert(!j.dynamic && advance(mutate j,root.pages)) throw 404;
    val light=(j.seed^(j.seed>>7)^(j.seed>>14))&3;
    val png=prefix(j.image,root.pages.mustGet(HEADERS+light),ordinal(j.theme));
    return itemMetadata(index,j.theme,j.seed,png);
}
get fun get_cost_bound():int { return costBound(); }
get fun get_retry_price():int { return max(costBound(),saleData().price); }
get fun get_supply():(int,int,int,int) {
    val root=Studio.fromCell(contract.getData());
    val sale=root.sale.load();
    return (sale.minted,sale.next,EDITION_SIZE,THEMES^root.live);
}
get fun get_mint_price():int { return saleData().price; }
get fun royalty_params():(int,int,address) { return (ROYALTY_NUMERATOR,ROYALTY_DENOMINATOR,saleData().owner); }
get fun is_pending(index:int):bool { return saleData().pending.exists(index); }
get fun get_issued(theme:int):int { return issued(saleData(),theme); }
get fun get_queue_seed(theme:int,pos:int):int {
    assert (pos>=0 && pos<64) throw 409;
    return queueSeed(queueOf(saleData(),theme),pos);
}
