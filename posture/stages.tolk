var tables=state.pages.mustGet(0).beginParse();
        val normal=createMapFromLowLevelDict<uint8,cell>(tables.loadDict());
        val classes=createMapFromLowLevelDict<uint8,cell>(tables.loadDict());
        var cond=classes.mustGet(theme).beginParse();
        var sum=0;
        var tail=beginCell().endCell();
        var rng=seed<262144 ? seed : (seed&65535);
        val mode=seed>>18;
        var laneIndex=0;
        var part=0;
        repeat(4) {
            var word=0;
            repeat(16) {
                var lane=0;
                if (part<2) {
                    rng=(1664525*rng+1013904223)&0xffffffff;
                    lane=normal.mustGet(rng>>24).beginParse().loadUint(8);
                    if(mode==1 && laneIndex<2) {
                        lane=((seed>>(16+laneIndex))&1)*63;
                    }
                    laneIndex+=1;
                } else {
                    lane=cond.loadUint(8);
                }
                word=(word<<16)|lane;
                sum+=lane;
            }
            tail=beginCell().storeUint(word,246).storeRef(tail).endCell();
            part+=1;
        }
        val input=beginCell().storeUint(sum<<5,20).storeRef(tail).endCell();
        val h=dense4(input,state.pages.mustGet(1+82*mode),8,mask);
        val context=dense8(h,state.pages.mustGet(2+82*mode),8,mask);
        j={buyer:in.senderAddress,theme,seed,row:0,crc:CRC_INIT,a:1,b:0,context,query,image:beginCell().endCell(),phase:4,site:0,grid:[],nextGrid:[]};
    } else {
        assert (op == 0x434f4e54 && in.senderAddress == contract.getAddress()) throw 401;
        j = Job.fromCell(req.loadRef());
        if (j.row == 128) {
            val answer = beginCell().storeUint(0x504e4721, 32).storeUint(j.theme, 8)
                .storeUint(j.seed, 19).storeUint(j.query,64).storeRef(finish(j,state.pages.mustGet(165 + light(j.seed)))).endCell();
            sendTo(j.buyer, answer);
            return;
        }
        val ordinal=j.theme>=18 ? j.theme-3 : (j.theme as int);
        val index=20*(ordinal/15)+82*(j.seed>>18);
        if (j.phase==4) {
            // Prepend the pose features to the reversed 16-lane context chain.
            j.context=pose(j.context,state.pages.mustGet(index+3),8,mask);
            j.phase=0;
        } else if (j.phase==0) {
            repeat(2) {
                var src=dense16(j.context,state.pages.mustGet(index+4+j.site),4,mask).beginParse();
                val offset=src.loadUint(20);
                src=src.loadRef().beginParse();
                val d=src.loadUint(246);
                src=src.loadRef().beginParse();
                val c=src.loadUint(246);
                src=src.loadRef().beginParse();
                val b=src.loadUint(246);
                src=src.loadRef().beginParse();
                val a=src.loadUint(246);
                j.grid.set(j.site,beginCell().storeUint(offset,20).storeUint(a,246)
                    .storeUint(b,246).storeUint(c,246).storeUint(d,246).endCell());
                j.site+=1;
            }
            if (j.site==16) {
                j.site=0;
                j.phase=1;
                j.context=beginCell().endCell();
            }
        } else if (j.phase==1 || j.phase==2) {
            val first=j.phase==1;
            val n=first ? 4 : 8;
            val weights=state.pages.mustGet(index+(first ? 20 : 21));
            repeat(first ? 1 : 4) {
                val k=j.site;
                val row=k/n;
                val col=k%n;
                val right=first ? min(col+1,n-1) : max(col-1,0);
                val down=first ? min(row+1,n-1) : max(row-1,0);
                val p0=j.grid.mustGet(k);
                val p1=j.grid.mustGet(row*n+right);
                val p2=j.grid.mustGet(down*n+col);
                val p3=j.grid.mustGet(down*n+right);
                val y=first ? conv16(p0,p1,p2,p3,weights,mask) : conv8(p0,p1,p2,p3,weights,mask);
                var channel=0;
                repeat(4) {
                    val dst=(2*row+(channel>>1))*2*n+2*col+(channel&1);
                    j.nextGrid.set(dst,y.get(first ? channel : 3-channel));
                    channel+=1;
                }
                j.site+=1;
            }
            if (j.site==n*n) {
                j.grid=j.nextGrid;
                j.nextGrid=[];
                j.phase+=1;
                j.site=0;
            }
        } else if (j.site<16) {
            val weights=state.pages.mustGet(index+22);
            val row=j.row>>3;
            var col=j.site;
            var left=j.grid.mustGet(row*16+col);
            var below=j.grid.mustGet(min(15,row+1)*16+col);
            repeat(8) {
                val k=min(15,col+1);
                val right=j.grid.mustGet(row*16+k);
                val diagonal=j.grid.mustGet(min(15,row+1)*16+k);
                val tile=conv4(left,right,below,diagonal,weights,mask);
                j.nextGrid.set(col,tile);
                j.grid.delete(row*16+col);
                left=right;
                below=diagonal;
                col+=1;
            }
            j.site=col;
        } else {
            writeBand(mutate j);
            j.nextGrid=[];
            j.site=0;
        }
    }