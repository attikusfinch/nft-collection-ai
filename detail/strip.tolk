} else if (j.site<16) {
            // Expand four coarse sites and consume all sixteen detail sites immediately.
            // nextGrid 0..31 carries the preceding scanline, 32..33 its left context.
            // 48..63 holds the current PNG strip and is overwritten every eight rows.
            val weights=state.pages.mustGet(index+22);
            val head=state.pages.mustGet(index+23);
            val row=j.row>>3;
            var col=j.site;
            var left=j.grid.mustGet(row*16+col);
            var below=j.grid.mustGet(min(15,row+1)*16+col);
            repeat(4) {
                val k=min(15,col+1);
                val right=j.grid.mustGet(row*16+k);
                val diagonal=j.grid.mustGet(min(15,row+1)*16+k);
                val y=conv4(left,right,below,diagonal,weights,mask);
                val p=y.get(0);
                val q=y.get(1);
                val r=y.get(2);
                val s=y.get(3);
                val c=col*2;
                val u=row==0 ? p : j.nextGrid.mustGet(c);
                val v=row==0 ? q : j.nextGrid.mustGet(c+1);
                val l=col==0 ? p : j.nextGrid.mustGet(32);
                val d=col==0 ? u : j.nextGrid.mustGet(33);
                val m=col==0 ? r : j.nextGrid.mustGet(c-1);
                var tl=detail4(p,l,u,d,head,mask).beginParse();
                var tr=detail4(q,p,v,u,head,mask).beginParse();
                var bl=detail4(r,m,p,l,head,mask).beginParse();
                var br=detail4(s,r,q,p,head,mask).beginParse();
                var tile=beginCell();
                repeat(4) { tile.storeSlice(tl.loadBits(32)).storeSlice(tr.loadBits(32)); }
                repeat(4) { tile.storeSlice(bl.loadBits(32)).storeSlice(br.loadBits(32)); }
                j.nextGrid.set(48+col,tile.endCell());
                j.nextGrid.set(c,r);
                j.nextGrid.set(c+1,s);
                j.nextGrid.set(32,q);
                j.nextGrid.set(33,v);
                j.grid.delete(row*16+col);
                left=right;
                below=diagonal;
                col+=1;
            }
            j.site=col;
        } else {
            writeBand(mutate j);
            j.site=0;
        }
    }