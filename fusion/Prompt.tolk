// UTF-8, Latin and Cyrillic. Word keys are literal, bounded, nonzero bytes.
// Return -1 for a malformed, unknown or conflicting request. Indices 4 and
// 8 in the coat and backdrop slots represent an unspecified factor.
// With "open" set, headwear, neckwear and style may also stay unspecified
// (15, 15 and 3), and a request without any trait is a fully random draw.
fun parsePrompt(input:slice,vocab:cell,extra:bool,open:bool=false):int {
    var s=input;
    if (s.remainingBitsCount()>896 || (s.remainingBitsCount()&7)!=0 || s.remainingRefsCount()!=0) {
        return -1;
    }
    val lex=createMapFromLowLevelDict<uint256,uint6>(vocab);
    var coat=4;
    var gear=15;
    var world=8;
    var view=5;
    var neck=15;
    var style=3;
    var modifier=0;
    var flags=0;
    var length=0;
    var word=0;
    var count=0;
    // Consume at least one byte on every pass except the final flush.
    while (!s.isEmpty() || word!=0) {
        var c=s.isEmpty()?32:s.loadUint(8);
        val lower=c|32;
        if ((lower>=97 && lower<=122) || c==51) {
            if (length>=32) {return -1;}
            word=(word<<8)|lower;
            length+=1;
        } else if (c==0xd0 || c==0xd1) {
            if (s.isEmpty() || length>30) {return -1;}
            c=(c<<8)|s.loadUint(8);
            if (c==0xd081 || c==0xd191) {c=0xd0b5;}
            if (c>=0xd090 && c<=0xd09f) {c+=32;}
            if (c>=0xd0a0 && c<=0xd0af) {c+=224;}
            if (!((c>=0xd0b0 && c<=0xd0bf) || (c>=0xd180 && c<=0xd18f))) {return -1;}
            word=(word<<16)|c;
            length+=2;
        } else {
            // The set of allowed separators fits in a 64-bit mask.
            // Whitespace TAB/LF/CR/space plus ! , - . : ; ?
            if (((0x8c00700300002600>>c)&1)==0) {return -1;}
            if (word!=0) {
                count+=1;
                val res=lex.get(word);
                if (!res.isFound || count>18) {return -1;}
                val id=res.loadValue();
                if (modifier!=0) {
                    if ((modifier==40 && id!=10 && id!=34 && id!=46 && id!=53) ||
                        (modifier==41 && id!=35) ||
                        (modifier==42 && id!=5 && id!=36) ||
                        (modifier==43 && id!=14) ||
                        (modifier==44 && id!=45 && id!=49)) {return -1;}
                    modifier=0;
                }
                if (id<4) {
                    if (coat!=4 && coat!=id) {return -1;}
                    coat=id;
                } else if (id<12) {
                    if (gear!=15 && gear!=id-4) {return -1;}
                    gear=id-4;
                } else if (id<20) {
                    if (world!=8 && world!=id-12) {return -1;}
                    world=id-12;
                } else if (id<28) {
                    flags|=1<<(id-20);
                } else if (id<33) {
                    if (view!=5 && view!=id-28) {return -1;}
                    view=id-28;
                } else if (id<37) {
                    if (!extra || (neck!=15 && neck!=id-33)) {return -1;}
                    neck=id-33;
                } else if (id<40) {
                    if (!extra || (style!=3 && style!=id-37)) {return -1;}
                    style=id-37;
                } else if (id>=46 && id<50) {
                    if (!extra || (gear!=15 && gear!=id-38)) {return -1;}
                    gear=id-38;
                } else if (id>=50) {
                    if (!extra || id>53 || (neck!=15 && neck!=id-46)) {return -1;}
                    neck=id-46;
                } else if (id<45) {
                    modifier=id;
                } else {
                    flags|=256;
                }
                word=0;
                length=0;
            }
        }
    }
    if (modifier!=0 || ((flags&256)!=0 && neck!=3)) {return -1;}
    if ((flags&192)!=0) {
        if ((flags&192)!=192 || (gear!=15 && gear!=0) || (neck!=15 && neck!=0)) {return -1;}
        gear=0;
        if (open) {neck=0;}
    }
    if (!open && coat==4 && gear==15 && world==8 && view==5 && neck==15 && style==3) {return -1;}
    if (gear==15 && !open) {gear=0;}
    if ((flags&2)!=0 && gear!=3 && gear!=4 && gear!=5 && gear!=7 && gear!=8 && gear!=10 && gear!=11) {return -1;}
    if ((flags&4)!=0 && world!=7) {return -1;}
    if ((flags&8)!=0 && world!=4) {return -1;}
    if ((flags&16)!=0 && world!=5) {return -1;}
    if ((flags&32)!=0 && world!=2) {return -1;}
    if (neck==15 && !open) {neck=0;}
    if (style==3 && !open) {style=0;}
    return (style<<20)|(neck<<16)|(view<<12)|(coat<<8)|(gear<<4)|world;
}

fun completePrompt(request:int,seed:int):int {
    val coat=(request>>8)&15;
    val world=request&15;
    val high=((request>>20)<<13)|(((request>>16)&3)<<11);
    return high|((coat==4 ? (seed>>12)&3 : coat)<<6) | (((request>>4)&7)<<3) |
        (world==8 ? (seed>>14)&7 : world);
}
