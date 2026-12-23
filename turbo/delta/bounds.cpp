// Full input-space certificate for the fixed Delta weights. This is a
// native reference, not a claim that 31 million TVM calls were executed.
// delta/check.cjs supplies the exact exported bytes, palettes and JS samples.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
#ifdef NDEBUG
#error Compile the certificate with assertions enabled
#endif

namespace {
using namespace std;
constexpr int seedCount = 32768, sites = 256;
using u8 = uint8_t;
using u64 = uint64_t;
int8_t weights[16][7][sites], activation[sites][seedCount];
u8 gains[960][sites], coefficients[960][16384], table[256], palette[60][4][256][3];
int16_t z[7][seedCount];
struct Sample { int seed; u64 signature; };
Sample references[960][7];

template<class T> void readBytes(T& x) {
    const auto size = fread(&x, 1, sizeof(x), stdin);
    assert(size == sizeof(x));
}
u64 little(int n) {
    u64 v = 0;
    for (int i=0; i<n; ++i) {
        int b = getchar();
        assert(b != EOF);
        v |= u64(b) << (i*8);
    }
    return v;
}
int load() {
    u8 header[265];
    readBytes(header);
    assert(header[0]=='S' && header[1]=='C' && header[2]=='D' && header[3]=='1');
    readBytes(weights);
    readBytes(gains);
    readBytes(coefficients);
    readBytes(table);
    readBytes(palette);
    for (auto& row : references) for (auto& s : row) {
        s.seed = int(little(2));
        s.signature = little(8);
        assert(s.seed < seedCount);
    }
    assert(getchar() == EOF);
    return header[5];
}

int project(int bank) {
    int peak = 0;
    for (unsigned seed=0; seed<seedCount; ++seed) {
        uint32_t r = seed + (bank/8)*seedCount;
        for (int k=0; k<9; ++k) {
            r = r*1664525u + 1013904223u;
            if (k>=2) z[k-2][seed] = table[r>>24]-32;
        }
    }
    for (int i=0; i<sites; ++i) {
        int norm = 0;
        for (int j=0; j<7; ++j) norm += abs(int(weights[bank][j][i]));
        // Packed preactivation and offset addition cannot cross a lane.
        assert(18440-32*norm >= 0 && 18440+32*norm < 32768);
        peak = max(peak,norm);
        for (int s=0; s<seedCount; ++s) {
            int v = 8;
            for (int j=0; j<7; ++j) v += weights[bank][j][i]*z[j][s];
            activation[i][s] = int8_t(clamp(v>>4,-128,127));
        }
    }
    return peak;
}

using Frame = array<u8,16384>;
Frame reconstruct(int pos) {
    const auto& g = gains[pos];
    Frame q{};
    for (int i=0; i<16384; ++i) {
        const int x=i%128, y=i/128, t=(y/8)*16+x/8;
        const int p = (x?q[i-1]:0) + (y?q[i-128]:0) - (x&&y?q[i-129]:0);
        q[i] = u8(p+coefficients[pos][i]);
        assert(g[t] <= 15);
        const int shift = 2*g[t];
        assert(q[i] >= shift && q[i]+shift <= 255);
        // Away from the upper-left corners exactly one tile shift remains
        // in the predictor. At a corner up to three neighbours contribute.
        const int radius = x%8||y%8 ? shift :
            2*((x?g[t-1]:0)+(y?g[t-16]:0)+(x&&y?g[t-17]:0));
        assert(p>=radius && p+radius<=255);
        if (y%8==1 && x<4) assert(coefficients[pos][i]==0);
    }
    return q;
}

int minimum=256, maximum=-256;
void checkLanes(const Frame& q, int pos, int bias) {
    const auto& g=gains[pos];
    for (int i=0; i<sites; ++i) {
        const int x=i%16, y=i/16, p=y*1024+8*x;
        const int base=q[p]-(y?q[p-128]:0)-(x?q[p-1]:0)+(y&&x?q[p-129]:0);
        const int l=x?g[i-1]:0, u=y?g[i-16]:0, d=x&&y?g[i-17]:0;
        const auto here=activation[i], left=activation[max(0,i-1)];
        const auto up=activation[max(0,i-16)], diag=activation[max(0,i-17)];
        int lo=256,hi=-256;
        for (int s=0; s<seedCount; ++s) {
            const int v=base+((here[s]*g[i]+32)>>6)-((left[s]*l+32)>>6)
                -((up[s]*u+32)>>6)+((diag[s]*d+32)>>6);
            lo=min(lo,v); hi=max(hi,v);
        }
        minimum=min(minimum,lo); maximum=max(maximum,hi);
        assert(lo+bias>=0 && hi+bias<255);
    }
}

// Identical images must give the same signature at these common sample
// sites. Accept only if *all* signatures are different. A collision would
// require comparing the full RGB images before claiming uniqueness.
void sample(const Frame& q,int pos,vector<u64>& hashes) {
    const auto& g=gains[pos];
    const auto& lut=palette[pos/16];
    array<u64,seedCount> h{};
    for (int y=0; y<8; ++y) for (int x=0; x<8; ++x) {
        const int xx=16*x+4+(y%4), yy=16*y+4+(x%4);
        const int i=yy/8*16+xx/8;
        const int base=q[yy*128+xx];
        for (int s=0; s<seedCount; ++s) {
            const int v=base+((activation[i][s]*g[i]+32)>>6);
            const int seed=(pos%16)*seedCount+s;
            const auto& col=lut[(seed^(seed>>7)^(seed>>14))&3][v];
            unsigned rgb=(unsigned(col[0])<<16)|(unsigned(col[1])<<8)|col[2];
            h[s]=(h[s]^rgb)*1099511628211ULL;
        }
    }
    for (const auto& row : references[pos]) assert(h[row.seed]==row.signature);
    hashes.insert(hashes.end(),h.begin(),h.end());
}
}
int main(){
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
#endif
    const int bias=load();
    std::vector<u64> all;
    all.reserve(seedCount*960);
    int maxWeight=0;
    for (int bank=0; bank<16; ++bank) {
        maxWeight=std::max(maxWeight,project(bank));
        for (int pos=0; pos<960; ++pos) {
            if (pos/240+8*(pos%2)+4*(pos%16/8)!=bank) continue;
            const Frame q=reconstruct(pos);
            checkLanes(q,pos,bias);
            sample(q,pos,all);
        }
    }
    assert(all.size()==seedCount*960);
    std::sort(all.begin(),all.end());
    assert(std::adjacent_find(all.begin(),all.end())==all.end());
    std::cout << all.size() << ' ' << minimum << ' ' << maximum << ' '
              << maxWeight << ' ' << bias << '\n';
}
