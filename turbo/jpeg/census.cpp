// Independent integer decoder for the entire 19-bit input domain.
// Read the compiled model's numeric tensors rather than a training cache.
// A common subsequence of DC coefficients is a necessary invariant of an
// identical JPEG stream. Reject all collisions, including hash collisions.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
#ifdef NDEBUG
#error Build the certificate with assertions enabled
#endif

namespace {
using Byte = std::uint8_t;
using Hash = std::uint64_t;
constexpr int N = 32768, sites = 384, poses = 960;
#ifdef SC32
std::int16_t basis[16][5][32][7], base[poses][sites];
Byte mask[poses][3][sites], field[320][N];
#else
std::int8_t weights[poses][7][sites], base[poses][sites];
#endif
std::int8_t adjust[poses][4][3];
Byte lut[256], light[N];
int z[7][N], prev[N], curr[N];
Hash signature[N];
struct Sample {
    int seed;
    Byte scan[384];
};
Sample refs[poses][7];
std::vector<Hash> keys;

template<class T> void readBytes(T& into) {
    const auto n = fread(&into,1,sizeof(into),stdin);
    assert(n==sizeof(into));
}
void readInputs() {
    Byte head[4];
    readBytes(head);
#ifdef SC32
    assert(head[0]=='S' && head[1]=='C' && head[2]=='3' && head[3]=='2');
    const std::uint16_t one=1;
    assert(*reinterpret_cast<const Byte*>(&one)==1); // little endian SC32
    readBytes(basis);
    readBytes(mask);
#else
    assert(head[0]=='S' && head[1]=='C' && head[2]=='J' && head[3]=='2');
    readBytes(weights);
#endif
    readBytes(base);
    readBytes(adjust);
    readBytes(lut);
    for (auto& pose: refs) for(auto& ref:pose){
        int lo=getchar(),hi=getchar();
        assert(lo>=0 && hi>=0 && hi<128);
        ref.seed=lo+hi*256;
        readBytes(ref.scan);
    }
    assert(getchar()==EOF);
}

void features(int parity) {
    for(int s=0;s<N;s++){
        std::uint32_t v=s+parity*N;
        for(int i=0;i<9;i++){
            v=v*1664525u+1013904223u;
            if(i>=2)z[i-2][s]=int(lut[v>>24])-32;
        }
    }
}
int symbol(int delta) {
    assert(delta>=-127 && delta<=127);
    int p=1;
    while(p<=std::abs(delta))p*=2;
    return 256-2*p+(delta>=0?delta:p-1+delta);
}

int low=256, high=-256, peakNorm=0, maxDct=0;
#ifdef SC32
// Expose all reachable per-lane activations, once per shared bank.
// The byte projection is independent of the high four seed bits except
// for the parity bit, which determines the seven latent coordinates.
void project(int bank) {
    for (int t=0; t<320; ++t) {
        const int h=t/32, x=t%32;
        const auto& w=basis[bank];
        int v[7]{},norm=0;
        for(int j=0;j<7;j++) {
            v[j]=h<8 ? w[0][x][j]+h*w[1][x][j]+(h*(h-1)/2)*w[2][x][j]
                     : w[h-5][x][j];
            norm+=std::abs(v[j]);
        }
        assert(norm<=1015);
        peakNorm=std::max(peakNorm,norm);
        for(int s=0;s<N;s++){
            int dot=32896;
            for(int j=0;j<7;j++)dot+=z[j][s]*v[j];
            // The L1 bound also excludes carries during partial sums.
            field[t][s]=Byte(dot>>8);
        }
    }
}
#endif

void check(int pos) {
    std::fill_n(signature,N,0);
    for (int s=0;s<N;s++) {
        const int seed=(pos%16)*N+s;
        light[s]=(seed^(seed>>7)^(seed>>14))&3;
    }
#ifndef SC32
    // ALU lanes in the TVM start at 32832 - sum(z[j]*offset[j]).
    // After each add, the coefficient of a latent value is either its
    // weight or -offset[j]. 32*(6*128+32) < 32704 bounds both cases.
    constexpr int radius=32*(6*128+32);
    static_assert(32832-radius>=0 && 32832+radius<=65535);
#endif
    auto a=curr,b=prev;
    int channel=-1;
    for(int t=0;t<sites;t++){
#ifdef SC32
        const int u=mask[pos][0][t],v=mask[pos][1][t],w=mask[pos][2][t];
        const auto& x=field[t<320?t:t-64];
        const int first=t<256?1:0;
        assert(u<=(255>>first) && v<=(127>>first) && w<=(63>>first));
        assert(std::abs(int(base[pos][t]))<=254);
#else
        const auto& w=weights[pos];
        assert(w[6][t]>=-32 && w[6][t]<32);
        int norm=0;
        for(int j=0;j<7;j++)norm+=std::abs(int(w[j][t]));
        peakNorm=std::max(peakNorm,norm);
#endif
        if(t==0||t==256||t==320) {
            std::fill_n(b,N,0);
            ++channel;
        }
        int minStep=256,maxStep=-256,maxValue=0;
#ifdef SC32
        int lowByte=256,highByte=-256;
#endif
        for(int s=0;s<N;s++){
#ifdef SC32
            const int value=x[s];
            const int local=base[pos][t]+(first?
                value-((value>>1)&u)-((value>>2)&v)+((value>>3)&w):
                -(value&u)+((value>>1)&v)+((value>>2)&w));
            lowByte=std::min(lowByte,local);
            highByte=std::max(highByte,local);
            const int dc=local+adjust[pos][light[s]][channel];
#else
            int dot=64;
            for(int j=0;j<7;j++)dot+=z[j][s]*int(w[j][t]);
            // Explicit floor division, including negative values.
            const int dc=int(base[pos][t]) + ((dot+32768)>>7)-256 + adjust[pos][light[s]][channel];
#endif
            a[s]=dc;
            const int diff=dc-b[s];
            minStep=std::min(minStep,diff);
            maxStep=std::max(maxStep,diff);
            maxValue=std::max(maxValue,std::abs(dc));
        }
#ifdef SC32
        assert(lowByte>=-128 && highByte<=127);
#endif
        // The sampled locations cover all channels. These 64 signed
        // coefficients are recoverable from the same byte positions.
        if(t%6==2)for(int s=0;s<N;s++)
            signature[s]=(signature[s]^std::uint16_t(a[s]))*1099511628211ULL;
        assert(minStep>=-127 && maxStep<=127 && maxValue<=1023);
        low=std::min(low,minStep);
        high=std::max(high,maxStep);
        maxDct=std::max(maxDct,maxValue);
        for(const auto& row:refs[pos])assert(symbol(a[row.seed]-b[row.seed])==row.scan[t]);
        std::swap(a,b);
    }
    keys.insert(keys.end(),signature,signature+N);
}
}

int main(){
#ifdef _WIN32
    _setmode(_fileno(stdin),_O_BINARY);
#endif
    readInputs();
    for(int i=0;i<256;i++)assert(lut[i]<64);
    keys.reserve(poses*N);
    for(int p=0;p<2;p++){
        features(p);
#ifdef SC32
        for(int k=p;k<16;k+=2) {
            project(k);
            for(int i=p;i<poses;i+=2)
                if(4*(i/240)+2*((i>>3)&1)+(i&1)==k)check(i);
        }
#else
        for(int i=p;i<poses;i+=2)check(i);
#endif
    }
    assert(keys.size()==poses*N);
    std::sort(keys.begin(),keys.end());
    assert(std::adjacent_find(keys.begin(),keys.end())==keys.end());
    printf("%zu %d %d %d %d\n",keys.size(),low,high,peakNorm,maxDct);
}
