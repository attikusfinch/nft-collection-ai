// JPEG AC trellis. A state stores the best predecessor of a non-zero
// coefficient at index i, including the ZRLs and its run/size symbol.
// Optimize the improvement over the all-zero reconstruction, in squared
// DCT units minus lambda per emitted bit. DC is produced by the TVM.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#endif
#ifdef NDEBUG
#error This tool requires assertions
#endif

namespace {
template<class T> void read(T& x) {
    const auto n = std::fread(&x, 1, sizeof(x), stdin);
    assert(n == sizeof(x));
}
using Byte = std::uint8_t;
Byte lengths[256];

void block() {
    float lambda, weights[64], target[64];
    read(lambda);
    read(weights);
    read(target);
    int prev[64]{}, coeff[64]{};
    double score[64]{};
    double best = -lambda * lengths[0];  // EOB for a zero block
    int last = 0;
    for (int i = 1; i < 64; ++i) {
        const double x = std::abs(target[i]), scale = weights[i];
        const int n = std::min(1023, int(x + 0.5));
        score[i] = -1e30;
        if (!n) continue;
        int bits = 0;
        for (int t = n; t; t >>= 1) ++bits;
        // Within a magnitude category the nearest value is optimal.
        for (int b = bits; b > 0; --b) {
            const int v = std::min(n, (1 << b) - 1);
            double gain = scale * v * (2*x - v) - lambda*b;
            // A change in symbol length can save at most 15 bits.
            if (gain + 15*lambda < scale*n*(2*x-n) - lambda*bits) break;
            int key = b;
            for (int j = i-1; j >= 0; --j) {
                const double trial = score[j] + gain - lambda*lengths[key];
                if (trial > score[i]) {
                    score[i] = trial;
                    prev[i] = j;
                    coeff[i] = target[i] < 0 ? -v : v;
                }
                key += 16;
                if (key >= 256) {
                    key = b;
                    gain -= lambda*lengths[240];
                }
            }
        }
        const double total = score[i] - (i == 63 ? 0 : lambda*lengths[0]);
        if (total > best) { best = total; last = i; }
    }
    std::int16_t out[64]{};
    while (last) {
        out[last] = std::int16_t(coeff[last]);
        last = prev[last];
    }
    assert(std::fwrite(out, 1, sizeof(out), stdout) == sizeof(out));
}
}

int main() {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    int rows;
    read(rows);
    read(lengths);
    for (int i = 0; i < rows; ++i) block();
    assert(std::getchar() == EOF);
}
