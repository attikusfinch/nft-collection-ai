# SCD1: few-step latent diffusion executed by TVM

A rectified-flow model in the style of SD3 / FLUX with SDXL-Turbo sampling.
Everything a buyer sees grows out of noise. Sizes below are configuration,
not constants. Training may still change C, T, widths, densities and depths.

## Sampling

    x   = noise(seed, 0)                          8 x 8 x C, values 2..62
    for i in 0..T-1:
        x0 = D(x, step=i, request)                same weights on every step
        if i < T-1:
            x = (a[i]*x0 + (64-a[i])*noise(seed, i+1) + 32) >> 6
    rgb = decoder(x0)                             128 x 128 x 3

* `noise(seed, draw)[channel, site]`: one SHA-256 per channel and phase.
  `h = sha256(seed:u64 | draw:u8 | phase:u8 | channel:u8)`, 16 big-endian
  lanes of 16 bits, lane value = 2 + sum of its four nibbles (0..60).
  Phase and lane order follow the packing already used by `fusion/`
  (`laneOrder` undefined: site = row*4 + col of the coarse 4x4 lattice,
  least significant lane first, see `kernel.cjs: locations, pack`).
* `a` is a list of T-1 integers in 1..63 from the header.
* The request is six traits as in `fusion/` (sizes 4,12,8,5,8,2). Breed is an
  explicit seventh input 0..3 within the coat. It is derived from the seed.

## Rows

Every layer is the arithmetic of `fusion/infer.cjs: runLayer`:

    out = clamp((sum(w[j,i]*x[i]) + b) >> k[j], 0, levels)

with int8 weights, activations 0..63, a free channel shift with zero padding
and the certified 16-bit lane bound for every partial result.
`b` = `position[j, site] + sum(word tables) + time[step][j]`.

## D (denoiser), all at 8x8 except `mid`

    h1  = L1(shift(x))                            C -> H1
    m   = MID(shift(unshuffle(h1[:, :U])))        4x4, 4U -> 4V, then pixel shuffle to 8x8 x V
    h2  = L2(shift(concat(h1, m)))                H1+V -> H2
    x0  = L3(shift(concat(h2, x)))                H2+C -> C

Each layer declares whether it has word tables (with spatial sites) and time
biases (per row, no sites). The set of word columns is the same for all steps.

## Decoder: receives only x0, never the request, breed, seed or step

    UP1  8x8:   C -> 4A, pixel shuffle        constant bias per row
    UP2  16x16: A -> 4B, pixel shuffle        constant bias per row
    RGB  32x32: B -> 48 (the coupled 16+12 projection of `fusion/coupled.cjs`)

Typical sizes: C=32..48, H1=96, U=24, V=24, H2=96, A=44..64, B=24..32, T=4.
Weight density 0.3..0.5.

---

# SCD2 (current training target, supersedes the parts of SCD1 it mentions)

Reasons, all measured: one matrix shared by all steps cannot trust its input more
on late steps; fresh noise between steps destroyed the link between seed and kitten.

1. **Deterministic flow (Euler), one noise draw.**
   `x[0] = noise(seed, 0)`, then `x[i+1] = (p[i]*x[i] + (64-p[i])*x0[i] + 32) >> 6`.
   Header list `p` (T-1 integers 1..63) replaces `a`. No further SHA-256 draws.
2. **Input skip in L3.** Row j of L3 (channel j of C) adds `s[step][j] * (x[j] - 32)`
   before the shift by k[j], where x[j] is the unshifted latent at the same site.
   `s` is int8 per step and channel. The `-32*s` constant belongs to the bias.
   Its worst case over x = 0..63 and over steps enters the lane certificate.
3. **Experts.** Each D layer has its own matrix per step and per value of ONE trait:
   L1 by style (2), MID by view (5), L2 by headwear (12), L3 by world (8). A layer
   therefore stores T*n matrices with the same rows and inputs, and executes exactly
   one per step. `k` (exponents) is per row and matrix. Biases are stored in the
   accumulator units of the matrix that is used, so position bias, word tables and
   skip must be scaled consistently: export stores one common k[j] per row and layer
   for all matrices, chosen for the worst one. Header: `route` = trait index or null.
4. **Position bias per step**: `b[step, row, site]`, there is no separate time bias.
5. **Words on all four D layers** (51 columns: coat*4+breed 16, hat 12, world 8,
   view 5, neck 8, style 2), shared by all steps.
6. Decoder unchanged: UP1/UP2 with `place`, RGB coupled, no request, no step.

Target shape: C=64, H1=H2=160, U=V=40, A=64, B=32, T=4. Density of D about .25-.35
after pruning, possibly lower for some layers. Matrices of one layer share a common
part before pruning, but nothing may be assumed about equal coefficients.

---

# SCD3 (current model, `model/scd3.bin`)

SCD2 with a 16x16x32 latent folded to 8x8x128. See `tvm/SCD3.md` for the format.
C=128, H=192, U=V=48, A=96, B=48, T=4, density D .20/.22/.20/.22, decoder .40/.38/.50.

Frechet distance to the teacher drawings (DINOv2 features, 4096 samples, lower is better):

| | SCD2 | SCD3 |
|---|---:|---:|
| Codec alone | 17.5 | 10.6 |
| Large float prior | 22.9 | 19.2 |
| Exact on-chain model | 24.6 | 18.3 |

Training: `ae.py --fine 1` (aeF), `prior.py` (priorF, width 640), then `student.py`
three times: f1 (float), fL (integers and pruning), gA (polish).
