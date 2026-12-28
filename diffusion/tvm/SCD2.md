# SCD2 exporter contract

Use the SCD1 dimensions, layer order, shuffle order and seed layout from
[README](README.md). Magic `SCD2`, little-endian uint32 byte length, UTF-8
JSON header, seven contiguous payloads in header order. Replace `a` with
`p` (T−1 integers in 1..63). No time table or extra zero point.
Example D header entry

```json
{"name":"L2","shift":8,"words":true,"route":1,"narrow":{"anchor":5,"units":[4,4,4,4]}}
```

The example shows four units for a four-row layer. Supply one per output
row in natural order. All four D layers have words. Routes for L1, MID,
L2 and L3 respectively are 5,3,1,2. A null route uses one expert per step.
Trait indices 0..5 address groups [16,12,8,5,8,2], with coat*4+breed
for group 0. Breed = seed >> 62. The decoder uses SCD1 headers and payloads
including independent optional place flags for UP1 and UP2.

## Decoder padding and positions

Each SCD2 decoder layer may independently include `"edge":"repeat"`.
Omitting the field keeps zero padding. Omit it on all four D layers.
No payload bytes are added. The following entries are the tested mix.

```json
[
  {"name":"UP1","words":false,"shift":8,"edge":"repeat","place":true},
  {"name":"UP2","words":false,"shift":8,"edge":"repeat","place":false},
  {"name":"RGB","words":false,"shift":8,"edge":"repeat"}
]
```

For q = floor(inputs / shift), the first four groups of q channels
read left, right, up and down respectively. All remaining channels
read the current site. A shift of 0 sets q to 0. With repeat enabled,
an out-of-bounds read takes that channel at the current site of the
layer's **input** grid. In-bounds reads are unchanged. This occurs
before the matrix and pixel shuffle. Values still lie in 0..63, so
the same certificate applies.

For the example above, after each layer's k and w arrays, write signed
little-endian int16 biases shaped [4A,64], [4B,1] and [48,1] respectively.
UP1 sites are row-major on the 8×8 input. If enabled separately on UP2,
place uses [4B,256] on the 16×16 input. RGB always has one bias per row.
The wider A=96, B=48 decoder uses matrices [384,64], [192,96], [48,48]
at C=64, in the same natural row order as the smaller decoder. The
compiler handles splitting UP1 into two 192-row programs internally.

## D payloads

Each D payload, last index fastest, has

1. k uint8[rows], shared by all steps and experts.
2. w int8[T,expertCount,rows,inputs], in local trait order.
3. b signed int16 LE[T,rows,sites], raw position bias, **without** -32*s.
4. word signed int16 LE[51,rows,sites], shared by all steps.
5. Only for L3, s signed int8[T,C], in accumulator units.

Sites are 64,16,64,64. Store full signed words in the file. TVM packing
is lossless and happens only after reading.

## Exact training constraint

Use anchor group 5 (style has only two full-width columns). For every row
choose a positive integer unit u ≤ 256, shared over all its sites and all
non-anchor groups. For each site and non-anchor group g, let m_g be its
minimum word value there. Every (word−m_g) must be divisible by u, and

```
sum_g ((max_g - m_g) / u) <= 255
```

at **each site**. Anchor values need no rounding beyond integer export.
One way to quantize is to subtract each group minimum, divide by u,
round to nearest integer, then multiply by u and add the minimum back.
Increase u if the sum of rounded maxima exceeds 255 anywhere in the row.
Recheck int16 storage and the lane certificate after rounding. Keep the
same unit and accumulator scale for all expert matrices in that row.
The compiler does no rounding. Narrow rows must be even in count and ≤248.

For every matrix, row and site, start with b−32*s (s=0 outside L3).
Add all six word minima for the lower bound and maxima for the upper.
Add 63 times the sum of negative weights including negative s to the lower,
and 63 times the sum of positive weights including positive s to the upper.
Require lower ≥ −32768 and upper ≤ 32767. All word choices and the
unshifted skip are bounded independently, including the routing trait.

## Sampling and storage

The scalar reader is the same file for both versions. In Node use
`const {readModel,infer}=require('./diffusion/tvm/infer.js')`. In a
classic browser script use `SCD2.readModel(bytes)` and
`await SCD2.infer(model,traits,seedBigInt)`. The six traits are the
public inputs. A seventh can override the default breed for diagnostics.
The result contains 128 × 128 × 3 row-major RGB bytes.

The sampler uses exactly one SCD1 draw at draw index 0. For each of T
steps the selected D matrices compute a clean x0. Between steps the
next latent is `(p[t]*x + (64-p[t])*x0 + 32) >> 6`. The last x0 passes
to the unconditioned decoder. SCD2 never draws fresh noise. L3 uses the
unshifted latent for its skip even if the learned matrix shifts that channel.

Call `plan(model)` in [compiler.cjs](compiler.cjs) and
`await calibrate(model,planResult)` from [test.cjs](test.cjs) as in SCD1.
Before using any actual model run [test-flow.cjs](test-flow.cjs) on its
binary to check every expert and the eight-job reserve. The compact
probe preserves all page dictionary keys, replacing inactive payloads
with sentinels. `--full` also runs the first request with every page.

The compiler lowers each expert to a signed dot-product program. It
selects the smaller of two output group sizes by actual instruction
cells. Coefficient factoring uses exact addition/subtraction on disjoint
input sets. One common program per layer handles the bias, shift and
clamp over the union of all certified expert ranges. MID dots are
already in shuffled order. The position stream contains
`32768 + b - 32*s + sum(minima)`; the full-width anchor and five
compressed groups provide the differences from those minima.
The independent bounds keep all packed bias additions unsigned even
when s is negative. The compiler only calls executable pages from the
immutable model.

Two rows share a 256-bit register for the five byte-delta tables.
Four registers fit in a cell if the top bit of the last can be cleared
by an exact transfer between groups. Otherwise the compiler uses three.
For T ≥ 3 the first pass retains the five-group sum as packed bytes
in the job grid, saving further column lookups. Each later step still
uses its own position and skip. No equality between experts is assumed.
The implementation limits matrix input width to 240 and one expert
program to a 62,000-byte BOC. It rejects an unsafe phase or oversized
page. Recalibrate whenever weights, shapes or compilation change.

## Reproduction

Run from the project root using Node 22.

```sh
node diffusion/tvm/test-flow-reference.cjs
node diffusion/tvm/test-flow-edge.cjs
node diffusion/tvm/test-decoder.cjs
node diffusion/tvm/test-flow.cjs
node diffusion/tvm/test-flow.cjs --full --quick d35
node diffusion/tvm/test-storage.cjs
node diffusion/tvm/test-flow.cjs path/to/trained.bin
```

`test-flow.cjs` accepts preset names d20, d25, d30, d35, h128 or a
binary path. No arguments runs all five presets. Full preset sweeps
update [flow-report.json](flow-report.json). `--quick` checks three
requests and skips writing. `--inline` tests the larger per-expert
clamp implementation. `--unshared` reproduces the older per-phase
RGB reads. [test-storage.cjs](test-storage.cjs) writes
the dictionary comparison to [flow-storage.json](flow-storage.json).

[test-decoder.cjs](test-decoder.cjs) runs the four UP1-only position
fixtures with repeat padding, a matched zero-padding control, and a
control without sharing RGB reads. It writes [decoder-report.json](decoder-report.json).
Use `--quick` for three requests per fixture without updating the file.
Optional preset names are a64d35, a64d50, a96d35 and a96d50.

The [fixture generator](flow-random.cjs) exports `generate(options)`
returning a Buffer. Options include C, H1, H2, U, V, A, B, T, p, shift,
routes (array of four trait indices or nulls), place, edge, seed, anchor, unit,
density and decoderDensity. Use a scalar D density or an object keyed
by L1, MID, L2, L3. The generator samples each matrix independently and
uses one k=5 for the D rows. The default word unit is 4. A non-anchor
group ranges from −24 to 24 units at most, so the five ranges sum to
at most 240 units. The same reader and lane certificate run on every
fixture and trained model. Use `place:['UP1']` for UP1-only positions.
The default fixture still enables both position tables. Use `edge:'repeat'`
for all three decoder layers or an array of names such as `edge:['RGB']`
for a subset. Without the option the fixture uses zero padding.

## Worked quantization example

For a row with u=4, at a given site suppose the five non-anchor groups
have signed ranges 180, 240, 160, 240 and 200. If every value in each
group differs from its group minimum by a multiple of four, the largest
possible packed sum is 45+60+40+60+50 = 255. The minima themselves can
have any integer residue and may differ between sites. Another group range
of four more units in the original accumulator would overflow a byte.

To pick a unit cheaply, start with the ceiling of the largest sum of five
ranges over the row's sites divided by 255, at least 1. Quantize and test
all sites. Increase u until the rounded peaks fit or reject the row if
u exceeds 256. Use the same tie rule during training and export. The
binary reader checks only the exact resulting integers. For best cell
packing it helps if each individual rounded group range is ≤127. Larger
ranges are legal when the sum fits and can require a three-register cell.
