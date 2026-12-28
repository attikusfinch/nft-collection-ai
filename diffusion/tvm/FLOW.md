# SCD2 deterministic flow in local TVM

## Repeat padding and UP1-only position biases

These [decoder traces](decoder-report.json) use C=64, H1=H2=160,
U=V=40, D density .30, T=4, p=[48,43,32], and shift divisor 8.
All 108 experts and all four word banks are enabled. UP1 has 64 bias
sites per row. UP2 and RGB each have one. Density below is the sampling
probability for the decoder's independent filters, including the 28
factors expanded to 48 RGB rows.

The primary request uses traits [3,11,7,4,7,1] and seed 2^64−1. For
each shape, changing only the padding flags gives the zero control.
Disabling shared RGB reads on the repeat model gives the savings control.
Both use the exact same cuts as the primary run. Units are gas unless
marked M. Each control also checks the entire WebP against the scalar JS.

| A/B | Density | UP1 M | UP2 M | RGB+WebP M | Total M | Zero M | Repeat cost | RGB saved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 64/32 | .35 | 2.034 | 3.980 | 5.311 | 36.775 | 36.719 | 55,844 | 156,296 |
| 64/32 | .50 | 2.401 | 4.703 | 5.753 | 38.307 | 38.251 | 55,769 | 156,296 |
| 96/48 | .35 | 3.020 | 7.624 | 5.986 | 42.081 | 42.009 | 71,866 | 155,552 |
| 96/48 | .50 | 3.563 | 9.137 | 6.608 | 44.758 | 44.686 | 71,866 | 155,552 |

Noise, D and Euler together cost 25,450,306 on the primary request in
every case. L2 alone used 11,167,701. The wider UP2 accounts for most
of the added gas. At .35 it adds 3.64M of the 5.31M increase. Both
64/32 configurations fit 40M. Choose 96/48 only if the quality gain
warrants exceeding that target.

| A/B | Density | Max total M | Segments | Peak | Padded peak | Fixed | Job | Eight jobs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 64/32 | .35 | 36.904 | 58 | 828,369 | 847,369 | 36,102 | 1,041 | 44,430 |
| 64/32 | .50 | 38.436 | 59 | 872,503 | 891,503 | 36,179 | 1,041 | 44,507 |
| 96/48 | .35 | 42.210 | 68 | 828,369 | 847,369 | 36,535 | 1,397 | 47,711 |
| 96/48 | .50 | 44.887 | 68 | 891,604 | 910,604 | 36,655 | 1,397 | 47,831 |

Maxima cover 13 requests per repeat fixture, including every expert
at every step. All 52 full WebP comparisons passed, plus eight matched
controls. Peak is measured local TVM gas. Padding estimates additional
transaction overhead of 299,000 first, 19,000 internal and 52,000 last.
The eight-job projection adds eight copies of the largest serialized job
to the measured model dictionary and getter code. Even the widest .50
fixture leaves 13,705 cells after the 4,000-cell collection reserve.
No live collection transactions or concurrent orders were tested.

The compiler handles repeat padding inside the existing boundary
branches. A 4×4 packed plane can contain both border and interior
pixels. Shift the valid neighbor lanes as usual and OR in the current
channel masked to the missing row or column. Interior phases need no
extra reads. This needs no extra activation planes or model pages.
For UP2 and RGB the usual direction-indexed storage lets the boundary
path read just the current direction group. UP1 reads the original
latent chain directly.

The SCD2 RGB implementation now looks up eight parent cells once per
stripe, down from 24 lookups across eight phases. It reuses the eight
current phase references for left and right reads. The scalar and TVM
outputs matched with and without sharing. The fallback for shapes that
use plain chains retains individual gathers. Reproduce the comparison
with `node diffusion/tvm/test-decoder.cjs`. These local TVM runs use
synthetic weights. Actual model exports need their own calibration.

## Earlier D density sweep

This section records the original zero-padding, two-position-table
fixtures before sharing RGB reads. The [original traces](flow-report.json)
remain available. To reproduce the earlier RGB implementation run
`node diffusion/tvm/test-flow.cjs --unshared`.

**Keep the four steps and all 108 experts.** The 160-channel fixture
with .35 D density fits the requested budgets. Across 13 requests its
largest measured total was 39.179M gas. Its projected eight-job state
uses 47,686 cells, leaving 17,850 cells before collection overhead.
After reserving 4,000 that leaves 13,850. For more gas headroom, try .30
first and compare trained results. Reducing the number of L2 routes
would shrink storage but still run one L2 matrix per step.

[Export contract and rounding](SCD2.md) · [Raw traces](flow-report.json) ·
[Storage comparison](flow-storage.json)

### Measured gas

C=64, A=64, B=32, T=4, p=[48,43,32], shift divisor 8. H denotes both
hidden widths. U=V=40 for H160 and 32 for H128. Density is the probability
of a live D tap. Decoder density is .35 on independent filters, including
the 28 RGB factors. Both upsampling layers have position biases. Every
D layer has 51 spatial word columns. The random matrices are independent.

Each part below is millions of gas over a complete image on the first
request. The columns use the grouped TVM trace and include state I/O.
Noise runs once, L1 through L3 run four times, Euler runs three times.

| H | Density | noise | L1 | MID | L2 | L3 | Euler | UP1 | UP2 | RGB+WebP | Total |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 160 | .20 | 0.171 | 5.040 | 1.997 | 9.036 | 4.359 | 0.532 | 2.023 | 4.097 | 5.444 | 32.699 |
| 160 | .25 | 0.171 | 5.429 | 2.259 | 10.189 | 4.801 | 0.532 | 2.023 | 4.096 | 5.445 | 34.945 |
| 160 | .30 | 0.171 | 5.823 | 2.483 | 11.168 | 5.273 | 0.532 | 2.023 | 4.096 | 5.445 | 37.015 |
| 160 | .35 | 0.171 | 6.153 | 2.674 | 12.244 | 5.816 | 0.532 | 2.023 | 4.096 | 5.445 | 39.154 |
| 128 | .30 | 0.171 | 4.707 | 1.761 | 7.947 | 4.771 | 0.532 | 2.023 | 4.096 | 5.445 | 31.453 |

Maxima use all 13 grouped requests. Padding adds 299,000 gas to the
first segment, 19,000 internally and 52,000 to the last before taking
the maximum. These allowances estimate future transaction costs. The
local getter enforces a 1M limit and the tests require padded peak ≤930,000.

| H | Density | Total range (M) | Segments | Peak gas | Padded peak |
|---:|---:|---:|---:|---:|---:|
| 160 | .20 | 32.598–32.712 | 58 | 766,083 | 785,083 |
| 160 | .25 | 34.895–34.991 | 58 | 775,318 | 794,318 |
| 160 | .30 | 36.985–37.143 | 58 | 828,369 | 847,369 |
| 160 | .35 | 39.048–39.179 | 58 | 868,757 | 887,757 |
| 128 | .30 | 31.387–31.498 | 58 | 765,983 | 784,983 |

### Storage

Fixed cells are the measured union of the complete page dictionary and
compiled getter code. Job is the maximum serialized continuation, counting
every subtree occurrence even when the content repeats. The eight-job
bound is fixed + 8 × job. Free is the space left out of 65,536, before
the collection reserve. Bytes sum individually serialized model-upload
body BOCs without wallet envelopes or deployment.

| H | Density | Pages | Bytes | Fixed | Job | Eight jobs | Free |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 160 | .20 | 213 | 3,826,495 | 31,023 | 1,041 | 39,351 | 26,185 |
| 160 | .25 | 212 | 4,213,289 | 34,022 | 1,041 | 42,350 | 23,186 |
| 160 | .30 | 212 | 4,567,030 | 36,744 | 1,041 | 45,072 | 20,464 |
| 160 | .35 | 212 | 4,919,936 | 39,358 | 1,041 | 47,686 | 17,850 |
| 128 | .30 | 212 | 3,486,533 | 28,302 | 1,013 | 36,406 | 29,130 |

### Matrix experiment

Both alternatives are executable TVM programs. The inline version puts
the normalization instructions into each expert. The split version
keeps only sparse signed dot products per expert and uses one certified
normalization program per D layer. Identical k across experts makes this
possible. The table counts complete dictionary cells for each version.
The split layout was smallest among the tested programs.

| H | Density | Inline | Split | Saved |
|---:|---:|---:|---:|---:|
| 160 | .20 | 33,882 | 30,773 | 3,109 |
| 160 | .25 | 36,933 | 33,772 | 3,161 |
| 160 | .30 | 39,657 | 36,494 | 3,163 |
| 160 | .35 | 42,332 | 39,108 | 3,224 |
| 128 | .30 | 30,693 | 28,069 | 2,624 |

At H160 .35, the first request measured 38,932,536 gas inline and
39,153,769 split. Sharing the clamp saved 3,224 cells at a cost of
221,233 gas (0.57%). Recheck with `node diffusion/tvm/test-flow.cjs --quick --inline d35`.

At H160 .35, L2 alone uses 13,528 cells for 48 dot programs. All four
packed non-anchor word banks together take at most 10,626 cells, and
the anchors plus step positions account for another 3,589, summing
the per-layer counts before cross-layer deduplication. Use style as the
anchor. At each row and site, each of the other five groups must have
differences from its own minimum divisible by the row unit. The sum of
the five ranges divided by that same unit must be ≤255. The compiler
never rounds. The fixture uses u=4. Choose units from trained ranges.

### What was verified in the earlier sweep

Each shape ran 13 requests with different seeds, covering every routed
matrix at every step. No grouped segment crosses layers, so a segment
depends on at most one matrix selector. Every run compared the full
49,200-byte WebP with the JS scalar result. Tests also compared the
packed intermediate D outputs, initial noise and Euler blends. The .35
first request matched byte-for-byte and gas-for-gas with the full dictionary
instead of the compact active-page probe. Browser compatibility was
checked as a classic script in Node's isolated JS context.

Measurements are for synthetic weights using the repository's local
Sandbox snapshot. Different trained values change sparsity, factoring,
byte packing, program lengths and gas. Recalibrate on the actual export.
No trained quality evaluation, collection, wallet, network transaction
or eight-order concurrency simulation was performed. Reproduce using the
[commands in SCD2.md](SCD2.md#reproduction).
