# SCD1 local TVM measurements

For the newer deterministic flow and routed experts see the
[SCD2 gas and storage report](FLOW.md).

## C64 follow-up

**Start with .30 and both position tables** if the image benefits from
them. This configuration uses 23.79M getter gas. At .35 both configurations
slightly exceed 25M before collection overhead. None of these measurements
predicts visual quality.

C=64, H1=H2=96, U=V=24, A=64, B=32, T=4, a=[16,32,48], shift divisor 8.
Words on L1 and MID, time on all D layers. The baseline uses the original
runtime with just the shared position-literal extension for place-on rows.
Within each row the two runs use identical random SCD1 bytes. All numbers
below are local measurements except padding and the eight-job projection.

| Density | UP1/UP2 place | Before gas | After gas | Saved | Segments before → after | Peak | Padded peak |
|---|---|---:|---:|---:|---:|---:|---:|
| .30 | off | 25,324,672 | 23,567,113 | 6.94% | 50 → 32 | 902,046 | 921,046 |
| .30 | on | 25,559,588 | 23,791,230 | 6.92% | 50 → 34 | 852,472 | 871,472 |
| .35 | off | 26,827,318 | 25,114,072 | 6.39% | 50 → 35 | 845,257 | 864,257 |
| .35 | on | 27,060,016 | 25,307,414 | 6.48% | 50 → 35 | 845,482 | 864,482 |

| Density | Place | Pages | Upload bytes | Fixed cells | Job bound | Eight-job bound |
|---|---|---:|---:|---:|---:|---:|
| .30 | off | 48 | 1,141,540 | 10,534 | 1,013 | 18,638 |
| .30 | on | 54 | 1,236,860 | 11,473 | 1,013 | 19,577 |
| .35 | off | 48 | 1,149,823 | 10,590 | 1,013 | 18,694 |
| .35 | on | 54 | 1,245,319 | 11,537 | 1,013 | 19,641 |

### Cost by operation

Millions of gas in single-phase probes **before joining segments**. These
include more serialization and cold reads than the totals above. The first
three L3 rounds feed re-noise in registers, so their cost is joint. The
final L3 sends clean x0 to the decoder.

| Density | Place | Noise | L1 | MID | L2 | L3 with re-noise | Final L3 | UP1 | UP2 | RGB+WebP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| .30 | off | .178 | 3.576 | 1.121 | 4.282 | 3.216 | .903 | 1.826 | 3.804 | 5.300 |
| .30 | on | .178 | 3.576 | 1.121 | 4.284 | 3.217 | .903 | 1.872 | 3.902 | 5.299 |
| .35 | off | .178 | 3.771 | 1.188 | 4.599 | 3.458 | .984 | 1.966 | 4.117 | 5.446 |
| .35 | on | .178 | 3.771 | 1.189 | 4.601 | 3.460 | .984 | 2.022 | 4.229 | 5.445 |

### What changed

- Each 256-row UP1 still has two shared kernels and UP2 has one. Position
  literals occupy two extra UP1 pages and four UP2 pages. Fetching and
  consuming the separate streams costs 0.19–0.22M per image including
  scheduling effects. The decoder remains independent of traits, time and seed.
- The SHA-256 input, digest and noise distribution are unchanged. A
  register loop folds nibbles and uses a wide multiply by 257 to sum byte
  pairs. A 64-channel re-noise microprobe used 42,498 gas versus 68,623
  for the original helper. No alternate distribution was needed.
- The first round caches each request-dependent bias before time is added.
  The compiler selects stack layouts, chunk sizes and exact common
  subexpressions per matrix. For .35 with place, these changes together
  with faster noise measured 25,833,688 gas. RGB+WebP improved only modestly,
  from 5,486,512 to 5,444,920 in the final grouped run.
- Passing L3 output directly to re-noise and scheduling across layers
  brought the same case to 25,571,716 gas. If shifted inputs still need a
  neighbor's old x, the compiler uses a separate draw after all L3 phases.
  H1 survives across calls in packed form. Each MID and L2 reads the
  stored H1 without writing another copy.
- Finally, for L2 and L3, precomputing the request-independent position
  and time sums in the same page per phase brought it to 25,307,414 gas.
  The four step choices share the matrix. The extra literals trade storage
  for avoiding a second runtime stream of additions.

### Verification

`node diffusion/tvm/test.cjs --report` compares the original and optimized
grouped runs on the first request. The optimized run also checks two
additional seeds and requests, including a breed override. All main runs
compare WebP bytes to the scalar JS result. Each unmerged D phase is checked
at the stored output, including the blended latent when L3 feeds re-noise.
The .35 place-on first request also passed `--quick --full`, with exactly
the same trace and output using the complete page dictionary.

In [report.json](report.json), the c64 entries record the measured
baseline, optimized segment gas and cuts, hashes, direct operation probes
(`unmerged`) and grouped gas (`parts`). A slash joins layer names when
one getter executes multiple layers. Peak and padding use the same rules
as below. The bound covers inference state only. Trained parameters and
eight simultaneous orders in a collection have not been tested.

---

## Earlier C32 and C48 baseline

These are historical results from the initial runtime. Use
`node diffusion/tvm/test.cjs --legacy --report` to reproduce them.

**Training candidate** — keep C=48 and the 64/32 decoder, use H1=H2=96,
U=V=24, four steps and words on L1 and MID. Density .30 measured 23.26M,
leaving 1.74M before the approximate 25M target. Compare image quality
against small with all four word tables at 21.71M. No trained images were
evaluated here.

## Measured gas

Random certified fixtures, shift divisor 8, time on all D layers, T=4,
a=[16,32,48]. Small and large use density .35. The hybrid uses .30.
Each cell below is millions of gas summed over the entire image. D columns
include all four steps. Re-noise includes all three additional SHA-256 draws.

| Model | Words | Noise | L1 | MID | L2 | L3 | Re-noise | UP1 | UP2 | RGB+WebP | Total |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Small | L1,MID | .121 | 3.272 | 1.329 | 4.626 | 1.872 | .550 | .946 | 2.500 | 5.177 | **20.393** |
| Small | all D | .121 | 3.275 | 1.330 | 5.547 | 2.260 | .550 | .946 | 2.500 | 5.178 | **21.707** |
| Large | L1,MID | .176 | 4.950 | 1.957 | 7.470 | 3.207 | .792 | 1.638 | 3.970 | 5.483 | **29.643** |
| Large | all D | .176 | 4.950 | 1.957 | 8.663 | 3.805 | .792 | 1.638 | 3.969 | 5.486 | **31.435** |
| Hybrid | L1,MID | .176 | 3.639 | 1.268 | 4.316 | 2.568 | .792 | 1.522 | 3.658 | 5.323 | **23.261** |

| Model | Words | Segments | Peak | Padded peak | Pages | Upload bytes | Fixed cells | Job bound | Eight-job bound |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Small | L1,MID | 38 | 819,607 | 838,607 | 49 | 1,061,505 | 9,785 | 949 | 17,377 |
| Small | all D | 38 | 820,482 | 839,482 | 89 | 2,020,289 | 18,679 | 949 | 26,271 |
| Large | L1,MID | 52 | 819,866 | 838,866 | 65 | 1,436,672 | 13,230 | 1,013 | 21,334 |
| Large | all D | 56 | 819,691 | 838,691 | 117 | 2,752,460 | 25,342 | 1,013 | 33,446 |
| Hybrid | L1,MID | 44 | 761,889 | 780,889 | 50 | 1,085,024 | 9,984 | 1,013 | 18,088 |

Small = C32 H96/96 U24 V24 A44 B24. Large = C48 H128/128 U32 V32
A64 B32. Hybrid = C48 H96/96 U24 V24 A64 B32.

Two additional **single-request measurements** with words on L1 and MID

- Hybrid .35 T4 used 24,564,175 gas in 44 segments, peak 819,616.
- Large .35 T3 used 24,977,705 gas in 43 segments, peak 819,866.

## Interpretation

- L2 dominates D. Its matrix mixes H1+V inputs into H2 over four phases
  per step. MID runs once per step. The small and hybrid L2 matrices cost
  exactly the same at .35. Increasing latent and decoder width independently
  is viable. Hybrid .30 saved 1.30M over .35. Coefficient magnitudes and
  opportunities for factoring also change with density.
- Adding words on L2 and L3 costs 1.31M small or 1.79M large and roughly
  doubles storage. The step loop reuses the weights, but reads the chosen
  columns again. Position and time remain available with words disabled.
- A=64 means 256 UP1 rows. Two 128-row tuples avoid the 255-element
  ceiling. Groups of 16 completed outputs keep the input stack shallower.
  Short stack addresses are cheaper. Deep addresses and live temporaries
  limit factoring, especially as H1+V and H2+C grow.
- Shifts have no learned weights but incur reads, masks and shifts. The
  isolated L2 gather test measured 38,944 / 65,604 / 82,052 / 97,916 gas
  per four small phases at divisors 0 / 16 / 8 / 4. Large measured
  49,528 / 81,776 / 103,356 / 122,728. Keep shifts if they improve detail.
- Reusing a program within a segment reduces repeated cell-load cost.
  Grouping small L1+MID reduced the measured total from 21.039M to 20.393M.
  The scheduler uses measured single phases, keeps layer boundaries for
  attribution and validates grouped execution. Further cross-layer grouping
  could reduce transaction count. The coupled RGB projection and WebP
  writer together cost over 5M even for small. Preserve the 28-factor
  structure when quantizing the 48 rows.

## Scope of evidence

[Raw traces](report.json) include cuts, first-request gas, per-request totals
and final cell hashes. Each main fixture matched all 49,200 WebP bytes for
three requests and seeds, including both uint64 endpoints and an explicit
breed override. Every packed noise and D phase was compared too. Totals
above use the first request. The largest observed difference was 3,000 gas.
Peak is the maximum over tested segments and requests. The compact probe
retains every dictionary key and omits payloads for inactive layers. The
small first request also matched the full dictionary in bytes and gas.

These are local TVM getter measurements including job serialization.
The getter enforces 1M gas. Padding adds the Fusion allowances of 299k
first, 19k intermediate and 52k last, with a 930k padded scheduling limit.
Padding estimates future overhead. Real weights, all prompts and actual
transactions still require calibration and verification.

Upload size sums individual serialized upload-body BOCs, excluding wallet
envelopes and deployment. The largest measured body was 58,982 bytes.
Fixed cells count the complete model dictionary and compiled getter.
Job bounds count every subtree occurrence at the largest saved continuation,
even if duplicated. Eight-job bounds add eight such jobs without sharing.
They exclude collection-specific code, indices, metadata and order wrappers.
Eight concurrent collection transactions were not simulated.
