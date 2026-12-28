# SCD3 fine latent in local TVM

**H192/U48 at .20** and **H160/U40 at .30** both fit eight jobs with over 11,000 cells left and an estimated price near 4 TON. Image quality needs trained weights.

## Measurements

[Fixture results](fine-report.json) use C128, H1=H2=H, U=V, T4, p=[48,43,32], A96/B48, decoder densities .40/.38/.50, divisor 8, repeat edges, constant decoder biases, words on every D layer and 2/5/12/8 experts. RGB density applies to the 28 source filters expanded to 48 rows. The [format](SCD3.md) unfolds the 8×8×128 latent exactly once into 16×16×32.

Parts and total are millions of TVM gas for seed 2⁶⁴−1 and traits [3,11,7,4,7,1]. Peak and padded peak are individual gas units across 13 profiles. Padding adds 299k to the first segment, 19k internally and 52k to the last. The schedule rejects peaks above 930k padded.

| H/U | D | noise | L1 | MID | L2 | L3 | Euler | unfold | UP1 | UP2 | RGB+WebP | Total | Seg | Peak | Padded | Fixed | Job | Eight | Free | TON est. |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 160/40 | .20 | 0.33 | 6.85 | 2.00 | 9.03 | 10.03 | 1.02 | 0.16 | 2.12 | 7.90 | 6.62 | 46.07 | 78 | 842952 | 894952 | 36795 | 1205 | 46435 | 19101 | 3.50 |
| 160/40 | .30 | 0.33 | 8.44 | 2.48 | 11.17 | 12.07 | 1.02 | 0.16 | 2.12 | 7.90 | 6.62 | 52.31 | 84 | 842952 | 894952 | 43841 | 1205 | 53481 | 12055 | 3.96 |
| 192/48 | .20 | 0.33 | 8.28 | 2.64 | 11.97 | 10.64 | 1.02 | 0.16 | 2.12 | 7.90 | 6.62 | 51.69 | 84 | 842952 | 894952 | 44598 | 1205 | 54238 | 11298 | 3.90 |
| 192/48 | .30 | 0.33 | 10.04 | 3.28 | 16.60 | 13.19 | 1.02 | 0.16 | 2.12 | 7.90 | 6.63 | 61.27 | 100 | 882569 | 901569 | 54451 | 1205 | 64091 | 1445 | 4.61 |
| 224/56 | .20 | 0.33 | 9.61 | 3.99 | 17.39 | 11.25 | 1.03 | 0.16 | 2.13 | 7.91 | 6.63 | 60.42 | 104 | 842878 | 894878 | 54580 | 1333 | 65244 | 292 | 4.55 |
| 224/56 | .30 | 0.33 | 11.67 | 4.72 | 21.12 | 14.28 | 1.03 | 0.16 | 2.13 | 7.91 | 6.63 | 69.98 | 109 | 876319 | 895319 | 65647 | 1333 | 76311 | -10775 | 5.25 |

Fixed counts the compiled probe and full model dictionary. Job includes every cell occurrence of the largest serialized checkpoint. Eight = fixed + 8 × job. Free is relative to 65,536, before collection code and records. Allowing another 4,000 cells, H192/.30 is short 2,555 and H224/.20 is short 3,708. Both fit five jobs under that allowance. H224/.30 exceeds the hard limit by 10,775 for eight and by 111 even with zero jobs.

**Price is estimated.** At .0667 TON/Mgas the [quote](test-fine.cjs) uses the sum of segment maxima, 24k per segment plus 36k on the last, one 100-gas minimum per segment, 5% slack, 385k setup and settlement, 0.05 TON for the item and snapshot forwarding allowances. Round up to .01 TON. All estimates are below 6 TON. H224/.30 exceeds the current 5 TON cap. No collection transactions or trained SCD3 weights were tested.

## What saved gas or space

* With [normal SCD2 tuning before SCD3 optimizations](fine-initial.json), H192/.20 used 54.79M. It now uses 51.69M, saving 3.10M. The compiler keeps smaller MID and L2 matrices whole. Forcing H192/.30 to run without splitting L2 ran out of gas in a trial. Wider layers split by input column, add the bias and skip once and normalize only after both halves. A subtotal stays on the stack inside a segment and uses job slot 33 across a boundary. Setting all remaining inputs to zero proves the same lane bounds.
* Keeping only live interior decoder rows cuts peak job cells from 1,397 to 1,205 at H160/H192. The outer phases still supply shifted interior lanes. Direction-indexed UP2 input saves 57,356 gas at H192/.20 and costs 14,272 extra in UP1. A trial loading bias columns as data cost more than literals.
* [Separate architecture trials](fine-alternatives-quick.json) used three requests per variant. Routing L2 on trait 2 instead of trait 1 (zero-based) changes 12 experts to 8. H192/.30 then uses 58,304 cells for eight (5,787 saved), H224/.20 uses 59,542 (5,702 saved). With 2 L2 experts on trait 5, H224/.30 uses 57,179 (19,132 saved). This changes the trained router. It barely changes arithmetic. At H192/.20, A80/B40 saves 2.67M and 8 segments. Changing all shift divisors to 16 saves 0.445M. These variants are opt-in fixtures only.

## Reproduction

Run in this directory with Node 22. Set SCD_JOBS to limit parallel fixtures. The main sweep verifies each individual D phase and Euler update, then compares grouped results with scalar JS through the entire WebP byte stream, covering every expert in every step. Unused dictionary leaves are placeholders in gas probes. Storage uses the complete dictionary. For H160/.30 the primary request also matched with all pages loaded in every segment, including identical gas per segment (`--full h160d30`).

```sh
node test-fine-reference.cjs --legacy
node --v8-pool-size=1 test-fine.cjs
node test-fine.cjs --table
node --v8-pool-size=1 test-fine.cjs --alternatives --quick
node --v8-pool-size=1 test-fine.cjs --baseline
```

The [first preliminary sweep](fine-baseline.json) used `--legacy-kernels`, which also disabled earlier SCD2 decoder tuning. Recalibrate on exported weights with `node test-flow.cjs <model.bin>`.
