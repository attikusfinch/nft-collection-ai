# Studio Cats · final SCD2 model

[Model](../model/scd2.bin) · [Calibration and SHA-256](calibration.json) · [Interface](ABI.md) · [Demo](../demo/index.html)

Rebuild and retest the collection from the repository root with Node 22.

```sh
node diffusion/contract/test.cjs diffusion/model/scd2.bin
```

| [Local Sandbox mint](mint.json) | TON |
|---|---:|
| Attached / returned | 2.760000000 / 0.100000000 |
| Price / net including calculated inbound forwarding | **2.660000000 / 2.660073334** |
| Gas / other fees inside the price | 2.365379702 / 0.036093176 |
| Left on item / retained by collection | 0.047667198 / 0.210859924 |

Exactly 2.66 TON also works. The normal mint used 35,480,696 gas in
61 transactions (admission, 58 segments, item initialization and ACK).
[Deployment and 210 sealed pages](upload.json) cost 2.349293147 TON
including calculated sender forwarding. The annual reserve is 2.666501708 TON.

**Savings.** Measured on the earlier lean weights: the previous contract quoted 2.70 TON.
Reusing each serialized order cut [segment overhead](overhead.json) from
673,799 to 650,235 gas after subtracting the matching getter for each draw.
Most price savings came from reducing ordinary/final allowances from 34k/70k
to 24k/60k. The 5% gas buffer remains. Arithmetic and page selection are unchanged.

**Checks.** [Payment and administration](policy.json) covered price ceilings,
refunds, ownership, permissions, withdrawal, unique traits and 200 days of rent.
Committed uploads now require the rent reserve. Retry closes after seven days
without progress. Expiry allows a final 20-minute dispatch interval. Late
messages could not complete a recycled index. [Recovery](resume.json) passed
at all 58 boundaries, including rejected INIT, archived bounce refunds, proof
checks, relay excess and duplicate ACK. [+4% gas](drift.json) completed
unaided. +30% paused at segment 20 and resumed for 0.482516793 TON.
[Eight interleaved orders](burst.json) completed from a simulated 3,832-sale
ledger. All eight WebPs matched JS. Peak state was **40,761 cells** and
peak gas **887,908**. Ordinary/final overhead above the calibrated getter
maxima peaked at 13,430/43,906 gas.

**Demo.** The [worker test](../demo/test.cjs) matched every noise value and
four decoded frames. Local previews checked both languages at 320 px and
PNG pixel equality. HTTPS or localhost loads the model automatically.
Opening the HTML directly requires selecting the binary.

**Limits.** No full edition run, live deployment,
wallet fees, independent security audit or end-to-end hosted browser test.
Block producers can influence randomness. Keep the original INIT metadata
for archived redelivery. Overdue rent can reduce non-bounceable refunds.
