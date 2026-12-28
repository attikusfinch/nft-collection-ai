# Studio Cats · SCD3 Sandbox report

[ABI](ABI.md) · [Calibration and model digest](calibration.json) · [Demo](../demo/index.html)

Tested `diffusion/model/scd3.bin`. Run `node diffusion/contract/test.cjs diffusion/model/scd3.bin` on the final export to regenerate the measurements and this report. Use `--check` for a regression run without overwriting results.

| [Normal mint](mint.json) | TON |
|---|---:|
| Attached / refunded | 4.15 / 0.1 |
| Price / estimated total with inbound forwarding | **4.05 / 4.050073334** |
| Compute / other fees inside price | 3.667243017 / 0.038615861 |
| Left on item / retained by collection | 0.047667198 / 0.296473924 |
| Cost floor / annual rent reserve | 4.046863739 / 3.704142261 |
| [Deploy and upload](upload.json), including sender forwarding | 3.426416211 |

The normal mint used 55008640 gas in 88 transactions (admission, 85 segments, INIT and ACK). Exact payment also works. The model sealed after 239 pages. [Eight orders](burst.json) interleaved after 3,832 simulated sales. All eight stored WebPs matched JS. Peak state was **56957 cells** and peak transaction gas was **910901**. The build allows 57020 cells with eight jobs plus 4830 for all archived receipts and free slots, leaving 3686 of 65,536.

**Checks passed.** [Policy](policy.json) covered price limits, malformed MINT refunds, permissions, withdrawal, index reuse and 200 days of rent (1.675525342 TON). RETR now requires the original seed as query ID. Delayed STEP stops at expiry. [Recovery](resume.json) passed all 85 checkpoints, rejected INIT, bounce refunds and archived redelivery. [+4% gas](drift.json) finished unaided. At +30%, segment 20 paused and resumed for 0.867627817 TON. [All 960 receipt groups](archive.json) were populated in a synthetic ledger test. Duplicate and out-of-order ACKs finalized each order once.

**Denser random fixture.** [H192/U48, D .25/.27/.25/.27](dense-cost.json) used 58.04M gas in 100 segments. The quote was 4.38 TON. Eight jobs take a budget of 62136 cells, or 66966 with archives. The build rejects it by 1430 cells. Recheck with `node diffusion/contract/test-dense.cjs`.

**Limits.** Local Sandbox only. The nearly sold-out ledger and archive fixture were simulated separately. No full edition run, live transaction, wallet fee measurement or independent audit. Block producers can influence randomness. Keep the INIT metadata for archived redelivery. Overdue rent can reduce non-bounceable refunds.
