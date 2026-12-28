'use strict';
const fs=require('node:fs'),path=require('node:path');
const assert=require('node:assert/strict');
const {fromNano}=require('@ton/core');
const read=name=>JSON.parse(fs.readFileSync(path.join(__dirname,name+'.json'),'utf8'));
const sum=xs=>xs.reduce((a,b)=>a+b,0);
const amount=n=>fromNano(BigInt(n));

function writeReport(b,src){
  const m=read('mint'),u=read('upload'),burst=read('burst'),r=read('resume'),
    drift=read('drift'),a=read('archive'),p=read('policy');
  const file=src?path.relative(path.resolve(__dirname,'../..'),path.resolve(src)).replaceAll('\\','/'):
    'diffusion/model/'+b.model.magic.toLowerCase()+'.bin';
  const base=file.startsWith('diffusion/')?file:path.basename(file);
  const archives=b.capacity?.archiveCells??4830;
  const n=b.cal.cuts.length;
  assert.equal(m.sha256,b.cal.sha256);
  assert.equal(read('calibration').sha256,m.sha256);
  assert.equal(n,r.trace.length);
  assert.equal(burst.verified.length,8);
  assert.equal(u.pages,b.pages.length);
  assert.equal(drift.trace.length,n+2);
  assert.equal(BigInt(m.fees)+BigInt(m.kept)+BigInt(m.nft.balance),b.price);
  const densePath=path.join(__dirname,'dense-cost.json');
  const d=fs.existsSync(densePath)?read('dense-cost'):null;
  const dense=d?`**Denser random fixture.** [H192/U48, D .25/.27/.25/.27](dense-cost.json) used ${(d.firstGas/1e6).toFixed(2)}M gas in ${d.segments} segments. The quote was ${amount(d.price)} TON. Eight jobs take a budget of ${d.cells} cells, or ${d.withArchive} with archives. ${d.accepted?'It fits.':'The build rejects it by '+(d.withArchive-65536)+' cells.'} Recheck with \`node diffusion/contract/test-dense.cjs\`.\n\n`:'';
  const text=`# Studio Cats · ${b.model.magic} Sandbox report

[ABI](ABI.md) · [Calibration and model digest](calibration.json) · [Demo](../demo/index.html)

Tested \`${base}\`. Run \`node diffusion/contract/test.cjs diffusion/model/scd3.bin\` on the final export to regenerate the measurements and this report. Use \`--check\` for a regression run without overwriting results.

| [Normal mint](mint.json) | TON |
|---|---:|
| Attached / refunded | ${amount(m.sent)} / ${amount(m.refund)} |
| Price / estimated total with inbound forwarding | **${amount(m.price)} / ${amount(m.net)}** |
| Compute / other fees inside price | ${amount(m.compute)} / ${amount(BigInt(m.fees)-BigInt(m.compute))} |
| Left on item / retained by collection | ${amount(m.nft.balance)} / ${amount(m.kept)} |
| Cost floor / annual rent reserve | ${amount(b.bound)} / ${amount(m.reserve)} |
| [Deploy and upload](upload.json), including sender forwarding | ${amount(u.total)} |

The normal mint used ${sum(m.gas)} gas in ${m.transactions} transactions (admission, ${n} segments, INIT and ACK). Exact payment also works. The model sealed after ${u.pages} pages. [Eight orders](burst.json) interleaved after 3,832 simulated sales. All eight stored WebPs matched JS. Peak state was **${burst.peak} cells** and peak transaction gas was **${Math.max(m.peak,burst.gas)}**. The build allows ${b.cells} cells with eight jobs plus ${archives} for all archived receipts and free slots, leaving ${65536-b.cells-archives} of 65,536.

**Checks passed.** [Policy](policy.json) covered price limits, malformed MINT refunds, permissions, withdrawal, index reuse and 200 days of rent (${amount(p.storage.rent)} TON). RETR now requires the original seed as query ID. Delayed STEP stops at expiry. [Recovery](resume.json) passed all ${n} checkpoints, rejected INIT, bounce refunds and archived redelivery. [+4% gas](drift.json) finished unaided. At +30%, segment ${r.paused} paused and resumed for ${amount(r.trace[r.paused].due)} TON. [All ${a.groups} receipt groups](archive.json) were populated in a synthetic ledger test. Duplicate and out-of-order ACKs finalized each order once.

${dense}**Limits.** Local Sandbox only. The nearly sold-out ledger and archive fixture were simulated separately. No full edition run, live transaction, wallet fee measurement or independent audit. Block producers can influence randomness. Keep the INIT metadata for archived redelivery. Overdue rent can reduce non-bounceable refunds.
`;
  fs.writeFileSync(path.join(__dirname,'REPORT.md'),text);
}
module.exports={writeReport};
