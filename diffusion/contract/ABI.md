# Studio Cats SCD2 collection interface

The network, schedule, page commitment, item code, vocabulary, initial
owner and initial price are part of the build. Run from the repository root
with Node 22. This command uses only local files and Sandbox.

```sh
node diffusion/contract/test.cjs diffusion/model/scd2.bin
```

Replace the last argument to test another export. The default is the lean
binary above. The suite reads the file once, calibrates all routes, writes
[calibration.json](calibration.json) with the exact file digest, builds,
and runs the contract tests in two CPU workers. Standalone builds refuse
a mismatched calibration. The full suite uses the complete multi-megabyte
dictionary on every transaction. Individual entry points are
[test-mint](test-mint.cjs), [test-upload](test-upload.cjs),
[test-policy](test-policy.cjs), [test-resume](test-resume.cjs) and
[test-burst](test-burst.cjs). All accept the same optional binary path.

## Wire format

[build.cjs](build.cjs) exports `await build(binaryPath,ownerAddress)`.
The default owner is a local placeholder address. The result includes
`init`, `address`, `price`, and `uploads` in order. Only `init` is the
committed initial state. `ready` is a test snapshot after all pages.
Send each exact upload body as an external message to the collection.
Read `get_upload_count()` to find the next ordinal. The contract checks
the entire body against the next hash before accepting gas. It also
requires enough funds for a year of storage and the current page's gas
after import fees. Replenish before continuing if that check fails. Neither
the owner nor the uploader can change a committed page or reopen upload.

Internal bodies begin with a big-endian uint32 opcode followed by a uint64
query ID, except STEP and empty funding messages. Four-letter labels below
are ASCII opcodes. Coins are TL-B VarUInteger 16 in nanoton. Inputs use
standard workchain 0 addresses. Helpers are in [sandbox.cjs](sandbox.cjs).

| Operation | Fields after query ID | Who and effect |
|---|---|---|
| MINT | ceiling in coins, one ref to up to 112 UTF-8 bytes | Buyer. An empty referenced cell draws all six traits randomly. |
| RETR | index uint12, ceiling in coins | Anyone after 1,200 seconds and before the seven-day expiry. Runs the next segment or re-sends INIT. |
| EXPR | index uint12 | Anyone after 604,800 seconds without progress and at least 1,200 seconds after the last dispatch. Releases one slot. |
| RELY | index uint12, original buyer address, one metadata ref | Anyone with an archived delivery proof. Attach `get_relay_price()`. Excess goes back to the payer. |
| PRIC | coins | Owner. Must be between the current floor and 5 TON. |
| PROP / ACCP | new address / empty | Owner proposes, only the nominated address can accept. |
| WITH | empty | Owner. Withdraws surplus after rent, committed credits and self-message allowances. |
| EDIT | name ref, image URL ref | Owner. Both are TEP-64 SnakeData with a zero prefix. |
| 0x693d3950 | empty | Public royalty query. Reply opcode 0xa8cb00ad. |
| ACK! | index uint64 | Only the deterministic item address. Query ID must equal the index. |

STEP has uint12 index and uint256 hash of the current serialized order.
Only the collection can run it. The item receives INIT with index as
query ID, original buyer and metadata reference. An empty internal
message adds funds. The six visible traits are unique across the edition.
Breed is one of four variants for each coat. A partial prompt searches
up to 24 different combinations, so a failed draw can be retried.

## Funds and recovery

Read `get_mint_price()` and `get_cost_bound()`. A price below the dynamic
floor pauses new admissions. Supply the agreed ceiling separately from
the attached amount. A valid accepted order returns any overpayment to
the payer with forwarding paid by the collection. Refusals return the
remaining inbound value after fees. A malformed body can abort, so use
bounceable messages. Storage is assessed before contract logic. If the
old balance is exhausted, a non-bounceable payment can contribute to
storage before the remainder is returned.

Each order holds a credit for the outstanding compute, forwarding and
delivery costs, with 5% extra for compute. A STEP sends only a small
gas allowance. Its authenticated handler can use the order credit. The
debit uses calibrated per-segment maxima plus fixed overhead. The fixed
price margin, including unused allowances, accrues to the collection.
The `get_reserve()` amount includes a year at live storage tariffs based
on the compiled state plus capacity for the edition bitmap and eight
jobs. Withdrawing all surplus leaves no buffer for new rent. Keep a
buffer or replenish before the next sale.

`get_order(index)` returns buyer, 18-bit attributes, seed, last dispatch
time, last progress time, completed segment count, credit and checkpoint.
Read `get_retry_price(index)` immediately before RETR. The payer covers
the current shortfall on the remaining schedule plus the retry envelope.
Excess goes to the payer. The original buyer never changes. A delayed
STEP whose order hash has changed is ignored.

EXPR refunds unspent credit to the buyer. Before item dispatch it recycles
the index and traits. After item dispatch, it permanently preserves those
reservations and stores the original buyer and metadata hash. An INIT
bounce while archived returns the remaining value to that buyer.
Save the INIT or final checkpoint for RELY if the ACK is missing. A
matching ACK finalizes either state. Duplicate INIT cannot reset an owner.
`get_supply()` returns acknowledged count, index high-water mark, edition
size and active count. The other standard getters are
`get_collection_data`, `get_nft_address_by_index`, `get_nft_content`,
`royalty_params` and the item's `get_nft_data`.
