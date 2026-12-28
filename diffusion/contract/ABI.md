# Studio Cats collection · SCD3 / SCD2

Run `node diffusion/contract/test.cjs diffusion/model/scd3.bin` from the repository root with Node 22. Supply another binary path for a different build. The suite reads it once, recalibrates every route, and refreshes the [report](REPORT.md) on success. Use `--check` to leave the saved measurements unchanged. [build.cjs](build.cjs) exports `build(binaryPath, ownerAddress)` and checks the calibration against the file, generated code and page hashes. The default address is a local placeholder.

## Wire format

`init` fixes the code, initial owner, price and upload commitment. `ready` is a test snapshot. Send `uploads` in order as external messages. `get_upload_count()` is the next ordinal. The collection checks the hash, sequence and reserve before accepting gas. No replacement is possible after sealing.

Internal messages use big-endian uint32 opcodes followed by uint64 query IDs, except STEP and empty funding messages. Labels are four ASCII bytes. Addresses are standard workchain 0. Coin fields use VarUInteger 16 in nanoton. See [message builders](sandbox.cjs).

| Op | After query ID | Effect |
|---|---|---|
| MINT | ceiling in coins, one ref with up to 112 UTF-8 bytes | Empty prompt draws six traits. Partial prompts sample up to 24 combinations. |
| RETR | index uint12, ceiling in coins | **Use the order seed as query ID.** Anyone may sponsor the next segment or INIT for the original buyer. |
| EXPR | index uint12 | Release a stale order and return unspent credit to the buyer. |
| RELY | index uint12, original buyer address, metadata ref | Redeliver against the archived proof. Attach `get_relay_price()`. |
| PRIC | coins | Owner sets price between the live floor and 5 TON. |
| PROP / ACCP | address / empty | Owner proposes, nominee accepts. |
| WITH | empty | Owner withdraws only the surplus. |
| EDIT | name ref, image URL ref | Owner supplies zero-prefixed TEP-64 snakes. |
| 0x693d3950 | empty | Royalty reply 0xa8cb00ad, 5/100 to owner. |
| ACK! | index uint64 | Deterministic item only, query ID equals index. |

STEP has a uint12 index and a uint256 order hash, with no query ID. Only the collection can run it. INIT carries the index as query ID, buyer and metadata. Duplicate INIT preserves ownership.

## Funds and recovery

Check `get_mint_price()` against `get_cost_bound()`. Attach the price and send your maximum separately. Accepted MINT, RETR and RELY return excess to the payer. Refusals return remaining input after fees. Use bounceable messages since malformed bodies may abort and overdue rent can consume non-bounceable value before execution. Empty messages add funds.

The collection reserves a year of rent, storage debt, outstanding credits and STEP allowances. The price includes 5% compute slack. After withdrawing to `get_reserve()`, replenish rent before the next sale. Admissions pause below the floor or reserve, or at eight active orders.

`get_order(index)` returns buyer, attributes, seed, dispatch and progress timestamps, completed segments, credit and checkpoint. Read `get_retry_price(index)` before RETR. The payer covers the remaining shortfall and dispatch costs. Older clients using arbitrary RETR query IDs must switch to the seed. Retry starts after 1,200 seconds and closes after seven days without progress. EXPR also waits 1,200 seconds after dispatch. Delayed STEP messages cannot restart an expirable order.

Before INIT, expiry frees the index and traits. Afterwards it keeps both reserved and archives the buyer and metadata hash. Save the INIT metadata or last checkpoint for RELY. Archived bounces return remaining value to the buyer. ACK finalizes once.

`get_supply()` returns acknowledged count, index high-water mark, edition size and active orders. The standard getters are `get_collection_data`, `get_nft_address_by_index`, `get_nft_content`, `royalty_params` and item `get_nft_data`.
