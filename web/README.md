# Studio Cats gallery

GitHub Pages serves only the docs directory on main. The frontend defaults to English and supports Russian. The gallery uses 240 real samples from the trained Prism model. Four examples per theme are listed in [the seed map](../docs/cats/seeds.json). The visitor chooses a scene and optionally a coat. The contract chooses the seed.

Run `npm ci`, then `node web/assets.cjs` to refresh bundled fonts and TON Connect UI. To replace the photos, build Prism first according to [its instructions](../prism/README.md) and run `node web/photos.cjs`. Run `node web/test.mjs` to check the gallery, network guard and serialization of the 80 choices against @ton/core. The landing page itself does not require a Python or Node backend.

## Wallet and availability

The public gallery supports TON Connect and intentionally has no payment destination. The tests use a synthetic testnet address without signing or sending any messages. Keep the Pages branch in preview mode under the [GitHub Pages usage rules](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits).

To enable minting, use a separate deployment on a host that permits paid NFT transactions. Set the manifest URL and icon URL for that origin in the deployed copy. In that copy of [mint.mjs](../docs/mint.mjs), set deployment to an object with origin (exact HTTPS origin without trailing slash), address (verified user-friendly collection address, **not** the generator or administrator) and network (`-3` testnet or `-239` mainnet). Check the collection's get_mint_price is 10,000,000,000 nanoton and verify the complete flow on testnet before launch. No wallet keys belong in website files.

[TON Connect](https://docs.ton.org/applications/ton-connect/how-to/send-transaction) requests an explicit signature after the user selects Mint. A submitted wallet request is not a receipt for an NFT. Follow the collection and NFT transactions for delivery. If generation stops, no automatic refund is implemented.
