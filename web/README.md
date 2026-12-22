# Studio Cats gallery

GitHub Pages serves only the docs directory on main. The frontend defaults to English and supports Russian. The gallery uses 240 real samples from the trained Prism model. Four examples per theme are listed in [the seed map](../docs/cats/seeds.json). The visitor chooses a scene and optionally a coat. The contract chooses the seed.

Run `npm ci`, then `node web/assets.cjs` to refresh bundled fonts and TON Connect UI. To replace the photos, build Prism first according to [its instructions](../prism/README.md) and run `node web/photos.cjs`. Run `node web/test.mjs` to check the gallery, network guard and serialization of the 80 choices against @ton/core. The landing page itself does not require a Python or Node backend.

## Collection admin

New collections report a fixed 5% resale royalty to the collection owner through the [TEP-66](https://github.com/ton-blockchain/TEPs/blob/master/text/0066-nft-royalty-standard.md) getter and message interface. Payment depends on marketplace support. The mint price stays at 10 GRAM. This change gives the collection a new address and leaves the generator address unchanged.

The footer opens a wallet-specific deployment panel. The browser builds both StateInit cells from the connected basechain wallet and the public templates. The wallet owns the collection and is the generator admin. Switching wallets changes both addresses. These addresses never replace the site's configured mint destination. Each deployment and upload requires wallet approval. TON Center reports deployment state and upload progress. Mainnet and testnet are selected by the connected account.

Setup sends 0.7 GRAM to the collection, 1 GRAM to the generator and 0.085 GRAM per model page (457 pages). Total transfers are 40.545 GRAM plus wallet fees. Unspent funds stay with the contracts. Upload in order, check progress after each signature and switch to one page if the wallet cannot handle a batch. Wait for 457 confirmed pages and test the full flow before advertising a mint address. Treat a signed wallet request as pending until verified on chain. Rebuilding templates with different code or weights changes the derived addresses. Keep the original build for subsequent access.

Run `node web/prepare-admin.cjs` to regenerate the public deployment bundle using the committed weights. Run `node web/test-admin.mjs` to compare the browser output with the native contract builders and mint a kitten in Sandbox. Add `--full` to upload every model page instead of installing the ready state after four uploads. Neither command publishes a contract. The [Gram mark](https://ton.org/media) comes from TON's media assets.

## Wallet and availability

The public gallery supports TON Connect and has no visitor mint destination. The collection admin can fund their own contracts. Tests use synthetic addresses without broadcasting messages. Keep the Pages branch in preview mode under the [GitHub Pages usage rules](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits).

To enable minting, use a separate deployment on a host that permits paid NFT transactions. Set the manifest URL and icon URL for that origin in the deployed copy. In that copy of [mint.mjs](../docs/mint.mjs), set deployment to an object with origin (exact HTTPS origin without trailing slash), address (verified user-friendly collection address, **not** the generator or administrator) and network (`-3` testnet or `-239` mainnet). Check the collection's get_mint_price is 10,000,000,000 nanoton and verify the complete flow on testnet before launch. No wallet keys belong in website files.

[TON Connect](https://docs.ton.org/applications/ton-connect/how-to/send-transaction) requests an explicit signature after the user selects Mint. A submitted wallet request is not a receipt for an NFT. Follow the collection and NFT transactions for delivery. If generation stops, no automatic refund is implemented.
