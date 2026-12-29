# Studio Cats gallery

GitHub Pages serves only the docs directory on main. The frontend defaults to English and supports Russian. The gallery uses 240 real samples from the trained Prism model. Four examples per theme are listed in [the seed map](../docs/cats/seeds.json). The gallery photos are examples only. The default order requests a random available kitten using code 255. Customize opens a row of optional scene and coat settings without a preview. If only a coat is set, the page picks a scene from those with remaining inventory for that coat. The contract chooses the seed and handles random coats for fixed scenes.

[The Fusion demo](../docs/fusion.html) runs independently of the wallet. It displays a mystery print until the visitor requests a local draw. Six optional traits are available under Customize. Rebuild this page with `npm run pages:fusion`.

Run `npm ci`, then `node web/assets.cjs` to refresh bundled fonts and TON Connect UI. To replace the photos, build Prism first according to [its instructions](../prism/README.md) and run `node web/photos.cjs`. Run `node web/test.mjs` to check the gallery, network guard and serialization of the 81 request codes against @ton/core. The landing page itself does not require a Python or Node backend.

[The Diffusion studio](../docs/diffusion/index.html) runs the four-step model in the browser with no wallet. Rebuild it with `npm run pages:diffusion` after changing the demo, `infer.js` or `scd3.bin`. Run `node web/diffusion.cjs --check` to confirm the published copy matches its sources. The testnet page shares the studio styles and trait picker, so run `npm run pages:testnet` after it. `python diffusion/demo/traits.py` redraws the trait pictures with the model.

## Testnet mint

[The testnet page](../docs/diffusion/testnet.html) launches and mints the Diffusion collection on the TON test network only. The code has no mainnet endpoint, and it rejects mainnet wallets and addresses. Test coins have no value, so this page stays within the preview rules below.

1. Connect a testnet wallet holding about 12 test TON. Launching sends 7.5 test TON. This covers model storage fees and the reserve for a year.
2. The full StateInit is about 62 kB, too close to the 64 kB message limit for a wallet request. The wallet instead funds [Launcher.tolk](Launcher.tolk), which stores only the hash of that cell. The page delivers the cell in an unsigned external message. The launcher deploys the collection with its whole balance and deletes itself.
3. The page sends 239 model pages as external messages. No signatures are needed: the collection accepts only the next page from the commitment in its address. Progress is read from the chain, so the upload can resume after a pause or in another tab.
4. Mint with any mix of fixed and random traits. When the NFT arrives, the page reads its WebP from the chain, repeats the drawing in the browser and compares every pixel.

The collection address depends on the owner wallet. **Copy link for testers** adds it to the URL as `?c=`. Such visitors can mint but cannot deploy. Rebuild with `npm run pages:testnet` after changing the contract or model. This changes the collection address, so keep the earlier build if its collection is still needed. `npm run test:testnet` runs the same client code against TON Sandbox. Add `-- --full` to upload every page.

## Collection admin

The current Prism edition allows 64 orders for each of 60 scene and coat combinations (3,840 total). The contract consumes a spot on acceptance. Completion is counted only on the first item acknowledgement. A pending order can be retried without consuming a new spot, even when sold out. There is no per-wallet quota. Run `node web/test-edition.mjs` to check the boundary cases, transfers and duplicate delivery.

The public counter reads `get_supply` on the configured collection at launch and every 30 seconds while visible. The getter returns minted, ordered, maximum and a sold-out mask indexed by the theme IDs. With no collection linked the gallery shows a pre-launch count of zero. If the configured collection cannot be read, the counter shows a dash and checkout waits for a successful read.

Changing collection code changes its address. In **Contract version**, choose **Limited edition** to deploy the new collection even if the same owner has an earlier one. Earlier versions remain manageable, with their original limits. The generator address is unchanged. Auto mode prefers the limited edition and falls back to earlier deployments.

The collection and generator have separate withdrawal buttons. Each shows its current balance and the amount above its storage reserve before fees. The connected owner signs a WITH request with 0.02 GRAM attached. The collection keeps 0.5 GRAM and the generator keeps 1 GRAM. The contracts send the rest to the owner recorded at deployment, even if a separate W5 paid for uploads. Check the balance and wallet receipt after signing. Run `node web/test-withdraw.mjs` to verify both current contracts and the previous collection in Sandbox.

New collections report a fixed 5% resale royalty to the collection owner through the [TEP-66](https://github.com/ton-blockchain/TEPs/blob/master/text/0066-nft-royalty-standard.md) getter and message interface. Payment depends on marketplace support. The mint price stays at 10 GRAM.

The collection owner can open **Edit name and cover** after deployment. The editor reads the current profile from TON and sends an EDIT message with 0.02 GRAM attached. Use up to 96 UTF-8 bytes for the name and up to 500 bytes for a direct HTTPS or IPFS image URL. Reopen the editor after confirmation to read the updated values. The generator, royalty, issued items and mint sequence remain unchanged. Marketplaces may cache images. The new contract changes the initial collection address. If only the previous release (90b8456) is active, the panel shows that collection with editing disabled. Its original code and metadata are retained as address derivation fixtures.

The footer links to the [standalone admin page](../docs/admin.html). TON Connect restores the owner session when possible. The browser builds both StateInit cells from the connected basechain wallet and the public templates. The wallet owns the collection and is the generator admin. Switching wallets changes both addresses. These addresses never replace the site's configured mint destination. The connected account determines the network. An optional TON Center key goes only to the matching TON Center API in the X-API-Key header. Click Check on TON after entering it. Leaving the page or disconnecting clears the field.

Setup sends 0.7 GRAM to the collection, 1 GRAM to the generator and 0.085 GRAM per model page (457 pages). Total transfers are 40.545 GRAM plus wallet fees. Unspent funds stay with the contracts. Upload in order, check progress after each signature and switch to one page if the wallet cannot handle a batch. For a large page, approve the two steps separately. Wait for 457 confirmed pages and test the full flow before advertising a mint address. Treat a signed wallet request as pending until verified on chain. Rebuilding templates with different code or weights changes the derived addresses. Keep the original build for subsequent access.

## Automatic W5 upload

1. Open **Collection admin**, connect the owner, check the network and deploy the generator. Open the uploader on the generator card. An optional TON Center API key can speed up the checks.
2. Choose a unique password of at least 12 characters, download the encrypted `.w5` file, then select it and re-enter the password. The browser generates a separate payer with random keys. Never type a wallet seed phrase into this site. Keep the file and password separately until the W5 is empty. Losing either can mean losing the remaining funds. Anyone with both controls this payer.
3. Verify the W5 address, generator, network and amount. Confirm funding via TON Connect. A fresh run budgets 52 GRAM, including an estimated fee allowance. Partial runs use the remaining page and packet counts and the current W5 balance. Contract deployments and owner wallet fees are separate. Fees can change.
4. Click **Start automatic upload** and keep the tab open. Only the separate W5 signs the packets. Do not upload manually or use a second tab. Wait for confirmation of 457 pages. To resume after a pause, reconnect the same owner on the same network and reopen the same file. Check on-chain progress after an uncertain send.
5. Use **Return W5 balance to owner** and check the owner wallet for the transfer. The generator and collection balances have separate withdrawal buttons. To reopen the payer after completing the upload use **Recover W5 balance**.

The browser and CLI share the packet and RPC logic. The browser uses Web Crypto with PBKDF2-SHA256 and AES-GCM for the file, bound to the network and owner. The page stores only public pending-operation markers for the uploader. The unlocked key stays in memory while the uploader is open. As with any web wallet, use a trusted browser and verify the origin. Run `node web/test-browser-w5.mjs --full` to exercise the shipped browser bundle against TON Sandbox, including funding, pause, recovery and return of funds.

### Optional terminal uploader

1. Use TON Connect in Collection admin to deploy the generator. Check its address and network. You can sign the model uploads from a separate funded, active W5R1 wallet with subwallet 0. This does not change the generator admin or the royalty recipient. A dedicated payer limits the funds exposed to the local process.
2. On a trusted computer, use Node.js 22 or newer. In the root of this checkout run `npm ci` and use the owner address from Collection admin in `node web/upload-w5.mjs testnet <owner-friendly-address>` or `node web/upload-w5.mjs mainnet <owner-friendly-address>`. The address is the connected owner's. The tool derives the generator locally and checks the confirmed page count.
3. Enter the optional TON Center API key and the payer's 24 TON words on a single line at their respective hidden terminal prompts. Do not put either secret in chat, command arguments or files. Never enter the wallet phrase on the site. The terminal process keeps signing material in memory, clears the secret key buffer on exit and does not write secrets to disk. JavaScript cannot guarantee erasure of every temporary string. Clipboard history and screen or terminal recording are outside the tool's control.
4. Compare the printed generator address with the panel, verify the W5 address and network, then type the confirmation displayed in the terminal. Allow for 38.845 GRAM of transfers for all 457 pages **plus** wallet and forwarding fees. Leave this W5 idle for other transactions while uploading. The payer funds the deployment, and only the owner can withdraw unused generator funds.
5. On interruption, check the last request on chain before rerunning the same command. The tool reads confirmed progress, including a pending first half for the same W5, on every run. It never retries a write automatically. Resume with the same payer after starting a split page.

The uploader packs the published model into 144 signed external messages within the serialized byte limit. Sixteen pages need two messages each. The temporary contract in [JoinPage.tolk](JoinPage.tolk) accepts the second part from the same payer, checks the complete original upload hash and forwards the page to the generator. The generator and collection addresses stay unchanged. Run `node web/test-w5.mjs` for the local checks or add `--full` to deliver all signed packets in TON Sandbox. These tests generate disposable keys and never broadcast transactions.

Run `node web/prepare-admin.cjs` to regenerate the public deployment bundle using the committed weights. Run `node web/test-admin.mjs` to compare the browser output with the native contract builders and mint a kitten in Sandbox. Add `--full` to upload every model page instead of installing the ready state after four uploads. Neither command publishes a contract. The [Gram mark](https://ton.org/media) comes from TON's media assets.

## Wallet and availability

The public gallery supports TON Connect and has no visitor mint destination. The collection admin can fund their own contracts. Tests use synthetic addresses without broadcasting messages. Keep the Pages branch in preview mode under the [GitHub Pages usage rules](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits).

To enable minting, use a separate deployment on a host that permits paid NFT transactions. Set the manifest URL and icon URL for that origin in the deployed copy. In that copy of [mint.mjs](../docs/mint.mjs), set deployment to an object with origin (exact HTTPS origin without trailing slash), address (verified user-friendly collection address, **not** the generator or administrator) and network (`-3` testnet or `-239` mainnet). Check the collection's get_mint_price is 10,000,000,000 nanoton and verify the complete flow on testnet before launch. No wallet keys belong in website files.

[TON Connect](https://docs.ton.org/applications/ton-connect/how-to/send-transaction) requests an explicit signature after the user selects Mint. A submitted wallet request is not a receipt for an NFT. Follow the collection and NFT transactions for delivery. If generation stops, no automatic refund is implemented.
