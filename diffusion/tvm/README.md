# SCD1 and SCD2

The current deterministic Euler model is described in the
[SCD2 exporter contract](SCD2.md). See the [SCD2 results](FLOW.md)
and [raw TVM traces](flow-report.json). The original SCD1 format and
commands are retained below.

## Export contract

ASCII `SCD1`, uint32 little-endian JSON byte length, UTF-8 JSON, then all seven
layer payloads in order. No padding or trailer. Example header

```json
{"C":64,"H1":96,"H2":96,"U":24,"V":24,"A":64,"B":32,"T":4,"a":[16,32,48],
 "layers":[
  {"name":"L1","shift":8,"words":true,"time":true},
  {"name":"MID","shift":8,"words":true,"time":true},
  {"name":"L2","shift":8,"words":false,"time":true},
  {"name":"L3","shift":8,"words":false,"time":true},
  {"name":"UP1","shift":8,"words":false,"time":false,"place":true},
  {"name":"UP2","shift":8,"words":false,"time":false,"place":true},
  {"name":"RGB","shift":8,"words":false,"time":false}]}
```

| Layer | inputs | rows | bias sites | shuffle |
|---|---:|---:|---:|---:|
| L1 | C | H1 | 64 | 1 |
| MID | 4U | 4V | 16 | 2 |
| L2 | H1+V | H2 | 64 | 1 |
| L3 | H2+C | C | 64 | 1 |
| UP1 | C | 4A | 1 or 64 | 2 |
| UP2 | A | 4B | 1 or 256 | 2 |
| RGB | B | 48 | 1 | 4 |

For each layer concatenate these arrays in C order, last index fastest

1. `k` uint8[rows], 0–9 (RGB 0–7).
2. `w` int8[rows, inputs], RGB expanded from 16 luminance and 12 chroma filters.
3. `b` int16 LE[rows, sites], signed position or constant.
4. Only if words is true, `word` int16 LE[51, rows, sites].
5. Only if time is true, `timeBias` int16 LE[T, rows].

The optional layer boolean `place` defaults to false. Only UP1 and UP2
may enable it, independently. When enabled, bias sites cover the entire
input grid in row-major order **before** the shuffle. The position table
is fixed, independent of the request, seed and time. RGB always has one
bias per row. The range proof checks every site.

All biases are signed, in accumulator units, without a zero point. Words
select six columns, one per group. Group sizes are 16,12,8,5,8,2 in
coat × 4 + breed, headwear, background, view, neck, style order.
Default breed is seed >> 62. The last three layers must disable words and time.
Sites are row-major. Shuffle offsets follow PyTorch (channel first, then dy, dx).
Shift is zero or an integer divisor ≥4. Each of the first four groups of
floor(inputs / shift) channels reads left, right, up, down respectively with
zero padding. The remaining channels read the current site.

Seed is unsigned 64-bit big-endian, followed by three bytes (draw, phase,
channel). SHA-256 digest bytes 30–31 give lane 0 and bytes 0–1 give lane 15.
Phase = 2*(row%2) + col%2, lane = 4*floor(row/2) + floor(col/2). Each 16-bit
lane contributes its four nibbles plus 2. See [sampling](../SPEC.md).

## Running locally

From the project root with Node 22 and the existing dependencies

```sh
node diffusion/tvm/test-reference.cjs
node diffusion/tvm/test-edge.cjs
node diffusion/tvm/test-shift.cjs
node diffusion/tvm/test.cjs c64d30 c64d35Place
node diffusion/tvm/test.cjs c64d35Place --quick --full
node diffusion/tvm/test.cjs --report
node diffusion/tvm/test.cjs hybrid35 large3 --quick
node diffusion/tvm/test.cjs path/to/trained.bin
```

`--report` compares the four C64 fixtures with the baseline and updates
[report.json](report.json). `--compare` runs the same comparison on named
fixtures. `--legacy --report` refreshes the earlier five baseline results.
`--quick` uses one request and skips writing. `--full` also compares the
first grouped trace with a complete dictionary. All probes use the local
TVM getter, the repository tariff snapshot and serialized continuation
cells. There are no messages to a network.

The [generator](random.cjs) exports `generate(options)` returning a Buffer.
Its CLI takes a JSON object and writes `random.bin` beside the script.
Options include the dimensions above, T, a, seed, words and time (arrays of
layer names), shift and density (numbers or objects keyed by layer name).
`place:true` enables both decoder tables, or use `place:['UP1']` or
`place:['UP2']` for one.
Density is a Bernoulli probability per independent coefficient, including
the 28 RGB factors before expansion. The signed magnitudes are sampled from
1 through a fan-in dependent cap of at most 12. All generated and imported
models go through the same certificate.

```js
const {readModel,infer}=require('./diffusion/tvm/infer.js');
const model=readModel(require('./diffusion/tvm/random.cjs').generate());
infer(model,[3,11,7,4,7,1],123n).then(rgb=>console.log(rgb.length));
```

In a browser load [infer.js](infer.js) as a classic script and call
`await SCD1.infer(SCD1.readModel(bytes), traits, seedBigInt)`. It uses
Web Crypto, TextDecoder and typed arrays. Keep the input bytes immutable.
An optional seventh trait supplies breed explicitly. Output is a 49,152-byte
RGB array in HWC order. An optional fourth argument receives (name, tensor,
step) for each stage. The decoder takes only its three layers and x0.

## TVM integration

1. Call `p=plan(model)` from [compiler.cjs](compiler.cjs). Store its
   immutable `p.pages` under consecutive uint10 keys. Only authenticated
   model pages may be executed.
2. Use `const {cuts}=await calibrate(model,p)` from [test.cjs](test.cjs).
   Supply the resulting `p.schedule(cuts)` in-memory Tolk files to the
   compiler. Recalibrate whenever any weights, shape or runtime change.
3. Import `network`, call `initInference(attrs,seed)` once and
   `advance(mutate job,pages)` per segment. Save job.toCell() on null,
   otherwise consume the returned chunked WebP cell. The lower 16 bits of
   attrs use Fusion wardrobe packing. The caller supplies breed in bits
   16–17, computed as `seed >> 62`. Validate trait ranges before initializing
   the job. The explicit seventh trait is useful for diagnostic overrides.

The step counter addresses four initial noise phases followed by 13
operations per round (four L1, one MID, four L2, four L3). Integer division
and remainder select the round and operation. Grid keys 0–3, 4–7, 8–11,
12–15 and 16–19 hold x, h1, m, h2 and x0 respectively. When L3 only shifts
channels of h2, its x0 can be blended into the next x in registers. If a
shift reaches x, the compiler uses a separate draw after all four L3 phases,
giving 17 operations per round. UP1 reads only keys 16–19. The decoder
replaces the grid after each shuffle.

All rounds share one set of matrix and word pages. For T ≥ 3 the first
round also saves the request-specific bias before adding time, under
keys 20–32. Later rounds load this sum directly. Without words and for
2–4 rounds, each phase can hold its four precomputed position-plus-time
choices on one page. Decoder position streams group four phases per page.
Each UP matrix uses the same program for every phase. The A=64 case
splits 256 rows into two programs shared across all four phases.

`plan(model,{baseline:true})` retains the earlier stack layout, unfused
draw, layer boundaries and bias loading for comparison. Set individual
options `tune`, `fastNoise`, `fuse`, `cache`, `fold` or `merge` to false
to disable one optimization. Re-run calibration after changes.

For each output row the certificate sums all negative and all positive
weights separately times 63. It adds the minimum and maximum possible bias
at each site over independent word groups and time. The resulting signed
range must fit [-32768,32767]. The compiler moves the group minima and
32768 into the first column, making every packed bias addend unsigned.
Dot products use signed polynomial arithmetic. Negative subtotals may borrow
between lanes, but their magnitude is bounded by 65535 per coefficient
and all borrows cancel in the certified final sum. Fusion independently
checks the partial sums of its coupled RGB decomposition.

The current compiler accepts up to 240 matrix inputs, 255 rows per D
matrix and up to 127 output channels per 2x decoder shuffle. These are
implementation ceilings. The gas check can reject smaller or denser shapes
if a single phase or RGB stripe cannot fit. A matrix can span four pages.
The benchmarked shapes all fit.

See [measurements and recommendations](REPORT.md).
