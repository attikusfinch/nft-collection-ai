// Exhaust the actual demo's pirate deck. Also check explicit coat requests
// interleaved with wildcards, including the very last free slot.
const assert = require("node:assert/strict"),
  catalog = require("./catalog.cjs")();
function run(mixed, scene) {
  const slots = catalog.count(3 * scene),
    capacity = slots * 32768;
  const total = 3 * capacity,
    seen = new Uint8Array(total),
    counts = [0, 0, 0];
  let state = 1212;
  const draw = catalog.deck(
    () => (state = (Math.imul(state, 1664525) + 1013904223) >>> 0) / 2 ** 32,
  );
  let round = new Set();
  for (let i = 0; i < total; i++) {
    const coat = mixed && i % 5 === 0 && counts[1] < capacity ? 1 : -1;
    const { theme, seed } = draw(scene, coat);
    const c = theme - 3 * scene;
    if (coat >= 0) assert.equal(c, coat);
    assert(c >= 0 && c < 3 && seed >= 0 && seed < capacity);
    const key = c * capacity + seed;
    assert(!seen[key]);
    seen[key] = 1;
    counts[c]++;
    if (!mixed) {
      round.add(c * slots + (seed >> 15));
      if (i % (3 * slots) === 3 * slots - 1) {
        assert.equal(round.size, 3 * slots);
        round.clear();
      }
    }
  }
  assert(seen.every(Boolean));
  assert.deepEqual(counts, [capacity, capacity, capacity]);
  assert.equal(draw(scene), null);
  console.log(mixed ? "Mixed requests" : "Any coat", counts);
}
for (const s of [6, 16]) {
  run(false, s);
  run(true, s);
}
