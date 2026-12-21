// Exercise the shipped offline page with an in-memory DOM and compare its download to each NFT.
const fs = require("fs"),
  assert = require("node:assert/strict"),
  vm = require("node:vm");
class Element {
  constructor() {
    this.children = [];
    this.style = { setProperty() {} };
    this.value = 8256;
  }
  append(x) {
    this.children.push(x);
  }
  get firstChild() {
    return this.children[0];
  }
  replaceChildren() {
    this.children = [];
  }
  scrollIntoView() {}
  setAttribute(k, v) {
    this[k] = v;
  }
  checkValidity() {
    return (
      Number.isInteger(+this.value) &&
      this.value >= 0 &&
      this.value <= Number(this.max || 524287)
    );
  }
  getContext() {
    return {
      createImageData() {
        return { data: new Uint8ClampedArray(65536) };
      },
      putImageData() {},
      fillRect() {},
    };
  }
}
const els = {},
  document = {
    getElementById(id) {
      return (els[id] ??= new Element());
    },
    createElement() {
      return new Element();
    },
  };
const source = fs
  .readFileSync("play.html", "utf8")
  .split("<script>")[1]
  .split("</script>")[0];
vm.runInNewContext(source, {
  document,
  window: { matchMedia: () => ({ matches: false }) },
  atob,
  btoa,
});
const bytes = () => Buffer.from(els.save.href.split(",")[1], "base64");
for (const name of [
  "mint",
  ...fs
    .readdirSync(".")
    .filter((n) => /^mint-\d+\.json$/.test(n))
    .map((n) => n.slice(0, -5)),
]) {
  if (!fs.existsSync(name + ".png")) continue;
  els.mint.onclick();
  assert(bytes().equals(fs.readFileSync(name + ".png")), name);
}
if (fs.existsSync("series/report.json"))
  for (const { index } of require("./series/report.json")) {
    els.mint.onclick();
    assert(bytes().equals(fs.readFileSync("series/" + index + ".png")));
    assert(els.status.textContent.includes("№" + index + " "));
  }
assert.equal(els.grid.children.length, 21);
els.text.value = "чёрный кот пират";
els.generate.onclick();
assert(els.save.download.startsWith("studio-cats-19-"));
els.seed.value = 524287;
els.seed.oninput();
assert.equal(bytes().length, 17360);
els.variants.children[15].onclick();
assert.equal(+els.seed.value, 524287);
els.near.onclick();
assert.equal(els.seed.value >> 15, 15);
els.text.value = "cat pirate";
els.generate.onclick();
assert.equal(els.coats.children[0]["aria-pressed"], "true");
els.text.value = "cat unknown";
els.generate.onclick();
assert.equal(els.hint.className, "error");
els.text.value = "cat cowboy";
els.generate.onclick();
assert.equal(Number(els.seed.max), 524287);
els.seed.value = 8256;
els.flux.onclick();
assert.equal(els.seed.value >> 15, 1);
for (let i = 0; i < 16; i++) els.flux.onclick();
assert.equal(els.seed.value >> 15, 1);
assert(els.status.textContent.includes("Ракурс"));
els.seed.value = 524288;
els.seed.oninput();
assert(els.save.hidden);
els.random.onclick();
assert(!els.save.hidden);
els.crew.open = true;
els.crew.ontoggle();
assert.equal(els.fleet.children.length, 48);
els.fleet.children[47].onclick();
assert.equal(els.seed.value >> 15, 15);
assert(els.save.download.startsWith("studio-cats-20-"));
console.log("Offline prompts, seed limits and NFT downloads OK");
