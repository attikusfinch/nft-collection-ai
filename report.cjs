const fs = require("fs");
const series = require("./series/report.json");
const render = require("./infer.cjs"),
  png = require("./indexed-png.cjs"),
  palette = require("./palette.cjs");
const weights = fs.readFileSync("student.bin");
const { scenes, light } = require("./catalog.cjs")();
const image = (bytes) =>
  "data:image/png;base64," + Buffer.from(bytes).toString("base64");
const groups = [
  {
    name: "Минты",
    items: series.map((r) => [
      image(fs.readFileSync("series/" + r.index + ".png")),
      "№" + r.index,
      r.seed,
    ]),
  },
];
for (const scene of [6, 3, 13, 7, 11, 16]) {
  const items = series.map((r) => {
    const theme = 3 * scene + (r.theme % 3),
      seed = (r.seed + 49152) % 524288;
    return [
      image(png(render(weights, theme, seed), palette(theme, light(seed)))),
      ["Белый", "Чёрный", "Рыжий"][theme % 3],
      seed,
    ];
  });
  groups.push({ name: scenes[scene][0], items });
}
const results = [
  require("./baseline/fast.json"),
  series[0],
  require("./baseline/vq.json"),
].map((r) => +r.fees);
const html = fs
  .readFileSync("report-template.html", "utf8")
  .replace("/*DATA*/", () => JSON.stringify({ groups, results }));
fs.writeFileSync("report.html", html);
