const fs = require("node:fs");
const html = fs
  .readFileSync("template.html", "utf8")
  .replace("/*CATALOG*/", () => require("./catalog.cjs").toString())
  .replace("/*INFER*/", () => require("./infer.cjs").toString())
  .replace("/*PALETTE*/", () => require("./palette.cjs").toString())
  .replace("/*PNG*/", () => require("./indexed-png.cjs").toString())
  .replace("/*MODEL*/", () => fs.readFileSync("student.bin").toString("base64"))
  .replace("/*MINT*/", () =>
    JSON.stringify(
      [
        "mint",
        ...fs
          .readdirSync(".")
          .filter((n) => /^mint-\d+\.json$/.test(n))
          .map((n) => n.slice(0, -5)),
      ]
        .filter((name) => fs.existsSync(name + ".json"))
        .map((name) => require("./" + name + ".json"))
        .concat(
          fs.existsSync("series/report.json")
            ? require("./series/report.json")
            : [],
        ),
    ),
  );
fs.writeFileSync("play.html", html);
