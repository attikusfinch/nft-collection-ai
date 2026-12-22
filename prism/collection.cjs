// The build copies the shared collection builder alongside the Prism queue.
const { toNano } = require("@ton/core");
const { key, collection: build } = require("./variety.cjs");
const price = toNano("10");
const collection = (owner, generator) => build(owner, generator, price);
module.exports = { key, collection, price };
