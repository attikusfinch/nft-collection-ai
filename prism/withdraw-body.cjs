// Offline payload only. The destination is the contract to withdraw from.
const { beginCell } = require("@ton/core");

function withdrawalBody(queryId) {
  return beginCell().storeUint(0x57495448, 32).storeUint(queryId, 64).endCell();
}

if (require.main === module) {
  const queryId = BigInt(process.argv[2] ?? Date.now());
  console.log(withdrawalBody(queryId).toBoc().toString("base64"));
}

module.exports = { withdrawalBody };
