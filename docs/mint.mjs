// Public gallery stays in preview mode. Configure a verified collection only on the mint host.
export const deployment = null;

export function enabled(config, origin) {
  return Boolean(config && origin === config.origin && origin.startsWith('https://')
    && !new URL(origin).hostname.endsWith('.github.io') && ['-239','-3'].includes(config.network)
    && /^[A-Za-z0-9_-]{48}$/.test(config.address));
}

export function order(scene, coat, query) {
  const any=scene===-1 && coat===-1;
  if (!Number.isInteger(scene) || (!any && scene < 0) || scene > 20 || scene === 5 ||
      !Number.isInteger(coat) || coat < -1 || coat > 2 || !(query instanceof Uint8Array) || query.length !== 8)
    throw Error('Invalid selection');
  // One ordinary TON cell, no index or CRC. Body is MINT:uint32, query:uint64, request:uint8.
  const request = any ? 255 : coat === -1 ? 128 + scene : scene * 3 + coat;
  const bytes = [0xb5,0xee,0x9c,0x72,1,1,1,1,0,15,0,0,26,0x4d,0x49,0x4e,0x54,...query,request];
  return btoa(String.fromCharCode(...bytes));
}

export function transaction(config, origin, account, scene, coat) {
  if (!enabled(config, origin) || !account?.address || account.chain !== config.network)
    throw Error('Unavailable collection or network');
  return {
    validUntil: Math.floor(Date.now()/1000)+300, network: config.network, from:account.address,
    messages:[{address:config.address, amount:'10000000000',
      payload:order(scene,coat,crypto.getRandomValues(new Uint8Array(8)))}]
  };
}
