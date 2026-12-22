import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import assert from 'node:assert/strict';
import {buildPlan} from './init.mjs';
import {decodeModel} from './w5-core.mjs';
export {MAX_BYTES,PAGE,walletFor,batches,signed} from './w5-core.mjs';
const file=path=>readFileSync(new URL(path,import.meta.url));
export async function loadModel(owner,chain){
  const t=JSON.parse(file('../docs/admin-data/plan.json'));
  const plan=buildPlan(t,{address:owner.toRawString(),chain});
  const bytes=file('../docs/admin-data/weights.boc');
  assert.equal(createHash('sha256').update(bytes).digest('hex'),plan.sha256);
  return decodeModel(plan,bytes);
}
