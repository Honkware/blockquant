#!/usr/bin/env node
// Report active jobs from the BlockQuant control plane. Exits 1 if any jobs are in flight.
import * as controlPlane from '../src/services/controlPlane.js';
import { STOPPABLE_STATUS_QUERY } from '../src/utils/jobStatus.js';

const resp = await controlPlane.listJobs({
  status: STOPPABLE_STATUS_QUERY,
  limit: 100,
});
const live = resp?.jobs ?? [];

const age = (tsSec) => {
  if (!tsSec) return '0m';
  const ms = tsSec < 1e12 ? tsSec * 1000 : tsSec;
  const m = Math.max(0, Math.floor((Date.now() - ms) / 60000));
  return m < 60 ? `${m}m` : `${Math.floor(m / 60)}h${String(m % 60).padStart(2, '0')}`;
};

for (const j of live) {
  const variants = j.config?.variants?.length ? ` [${j.config.variants.join(', ')}]` : '';
  const prov = j.provider_selected || j.provider_requested || 'auto';
  console.log(
    `RUNNING  ${j.kind} ${j.id.slice(0, 8)} ${j.model_id}${variants} (${prov}), ${age(j.started_at || j.created_at)} in`
  );
}

if (!live.length) {
  console.log('nothing in flight; safe to restart');
  process.exit(0);
}
console.log(`\n${live.length} job(s) in flight on the control plane.`);
process.exit(1);
