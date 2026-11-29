import config from '../config.js';
import { JOB_STATUS } from './controlPlane.js';

const S = JOB_STATUS;

const ICON = {
  [S.running]: '[running]',
  [S.queued]: '[queued]',
  [S.pending_approval]: '[pending]',
  [S.completed]: '[done]',
  [S.failed]: '[failed]',
  [S.stopped]: '[stopped]',
  [S.rejected]: '[rejected]',
  [S.cancelled]: '[cancelled]',
  [S.interrupted]: '[interrupted]',
};

const FINISHED = [S.completed, S.failed, S.stopped, S.rejected, S.cancelled, S.interrupted];

function toMs(t) {
  if (t == null) return 0;
  const n = Number(t);
  if (!Number.isFinite(n) || n <= 0) return 0;
  return n < 1e12 ? Math.round(n * 1000) : n;
}

const when = (t) => {
  const ms = toMs(t);
  return ms ? `<t:${Math.floor(ms / 1000)}:R>` : '';
};

function jobList(jobs) {
  if (Array.isArray(jobs)) return jobs;
  if (jobs && Array.isArray(jobs.jobs)) return jobs.jobs;
  return Object.values(jobs || {});
}

export function providerTag(job) {
  const p = String(
    job?.provider_selected ||
      job?.quote?.provider_selected ||
      job?.provider_requested ||
      job?.provider ||
      ''
  ).toLowerCase();
  if (p === 'colab') {
    const tier = job?.quote?.colab_tier || job?.quote?.gpu_name;
    return tier ? `Colab (${tier})` : 'Colab';
  }
  if (p === 'runpod') {
    return job?.quote?.fallback_to_runpod ? 'RunPod (fallback)' : 'RunPod';
  }
  return p || 'auto';
}

function linkFor(job) {
  const guild = config.GUILD_ID;
  if (!guild) return '';
  const meta = job?.metadata || {};
  const threadId = meta.thread_id ?? job?.threadId;
  if (threadId) {
    return ` · [thread](https://discord.com/channels/${guild}/${threadId})`;
  }
  const channelId = meta.channel_id ?? job?.channelId;
  const cardId = meta.card_message_id ?? job?.cardMessageId;
  if (channelId && cardId) {
    return ` · [card](https://discord.com/channels/${guild}/${channelId}/${cardId})`;
  }
  return '';
}

function describe(job) {
  const modelId = job.model_id ?? job.modelId ?? 'unknown';
  const cfg = job.config || {};
  if (job.kind === 'catbench') {
    const rev = cfg.revision ? `@${cfg.revision}` : '';
    return `\`${modelId}${rev}\` (catbench)`;
  }
  const variants = cfg.variants ?? job.variants ?? [];
  const sc = Boolean(cfg.sc ?? job.sc);
  const scLite = Boolean(cfg.sc_lite ?? job.scLite);
  const kind = sc ? (scLite ? ' · SCT' : ' · SC') : '';
  return `\`${modelId}\` ${variants.join(', ')}${kind}`;
}

function jobCostUsd(job) {
  if (job?.actualCost?.cost != null) return Number(job.actualCost.cost);
  if (job?.result?.cost_usd != null) return Number(job.result.cost_usd);
  if (Array.isArray(job?.runs) && job.runs.length) {
    const sum = job.runs.reduce((acc, r) => acc + Number(r.actual_cost_usd ?? 0), 0);
    if (sum > 0) return sum;
  }
  return null;
}

export function counts(jobs) {
  const out = {};
  for (const j of jobList(jobs)) {
    const k = j.status ?? 'unknown';
    out[k] = (out[k] ?? 0) + 1;
  }
  return out;
}

/** Running and waiting jobs, oldest first, as embed lines. */
export function activeLines(jobs) {
  const live = jobList(jobs)
    .filter((j) => [S.running, S.queued, S.pending_approval].includes(j.status))
    .sort((a, b) => toMs(a.created_at ?? a.createdAt) - toMs(b.created_at ?? b.createdAt));

  return live.map((j) => {
    const shortId = `\`${String(j.id || '').slice(0, 8)}\``;
    const requester = j.requester_id ?? j.userId;
    const who = requester ? `<@${requester}>` : j.requester_name || 'unknown';
    const since =
      j.status === S.pending_approval
        ? `asked ${when(j.created_at ?? j.createdAt)}`
        : `started ${when(j.started_at ?? j.approved_at ?? j.approvedAt ?? j.created_at ?? j.createdAt)}`;
    return `${ICON[j.status]} ${shortId} ${describe(j)} · ${providerTag(j)} · ${who} · ${since}${linkFor(j)}`;
  });
}

/** The last `limit` finished jobs, newest first, with provider, cost, and links. */
export function historyLines(jobs, limit = 10) {
  const ended = (j) =>
    toMs(
      j.completed_at ??
        j.completedAt ??
        j.failed_at ??
        j.failedAt ??
        j.stopped_at ??
        j.stoppedAt ??
        j.rejected_at ??
        j.rejectedAt ??
        j.updated_at ??
        j.updatedAt
    );

  return jobList(jobs)
    .filter((j) => FINISHED.includes(j.status))
    .sort((a, b) => ended(b) - ended(a))
    .slice(0, limit)
    .map((j) => {
      const shortId = `\`${String(j.id || '').slice(0, 8)}\``;
      const prov = providerTag(j);
      const costNum = jobCostUsd(j);
      const cost = costNum != null && costNum > 0 ? ` · $${costNum.toFixed(2)}` : '';
      return `${ICON[j.status] ?? '-'} ${shortId} ${describe(j)} · ${prov}${cost} · ${when(ended(j))}${linkFor(j)}`;
    });
}
