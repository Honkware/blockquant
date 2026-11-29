import config from '../config.js';
import { getLogger } from '../logger.js';
import * as controlPlane from './controlPlane.js';

const log = getLogger('approval-notify');

const HOUR = 3_600_000;

function toMs(ts) {
  if (ts == null) return null;
  const n = Number(ts);
  if (!Number.isFinite(n)) return null;
  return n < 1e12 ? Math.round(n * 1000) : n;
}

export function cardUrl(job) {
  const channelId = job?.metadata?.channel_id ?? job?.channelId;
  const messageId = job?.metadata?.card_message_id ?? job?.cardMessageId;
  return channelId && messageId
    ? `https://discord.com/channels/${config.GUILD_ID}/${channelId}/${messageId}`
    : null;
}

/** Private admin-only quota/balance summary from GET /api/v1/health with admin token. */
export function formatAdminQuotaLine(health) {
  if (!health?.providers) return null;
  const parts = [];
  const colab = health.providers.colab;
  if (colab) {
    if (colab.balance != null) {
      const rate = colab.rate_per_hour != null ? `, ${Number(colab.rate_per_hour).toFixed(1)} CU/h` : '';
      parts.push(`Colab: ${Number(colab.balance).toFixed(1)} CU${rate}`);
    } else {
      parts.push(`Colab: ${colab.available ? 'available' : 'unavailable'}`);
    }
  }
  const rp = health.providers.runpod;
  if (rp) {
    if (rp.balance != null) {
      const rate = rp.rate_per_hour != null ? ` ($${Number(rp.rate_per_hour).toFixed(2)}/h)` : '';
      parts.push(`RunPod: $${Number(rp.balance).toFixed(2)}${rate}`);
    } else {
      parts.push(`RunPod: ${rp.available ? 'available' : 'unavailable'}`);
    }
  }
  return parts.length ? `Balances: ${parts.join(' | ')}` : null;
}

/** Best-effort DM to every admin; admins with closed DMs are skipped. */
export async function notifyAdmins(client, text) {
  await Promise.all(
    config.ADMIN_IDS.map((id) =>
      client.users
        .fetch(id)
        .then((u) => u.send(text))
        .catch((err) => log.debug(`could not DM admin ${id}: ${err.message}`))
    )
  );
}

/**
 * Filter pending requests older than `olderThan` and not reminded within `every`.
 * Accepts both API snake_case epoch-second jobs and legacy camelCase ms objects.
 */
export function stalePending(jobs, now, { olderThan = 6 * HOUR, every = 12 * HOUR } = {}) {
  const list = Array.isArray(jobs) ? jobs : Object.values(jobs ?? {});
  return list.filter((j) => {
    if (j.status !== controlPlane.JOB_STATUS.pending_approval) return false;
    const createdMs = toMs(j.created_at ?? j.createdAt) ?? now;
    const remindedMs = toMs(j.reminded_at ?? j.metadata?.reminded_at ?? j.remindedAt) ?? 0;
    return now - createdMs >= olderThan && now - remindedMs >= every;
  });
}

export async function remindPending(client, { now = Date.now() } = {}) {
  const resp = await controlPlane.listJobs({
    status: controlPlane.JOB_STATUS.pending_approval,
    stale: true,
    limit: 50,
  });
  const due = resp?.jobs ?? [];
  if (!due.length) return 0;

  const health = await controlPlane.getHealth({ admin: true }).catch(() => null);
  const quotaLine = formatAdminQuotaLine(health);

  const lines = due.map((j) => {
    const createdMs = toMs(j.created_at ?? j.createdAt) ?? now;
    const h = Math.max(1, Math.round((now - createdMs) / HOUR));
    const url = cardUrl(j);
    const modelId = j.model_id ?? j.modelId;
    const variants = j.config?.variants ?? j.variants ?? [];
    const sc = Boolean(j.config?.sc ?? j.sc);
    const who = j.requester_name || j.requester_id || j.username || j.userId || 'unknown';
    const provider = j.provider_selected || j.quote?.provider_selected || j.provider_requested || '';
    const fb = j.quote?.fallback_to_runpod ? ' [RunPod fallback]' : provider ? ` [${provider}]` : '';
    return `- \`${modelId}\` ${variants.join(', ')}${sc ? ' SC' : ''}${fb} by ${who}, waiting ${h}h${url ? `: ${url}` : ''}`;
  });

  const body = ['Still awaiting approval:', ...lines, quotaLine].filter(Boolean).join('\n');
  await notifyAdmins(client, body);

  const remindedSec = Math.floor(now / 1000);
  for (const j of due) {
    await controlPlane.patchJobMetadata(j.id, { reminded_at: remindedSec }).catch((err) => {
      log.warn(`could not persist reminded_at for ${j.id}: ${err.message}`);
    });
  }
  log.info(`reminded admins about ${due.length} pending request(s)`);
  return due.length;
}
