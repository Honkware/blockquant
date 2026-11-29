// Request, progress, result, and stop embeds for quantization jobs.
// Uniform dark, emoji-free layout. Never displays account balances or burn rates
// on public channel cards.
import { ActionRowBuilder, ButtonBuilder, ButtonStyle, EmbedBuilder } from 'discord.js';
import { truncate } from './format.js';
import { answerOf } from './svg.js';

export const COLOR = {
  request: 0x8957e5,
  running: 0x5865f2,
  done: 0x2ea043,
  partial: 0xd29922,
  failed: 0xda3633,
  idle: 0x888780,
};

const hf = (id) => `https://huggingface.co/${id}`;
const short = (id) => String(id).split('/').pop();
const toMs = (t) => {
  if (t == null) return null;
  const n = Number(t);
  if (!Number.isFinite(n)) return null;
  return n >= 1e9 && n < 1e12 ? Math.round(n * 1000) : n;
};
const rel = (t) => `<t:${Math.floor(toMs(t) / 1000)}:R>`;
const inline = (name, value) => ({ name, value: String(value), inline: true });
const block = (name, value) => ({ name, value: truncate(String(value), 1024), inline: false });

export const money = (v) => `$${Number(v).toFixed(2)}`;

/** "NVIDIA RTX PRO 6000 Blackwell Server Edition" -> "RTX PRO 6000". */
export function gpuName(id) {
  return String(id || '')
    .replace(/^NVIDIA\s+/, '')
    .replace(/^GeForce\s+/, '')
    .replace(/\s+Blackwell.*$/, '')
    .replace(/\s+(PCIe|SXM\d?)(-\d+GB)?$/, '')
    .trim();
}

export function duration(secs) {
  const m = Math.round(secs / 60);
  if (m < 1) return 'under a minute';
  const h = Math.floor(m / 60);
  const mm = m % 60;
  const unit = (n, w) => `${n} ${w}${n === 1 ? '' : 's'}`;
  if (!h) return unit(mm, 'minute');
  return mm ? `${unit(h, 'hour')} ${unit(mm, 'minute')}` : unit(h, 'hour');
}

/** 20 cells of 5%, in inline code so glyph widths hold on mobile. */
export function bar(pct) {
  const p = Math.max(0, Math.min(100, Math.round(pct || 0)));
  const n = Math.round(p / 5);
  return `\`${'█'.repeat(n)}${'░'.repeat(20 - n)}\` ${p}%`;
}

export function providerDisplay(jobOrQuote) {
  const q = jobOrQuote?.quote || jobOrQuote || {};
  const selected = String(
    jobOrQuote?.provider_selected || q.provider_selected || jobOrQuote?.provider || ''
  ).toLowerCase();
  const gpu = q.colab_tier || q.gpu_name || q.gpu_type;
  if (selected === 'colab') {
    return gpu ? `Colab (${gpuName(gpu)})` : 'Colab';
  }
  if (selected === 'runpod') {
    if (q.fallback_to_runpod) {
      return gpu ? `RunPod (${gpuName(gpu)}, fallback from Colab)` : 'RunPod (fallback from Colab)';
    }
    return gpu ? `RunPod (${gpuName(gpu)})` : 'RunPod';
  }
  return selected || 'Auto';
}

function normalizeJob(job) {
  const cfg = job?.config || {};
  const meta = job?.metadata || {};
  return {
    id: String(job?.id || ''),
    modelId: job?.model_id ?? job?.modelId ?? '',
    userId: job?.requester_id ?? job?.userId ?? '',
    variants: cfg.variants ?? job?.variants ?? [],
    createdAt: toMs(job?.created_at ?? job?.createdAt),
    startedAt: toMs(job?.started_at ?? job?.startedAt),
    approvedAt: toMs(job?.approved_at ?? job?.approvedAt),
    stoppedAt: toMs(job?.stopped_at ?? job?.stoppedAt),
    stoppedBy: job?.stopped_by ?? job?.stoppedBy ?? null,
    quote: job?.quote || null,
    provider_requested: job?.provider_requested ?? job?.provider ?? 'auto',
    provider_selected: job?.provider_selected ?? job?.quote?.provider_selected ?? null,
    card: meta.card ?? job?.card ?? {},
  };
}

function frame(color, title, url, job, at) {
  const e = new EmbedBuilder()
    .setColor(color)
    .setTitle(truncate(title, 256))
    .setFooter({ text: `Job ${String(job.id || '').slice(0, 8)}` });
  if (url) e.setURL(url);
  const ms = toMs(at);
  if (ms) e.setTimestamp(ms);
  return e;
}

export function errorLine(err) {
  const s = String(err || '').trim();
  let m;
  if (!s) return 'Unknown error';
  if ((m = /^cli exit (\d+)$/.exec(s))) return `The controller exited with code ${m[1]}`;
  if ((m = /^cli killed \((\w+)\)$/.exec(s))) return `The controller was killed (${m[1]})`;
  if ((m = /run_runpod_job\.py exited (\d+) with no uploads/.exec(s))) {
    return `The controller exited with code ${m[1]}`;
  }
  if ((m = /run_runpod_job\.py killed by (\w+) with no uploads/.exec(s))) {
    return `The controller was killed (${m[1]})`;
  }
  if (s === 'no upload URL seen') return 'Finished without uploading anything';
  return truncate(s.replace(/\s+/g, ' '), 300);
}

/** A link to the job's thread, beside whatever buttons the card keeps. */
export function threadRow(threadUrl, keep = []) {
  return new ActionRowBuilder().addComponents(
    ...keep,
    new ButtonBuilder().setStyle(ButtonStyle.Link).setLabel('Open thread').setURL(threadUrl)
  );
}

// Request card

/**
 * Public request card posted in the channel. Never includes account balances or burn rates.
 */
export function requestCard(rawJob, { state = 'pending', by = null, at = null } = {}) {
  const job = normalizeJob(rawJob);
  const c = job.card || {};
  const q = job.quote || {};
  const isRunpodFallback = Boolean(q.fallback_to_runpod || q.requires_runpod_spend_ack);
  const color =
    state === 'pending'
      ? isRunpodFallback
        ? COLOR.partial
        : COLOR.request
      : state === 'denied' || state === 'cancelled'
        ? COLOR.idle
        : COLOR.done;

  const e = frame(color, `Quantize ${short(job.modelId)}`, hf(job.modelId), job, job.createdAt);
  const providerVal = c.provider || providerDisplay(job);

  e.addFields(
    inline('Requested by', `<@${job.userId}>`),
    inline(job.variants.length > 1 ? 'Bitrates' : 'Bitrate', job.variants.join(', ')),
    inline('Provider', providerVal)
  );
  if (c.model) e.addFields(block('Model', c.model));
  if (c.gpu) e.addFields(inline('GPU', c.gpu));
  if (c.estimate) e.addFields(inline('Estimate', c.estimate));
  if (isRunpodFallback && state === 'pending') {
    const reason = q.fallback_reason || c.fallbackReason || 'Colab is unavailable for this job';
    const spendHint = c.estimate ? ` Estimated RunPod spend: ${c.estimate}.` : '';
    e.addFields(
      block(
        'RunPod spend fallback',
        `Fell back from Colab (${reason}).${spendHint} Approving will spend RunPod balance.`
      )
    );
  }
  if (state !== 'pending') {
    const who = state === 'started' ? job.userId : by;
    const label = {
      approved: 'Approved by',
      denied: 'Denied by',
      cancelled: 'Cancelled by',
      started: 'Started by',
    }[state];
    if (label && who) {
      e.addFields(inline(label, `<@${who}>${at ? ` ${rel(at)}` : ''}`));
    }
  }
  if (c.options) e.addFields(block('Options', c.options));
  if (c.community?.length) e.addFields(block('Already on HF', c.community.join('\n')));
  if (c.note && state === 'pending') e.addFields(block('Note', c.note));
  return e;
}

// Progress card

const SC_STAGE = {
  sc_trace: 'tracing',
  sc_rfn_probe: 'probing',
  sc_measure: 'measuring',
  sc_optimize: 'optimizing',
};

/** The status line rendered under a variant's progress bar. */
export function rowStatus(r) {
  switch (r.stage) {
    case 'Provisioning':
      return r.message || (r.provStep >= 4 ? 'Starting the quant' : r.provStep >= 2 ? 'Starting runtime' : 'Waiting for a GPU');
    case 'Bootstrapping':
      return r.message || 'Bootstrapping runtime';
    case 'Preempted':
      return r.message || 'Preempted; waiting to resume on another Colab account';
    case 'Resuming':
      return r.message || 'Resuming from checkpoint on next Colab account';
    case 'Queued':
      return r.message || 'Waiting';
    case 'Downloading':
      return r.dl ? `Downloading, ${r.dl.done.toFixed(1)} of ${r.dl.total.toFixed(1)} GB` : r.message || 'Downloading';
    case 'Calibrating':
      return `Self-calibration, ${SC_STAGE[r.scStage] || 'starting'}`;
    case 'Quantizing':
      if (!r.layer) return 'Quantizing';
      return `Layer ${r.layer} of ${r.layers}` + (r.etaAt ? `, done ${rel(r.etaAt)}` : '');
    case 'Measuring KL':
      return 'Measuring KL divergence';
    case 'Testing':
      return 'Running the test prompt';
    case 'Uploading':
      return 'Uploading';
    case 'Retrying':
      return `Retrying, ${String(r.message || '').replace(/(\d+)\/(\d+)/, '$1 of $2')}`;
    case 'Complete':
      return 'Done';
    case 'Failed':
      return `Failed: ${errorLine(r.error || r.message)}`;
    default:
      return r.stage || 'Working';
  }
}

export function progressCard(
  rawJob,
  { rows, startedAt, spent = null, estimate = null, providerLabel = null }
) {
  const job = normalizeJob(rawJob);
  const prov = providerLabel || providerDisplay(job);
  const desc = [prov ? `Provider: ${prov}` : null, `Started ${rel(startedAt)}`].filter(Boolean).join(' · ');
  const e = frame(COLOR.running, `Quantizing ${short(job.modelId)}`, hf(job.modelId), job, startedAt).setDescription(
    desc
  );
  for (const r of rows) {
    const name = `${r.label || `${r.variant} bpw`}${r.gpu ? ` on ${gpuName(r.gpu)}` : ''}`;
    e.addFields(block(name, `${bar(r.overall)}\n${rowStatus(r)}`));
  }
  const isColab = String(job.provider_selected || '').toLowerCase() === 'colab';
  if (!isColab && spent != null && Number(spent) > 0) {
    e.addFields(inline('Cost so far', money(spent)));
  }
  if (estimate) e.addFields(inline('Estimate', estimate));
  return e;
}

// Result card

function resultLine(r) {
  const pushed = Boolean(r.pushed ?? r.hf_repo_id);
  if (!pushed) return `Failed: ${errorLine(r.error)}`;
  const sizeGb = r.sizeGb ?? r.size_gb ?? r._size_gb;
  const kl = r.kl ?? r.kl_div;
  const url = r.treeUrl || r.url || r.hf_url || (r.hf_repo_id ? hf(r.hf_repo_id) : null);
  const facts = [
    sizeGb != null ? `${Number(sizeGb).toFixed(1)} GB` : null,
    kl != null ? `KL ${Number(kl).toFixed(4)}` : null,
    url ? `[repo](${url})` : null,
  ]
    .filter(Boolean)
    .join(', ');
  if (!r.sample) return facts;
  const answer = answerOf(r.sample);
  if (/<svg[\s\S]*?<\/svg>/i.test(answer)) return facts;
  if (!answer) return `${facts}\n> No answer within the token budget`;
  return `${facts}\n> ${truncate(answer.replace(/\s+/g, ' ').trim(), 200)}`;
}

const rowLabel = (r) => (r.drafter ? 'Drafter' : `${r.bpw ?? r.variant} bpw${r.donor ? ' donor' : ''}`);

export function resultCard(
  rawJob,
  { results, outcome, spend = null, startedAt = null, endedAt = Date.now(), collectionUrl = null }
) {
  const job = normalizeJob(rawJob);
  const kind = outcome.allDone ? 'done' : outcome.status === 'completed' ? 'partial' : 'failed';
  const title = { done: 'Quantized', partial: 'Partly quantized', failed: 'Failed to quantize' }[kind];
  const e = frame(COLOR[kind], `${title} ${short(job.modelId)}`, collectionUrl || hf(job.modelId), job, endedAt);
  const failedAll = kind === 'failed' && results.filter((r) => !r.donor && !r.drafter).length === 1;
  if (failedAll) {
    e.addFields(block('Error', errorLine(results.find((r) => !r.donor && !r.drafter).error)));
  } else {
    for (const r of results) e.addFields(block(rowLabel(r), resultLine(r)));
  }
  e.addFields(...closingFields({ job, spend, startedAt: toMs(startedAt), endedAt: toMs(endedAt) }));
  return e;
}

function closingFields({ job, spend, startedAt, endedAt }) {
  const out = [];
  const prov = providerDisplay(job);
  if (prov && prov !== 'Auto') out.push(inline('Provider', prov));
  const cards = [...new Set((spend?.pods || []).map((p) => gpuName(p.gpu)).filter(Boolean))];
  if (cards.length) out.push(inline('GPU', cards.join(', ')));
  if (startedAt != null && endedAt != null) {
    out.push(inline('Time', duration(Math.max(0, (endedAt - startedAt) / 1000))));
  }
  if (spend && spend.cost != null && (spend.cost > 0 || String(job?.provider_selected || '').toLowerCase() === 'runpod')) {
    out.push(inline('Cost', money(spend.cost)));
  }
  return out;
}

export function stoppedCard(rawJob, { where = null, spend = null, startedAt = null } = {}) {
  const job = normalizeJob(rawJob);
  const at = job.stoppedAt || Date.now();
  const e = frame(COLOR.idle, `Stopped ${short(job.modelId)}`, hf(job.modelId), job, at);
  if (job.stoppedBy) {
    e.addFields(block('Stopped by', `<@${job.stoppedBy}>${where ? ` ${where}` : ''}`));
  }
  e.addFields(
    ...closingFields({
      job,
      spend,
      startedAt: toMs(startedAt) ?? job.startedAt ?? job.approvedAt,
      endedAt: at,
    })
  );
  return e;
}
