import { getLogger } from '../logger.js';
import {
  MessageFlags,
  ActionRowBuilder,
  ButtonBuilder,
  ButtonStyle,
} from 'discord.js';
import config from '../config.js';
import * as hf from '../services/huggingface.js';
import * as controlPlane from '../services/controlPlane.js';
import * as embeds from '../utils/embeds.js';
import * as cards from '../utils/cards.js';
import { toUserMessage } from '../errors/taxonomy.js';
import { defaultHeadBits } from '../utils/archSupport.js';
import { answerOf, extractSvg, renderSvgToPng, sanitizeSvg } from '../utils/svg.js';
import { truncate } from '../utils/format.js';
import { isAdmin, isQuanter } from '../services/access.js';
import { findExl3Quants } from '../services/exl3Index.js';
import { cardUrl, formatAdminQuotaLine, notifyAdmins } from '../services/approvalNotify.js';
import { stopButtons } from './stop.js';

const log = getLogger('cmd:quant');
const MAX_VARIANTS = 12;

export const DONOR_FLOOR_BPW = 6;

export const BPW_PRESETS = {
  low: ['2.0', '2.5', '3.0', '3.5'],
  mid: ['4.0', '4.5', '5.0'],
  high: ['6.0', '8.0'],
  ladder: ['2.0', '2.5', '3.0', '3.5', '4.0', '5.0', '6.0'],
};

const BPW_AUTOCOMPLETE_CHOICES = [
  { name: 'low (2.0, 2.5, 3.0, 3.5)', value: 'low' },
  { name: 'mid (4.0, 4.5, 5.0)', value: 'mid' },
  { name: 'high (6.0, 8.0)', value: 'high' },
  { name: 'ladder (2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0)', value: 'ladder' },
  { name: '3.0 bpw', value: '3.0' },
  { name: '4.0 bpw', value: '4.0' },
  { name: '5.0 bpw', value: '5.0' },
  { name: '6.0 bpw', value: '6.0' },
];

function throttle(fn, ms = 4000) {
  let last = 0;
  let pending = null;
  const wrapped = (...args) => {
    const now = Date.now();
    if (now - last >= ms) {
      last = now;
      return fn(...args);
    }
    clearTimeout(pending);
    pending = setTimeout(() => {
      pending = null;
      last = Date.now();
      fn(...args);
    }, ms - (now - last));
  };
  wrapped.cancel = () => {
    clearTimeout(pending);
    pending = null;
  };
  return wrapped;
}

export function pendingButtons(jobId, { requiresRunpodAck = false } = {}) {
  return new ActionRowBuilder().addComponents(
    new ButtonBuilder()
      .setCustomId(`bq:approve:${jobId}`)
      .setLabel(requiresRunpodAck ? 'Approve (RunPod)' : 'Approve')
      .setStyle(ButtonStyle.Success),
    new ButtonBuilder()
      .setCustomId(`bq:deny:${jobId}`)
      .setLabel('Deny')
      .setStyle(ButtonStyle.Danger),
    new ButtonBuilder()
      .setCustomId(`bq:cancel:${jobId}`)
      .setLabel('Cancel')
      .setStyle(ButtonStyle.Secondary)
  );
}

export function retryButtons(jobId, failed, variants) {
  const some = failed.length && failed.length < variants.length;
  const rawLabel = some ? `Retry ${failed.join(', ')}` : 'Retry';
  const label = rawLabel.length <= 80 ? rawLabel : `Retry ${failed.length} failed`;
  return new ActionRowBuilder().addComponents(
    new ButtonBuilder()
      .setCustomId(`bq:retry:${jobId}`)
      .setLabel(label)
      .setStyle(ButtonStyle.Secondary)
  );
}

export async function autocompleteQuant(interaction) {
  const focused = interaction.options.getFocused(true);
  if (focused?.name !== 'bpw') {
    return interaction.respond([]);
  }
  const typed = String(focused.value || '').trim().toLowerCase();
  const hits = BPW_AUTOCOMPLETE_CHOICES.filter(
    (c) => !typed || c.value.includes(typed) || c.name.toLowerCase().includes(typed)
  ).slice(0, 25);
  return interaction.respond(hits);
}

export function donorBitrateFor(targetBpw) {
  const t = Number(targetBpw);
  if (!Number.isFinite(t)) throw new TypeError(`Invalid target bpw: ${targetBpw}`);
  const half = Math.ceil(t * 2) / 2;
  return Math.min(8, Math.max(DONOR_FLOOR_BPW, half)).toFixed(1);
}

export function expandBpw(input) {
  const out = [];
  for (const tok of String(input)
    .split(',')
    .map((t) => t.trim().toLowerCase())
    .filter(Boolean)) {
    out.push(...(BPW_PRESETS[tok] ?? [tok]));
  }
  return [...new Set(out)];
}

/** Normalize control-plane result outputs into card-friendly records. */
export function normalizeOutputs(outputs, fallbackVariants = [], jobError = null) {
  const list = Array.isArray(outputs) ? outputs : [];
  if (list.length) {
    return list.map((o) => ({
      variant: String(o.variant ?? o.bpw ?? ''),
      bpw: o.bpw ?? o.variant,
      pushed: Boolean(o.pushed ?? o.hf_repo_id),
      hf_repo_id: o.hf_repo_id || null,
      url: o.url || o.hf_url || (o.hf_repo_id ? `https://huggingface.co/${o.hf_repo_id}` : null),
      treeUrl: o.treeUrl || null,
      sizeGb: o.sizeGb ?? o.size_gb ?? o._size_gb ?? null,
      kl: o.kl ?? o.kl_div ?? null,
      sample: o.sample || null,
      error: o.error || null,
      donor: Boolean(o.donor),
      drafter: Boolean(o.drafter),
      podCost: o.podCost || null,
    }));
  }
  return fallbackVariants.map((v) => ({
    variant: String(v),
    bpw: v,
    pushed: false,
    error: jobError || 'Quantization failed',
  }));
}

export function jobOutcome(variants, results) {
  const asked = new Set(variants.map(String));
  const label = (r) => String(r.variant ?? r.bpw);
  const pushedOf = (r) => Boolean(r.pushed ?? r.hf_repo_id);
  const wanted = (r) => !r.donor && !r.drafter && asked.has(label(r));
  const requested = results.filter(wanted);
  const failed = requested.filter((r) => !pushedOf(r));
  const extras = results.filter((r) => !wanted(r) && pushedOf(r));
  return {
    status: requested.length && failed.length === requested.length ? 'failed' : 'completed',
    allDone: requested.length > 0 && failed.length === 0,
    failed: failed.map(label),
    reason: failed.map((r) => r.error).find(Boolean) || null,
    extras: extras.map((r) => r.url || r.hf_url || r.hf_repo_id || label(r)),
  };
}

/** Compute spend summary from either normalized results or control-plane job runs. */
export function jobSpend(resultsOrJob) {
  if (!resultsOrJob) return null;
  if (!Array.isArray(resultsOrJob)) {
    const runs = Array.isArray(resultsOrJob.runs) ? resultsOrJob.runs : [];
    if (!runs.length) return null;
    const pods = runs
      .filter((r) => r.gpu_type || r.actual_cost_usd != null)
      .map((r) => ({
        gpu: r.gpu_type || 'GPU',
        cloud: r.cloud_type || r.provider || '',
        cost: Number(r.actual_cost_usd ?? r.estimated_cost_usd ?? 0),
      }));
    if (!pods.length) return null;
    const cost = pods.reduce((a, p) => a + p.cost, 0);
    const cardNames = [...new Set(pods.map((p) => `${p.gpu} (${String(p.cloud).toLowerCase()})`))].join(', ');
    return { cost, cards: cardNames, pods };
  }
  const pods = resultsOrJob.flatMap((r) => r.podCost?.pods || []);
  if (!pods.length) return null;
  const cardNames = [...new Set(pods.map((p) => `${p.gpu} (${String(p.cloud || '').toLowerCase()})`))].join(', ');
  return { cost: pods.reduce((a, p) => a + p.cost, 0), cards: cardNames, pods };
}

export function modelLine({ paramsB = null, params_b = null, isMoe = false, is_moe = false, hasVision = false, has_vision = false, sizeGb = 0, size_gb = 0, subfolder = null }) {
  const pb = paramsB ?? params_b;
  const moe = Boolean(isMoe || is_moe);
  const vis = Boolean(hasVision || has_vision);
  const gb = sizeGb || size_gb || 0;
  const kind = moe ? 'MoE' : 'dense';
  const head = pb ? `${pb}B ${kind}` : kind === 'MoE' ? 'MoE' : 'Dense';
  return (
    `${head}${vis ? ' with vision' : ''}` +
    (gb ? `, ${Number(gb).toFixed(1)} GB` : '') +
    (subfolder ? `, from ${subfolder}/` : '')
  );
}

export function optionsLine(j) {
  const cfg = j?.config || j || {};
  const o = [];
  const sc = Boolean(cfg.sc);
  const scLite = Boolean(cfg.sc_lite ?? cfg.scLite);
  const donorRepo = cfg.donor_repo ?? cfg.donorRepo;
  const donorBpw = cfg.donor_bpw ?? cfg.donorBpw;
  const headBits = cfg.head_bits ?? cfg.headBits;
  const visionBits = cfg.vision_bits ?? cfg.visionBits;
  const codebook = cfg.codebook;
  const mtpBits = cfg.mtp_bits ?? cfg.mtpBits;
  const ngramBits = cfg.ngram_bits ?? cfg.ngramBits;
  const hq = cfg.hq;
  const draftModel = cfg.draft_model ?? cfg.draftModel;
  const gpuCount = cfg.gpu_count ?? cfg.gpuCount ?? 1;
  const minVram = cfg.min_vram ?? cfg.minVram ?? 24;
  const testPrompt = cfg.test_prompt ?? cfg.testPrompt;
  const alreadyUploaded = cfg.already_uploaded ?? cfg.alreadyUploaded;

  if (sc) {
    o.push(scLite ? 'Self-calibration, trace only' : 'Self-calibration');
    o.push(donorRepo ? `Donor ${donorRepo}` : donorBpw ? `Builds a ${donorBpw} bpw donor first` : 'Auto donor');
  }
  if (headBits != null) o.push(`Head ${headBits} bits`);
  if (visionBits != null) o.push(`Vision ${visionBits} bits`);
  if (codebook && codebook !== config.CODEBOOK && codebook !== 'auto') o.push(`Codebook ${codebook}`);
  if (mtpBits != null) o.push(`MTP ${mtpBits} bits`);
  if (ngramBits != null) o.push(`N-gram ${ngramBits} bits`);
  if (hq) o.push(`HQ ${hq}`);
  if (draftModel) o.push(`Drafter ${draftModel}`);
  if (gpuCount > 1) o.push(`${gpuCount} GPUs`);
  if (minVram > 24) o.push(`At least ${minVram} GB of VRAM`);
  if (testPrompt) o.push('Test prompt');
  if (alreadyUploaded?.length) o.push(`Reuses ${alreadyUploaded.join(', ')}`);
  return o.join('\n') || null;
}

export function quoteFacts(q) {
  if (!q) return { provider: null, gpu: null, estimate: null, fallbackReason: null };
  const selected = String(q.provider_selected || '').toLowerCase();
  const provider = cards.providerDisplay(q);

  if (selected === 'colab') {
    const lowH = q.low_hours != null ? Number(q.low_hours) : null;
    const highH = q.high_hours != null ? Number(q.high_hours) : null;
    const est =
      lowH != null && highH != null && highH > 0
        ? `Colab CU (~${lowH.toFixed(1)}-${highH.toFixed(1)}h)`
        : 'Colab CU';
    const gpu = q.colab_tier || q.gpu_name || q.gpu_type || null;
    return { provider, gpu: gpu ? cards.gpuName(gpu) : null, estimate: est, fallbackReason: null };
  }

  const low = q.low_usd ?? q.low;
  const high = q.high_usd ?? q.high;
  let estimate = null;
  if (low != null && high != null) {
    estimate = high > low * 1.15 ? `${cards.money(low)} to ${cards.money(high)}` : cards.money(low);
  }
  const gpuRaw = q.gpu_name || q.gpu_type || q.best?.name || null;
  const klRaw = q.kl_gpu_type || q.klPod?.pod?.name || null;
  const kl = klRaw ? `, KL on ${cards.gpuName(klRaw)}` : '';
  return {
    provider,
    gpu: gpuRaw ? `${cards.gpuName(gpuRaw)}${kl}` : null,
    estimate,
    fallbackReason: q.fallback_reason || null,
  };
}

export function whereNow(rows) {
  const r =
    rows.find((x) => x.stage === 'Quantizing' && x.layer) ||
    rows.find((x) => !['Complete', 'Failed'].includes(x.stage));
  if (!r) return null;
  if (r.stage === 'Quantizing' && r.layer) return `at layer ${r.layer} of ${r.layers}`;
  return (
    {
      Downloading: 'while downloading',
      Calibrating: 'during self-calibration',
      'Measuring KL': 'during the KL eval',
      Uploading: 'while uploading',
      Bootstrapping: 'while bootstrapping runtime',
      Preempted: 'while awaiting Colab preemption resume',
      Resuming: 'while resuming from checkpoint',
      Provisioning: 'before the quant started',
    }[r.stage] || null
  );
}

async function dmAdminsForApproval(client, job, cardMessageId, channelId) {
  const url = cardUrl({ metadata: { channel_id: channelId, card_message_id: cardMessageId } });
  const cfg = job.config || {};
  const q = job.quote || {};
  const variants = cfg.variants || [];
  const scTag = cfg.sc ? (cfg.sc_lite ? ' SC (trace)' : ' SC') : '';
  const est = job.metadata?.card?.estimate ? ` (est. ${job.metadata.card.estimate})` : '';
  const prov = cards.providerDisplay(job);
  const fallbackNote = q.fallback_to_runpod
    ? `\nRunPod fallback: ${q.fallback_reason || 'Colab unavailable'} (approving spends RunPod balance)`
    : '';
  const health = await controlPlane.getHealth({ admin: true }).catch(() => null);
  const quotaLine = formatAdminQuotaLine(health);
  const lines = [
    `\`${job.model_id}\` ${variants.join(', ')}${scTag} [${prov}] from ${job.requester_name || job.requester_id} is awaiting approval${est}: ${url}`,
    fallbackNote.trim(),
    quotaLine,
  ].filter(Boolean);
  await notifyAdmins(client, lines.join('\n'));
}

export async function handleQuant(interaction) {
  await interaction.deferReply({ flags: MessageFlags.Ephemeral });

  const editReply = interaction.editReply.bind(interaction);
  interaction.editReply = (payload) => {
    const title = payload?.embeds?.[0]?.data?.title;
    if (title) log.info(`/quant ${interaction.options.getString('url')} by ${interaction.user.username}: ${title}`);
    return editReply(payload);
  };

  const urlInput = interaction.options.getString('url', true);
  const bpwInput = interaction.options.getString('bpw', true);
  const providerOpt = interaction.options.getString('provider');
  const testPrompt = (interaction.options.getString('prompt') || '').trim().slice(0, 1000) || null;
  const codebook = interaction.options.getString('codebook') || config.CODEBOOK;
  const scMode = interaction.options.getString('sc_mode');
  const sc = (interaction.options.getBoolean('sc') ?? false) || !!scMode;
  const scLite = sc && scMode === 'trace';
  const mtpBits = interaction.options.getNumber('mtp_bits');
  const ngramBits = interaction.options.getInteger('ngram_bits');
  const hqOpt = interaction.options.getInteger('hq');
  const hq = hqOpt ?? (scLite ? 2 : null);
  const draftInput = (interaction.options.getString('draft_model') || '').trim();
  const gpuCount = interaction.options.getInteger('gpu_count') || 1;
  const visionBits = interaction.options.getInteger('vision_bits');
  const subfolderOpt = (interaction.options.getString('subfolder') || '').trim().replace(/^\/+|\/+$/g, '');
  const headBits = interaction.options.getInteger('head_bits');
  const userId = interaction.user.id;

  // Validate BPW list locally before calling the control plane.
  let variants = expandBpw(bpwInput);
  if (variants.length === 0) {
    return interaction.editReply({
      embeds: [embeds.error('Invalid Variants', 'Provide comma-separated values, e.g. `3.0,4.0,5.0`')],
    });
  }
  const unknown = variants.filter((t) => Number.isNaN(Number(t)));
  if (unknown.length) {
    return interaction.editReply({
      embeds: [
        embeds.error(
          'Invalid BPW',
          `Not a number or a preset: ${unknown.join(', ')}. Presets: ` +
            Object.entries(BPW_PRESETS)
              .map(([k, v]) => `\`${k}\` (${v.join(', ')})`)
              .join(', ')
        ),
      ],
    });
  }

  let bpws = [...new Set(variants.map((s) => parseFloat(s)).filter((n) => !Number.isNaN(n)))];
  if (bpws.length === 0) {
    return interaction.editReply({
      embeds: [embeds.error('Invalid BPW', 'Provide comma-separated numbers, e.g. `3.0,4.0,5.0`')],
    });
  }
  if (bpws.length > MAX_VARIANTS) {
    return interaction.editReply({
      embeds: [embeds.error('Too Many Variants', `At most ${MAX_VARIANTS} variants per job (got ${bpws.length}).`)],
    });
  }
  const invalid = bpws.filter((b) => b < 1 || b > 8);
  if (invalid.length) {
    return interaction.editReply({
      embeds: [embeds.error('BPW Out of Range', `Values must be between 1-8. Got: ${invalid.join(', ')}`)],
    });
  }
  variants = bpws.map((b) => (Number.isInteger(b) ? b.toFixed(1) : String(b)));

  if (visionBits != null && visionBits > 8 && visionBits !== 16) {
    return interaction.editReply({
      embeds: [embeds.error('Invalid vision bits', 'Vision bits must be 1-8, or 16 to copy the tower unquantized.')],
    });
  }
  if (headBits != null && headBits > 8 && headBits !== 16) {
    return interaction.editReply({
      embeds: [embeds.error('Invalid head bits', 'Head bits must be 1-8, or 16 to leave the head unquantized.')],
    });
  }
  if (
    mtpBits != null &&
    !(Number.isInteger(mtpBits) && (mtpBits <= 8 || mtpBits === 16)) &&
    ![1.5, 2.5, 3.5].includes(mtpBits)
  ) {
    return interaction.editReply({
      embeds: [embeds.error('Invalid MTP bits', 'MTP bits must be 1-8, 1.5, 2.5, 3.5, or 16.')],
    });
  }
  if (sc && headBits == null) {
    return interaction.editReply({
      embeds: [
        embeds.error(
          'Self-calibration needs head bits',
          'Pass `head_bits` (1-8, or 16) when self-calibration is enabled.'
        ),
      ],
    });
  }

  let modelId;
  try {
    modelId = hf.parseModelId(urlInput);
  } catch {
    return interaction.editReply({
      embeds: [embeds.error('Invalid Model', 'Provide a valid HuggingFace URL or `org/model` ID.')],
    });
  }

  await interaction.editReply({
    embeds: [embeds.info('Running pre-flight checks...', 'Checking model metadata, architecture, and provider quote...')],
  });

  const settings = await controlPlane.getSettings().catch(() => ({}));
  const provider = providerOpt || settings.default_provider || 'auto';

  let flight;
  try {
    flight = await controlPlane.preflight({
      model_id: urlInput,
      subfolder: subfolderOpt,
      hf_org: config.HF_ORG,
      variants,
      sc,
    });
  } catch (err) {
    log.error('Preflight failed', { error: err.message, userId });
    return interaction.editReply({ embeds: [embeds.error('Pre-flight Failed', toUserMessage(err))] });
  }

  if (!flight.exists) {
    return interaction.editReply({
      embeds: [embeds.error('Model Not Found', `\`${modelId}\` does not exist or is not accessible.`)],
    });
  }
  if (flight.access_denied) {
    return interaction.editReply({
      embeds: [embeds.error('Access Denied', flight.error || `No access to gated model \`${modelId}\`.`)],
    });
  }
  if (flight.arch_supported === false) {
    return interaction.editReply({
      embeds: [embeds.error('Unsupported Architecture', flight.error || `Architecture \`${flight.arch}\` is not supported.`)],
    });
  }
  if (flight.can_write === false) {
    return interaction.editReply({
      embeds: [embeds.error('Token Error', flight.error || 'The server HF token does not have write permissions.')],
    });
  }

  const effHeadBits = sc ? headBits ?? flight.default_head_bits ?? defaultHeadBits() : headBits;
  const towerBits =
    visionBits !== null && visionBits === flight.default_vision_bits ? null : visionBits;
  const subfolder = subfolderOpt || flight.subfolder || '';

  let draftModel = null;
  if (draftInput) {
    try {
      draftModel = hf.parseModelId(draftInput);
      const df = await controlPlane.preflight({ model_id: draftModel });
      if (!df.exists || df.arch_supported === false) {
        throw new Error(df.error || `Unsupported draft model ${draftModel}`);
      }
    } catch (err) {
      return interaction.editReply({
        embeds: [embeds.error('Drafter not usable', `\`${draftInput}\`: ${toUserMessage(err)}`)],
      });
    }
  }

  const donorRepo = sc ? flight.donor_repo || null : null;
  const donorBpw = sc && !donorRepo ? donorBitrateFor(Math.max(...bpws)) : null;

  let quote;
  try {
    quote = await controlPlane.quote({
      model_id: flight.model_id || modelId,
      variants,
      provider,
      size_gb: flight.size_gb,
      params_b: flight.params_b,
      is_moe: flight.is_moe,
      sc,
      sc_lite: scLite,
      head_bits: effHeadBits,
      vision_bits: towerBits,
      mtp_bits: mtpBits,
      ngram_bits: ngramBits,
      hq,
      gpu_count: gpuCount,
      subfolder,
      hf_org: config.HF_ORG,
      check_existing: true,
      needs_donor: !!donorBpw,
      donor_bpw: donorBpw,
    });
  } catch (err) {
    return interaction.editReply({ embeds: [embeds.error('Quote Failed', err?.detail || toUserMessage(err))] });
  }

  const realConflicts = (quote.conflicts || []).filter((c) => c.reason !== 'config_missing');
  if (realConflicts.length) {
    const first = realConflicts[0];
    const msg = String(first.reason || '').includes('vision_tower_differs')
      ? `\`${first.repo_id}\` has an fp16 vision tower that differs from the current default. Pass \`vision_bits:16\` or \`vision_bits:6\`.`
      : `\`${first.repo_id}\` was quantized with different settings (${first.reason || 'settings mismatch'}).`;
    return interaction.editReply({ embeds: [embeds.error('Existing Repo Conflict', msg)] });
  }

  const variantsToRun = quote.variants_to_run?.length ? quote.variants_to_run : variants;
  const alreadyUploaded = quote.already_uploaded || [];
  if (quote.variants_to_run && quote.variants_to_run.length === 0 && alreadyUploaded.length > 0) {
    return interaction.editReply({
      embeds: [
        embeds.success(
          'Already Quantized',
          `Matching uploads already exist for all requested BPWs: ${alreadyUploaded.join(', ')}`
        ),
      ],
    });
  }

  if (provider === 'colab' && !quote.eligible) {
    return interaction.editReply({
      embeds: [
        embeds.error(
          'Colab Unavailable',
          quote.fallback_reason || quote.error || 'This model cannot run on Colab right now.'
        ),
      ],
    });
  }

  // Never disclose raw account balances in the public/user-facing error message.
  if (quote.insufficient_balance) {
    return interaction.editReply({
      embeds: [
        embeds.error(
          'Insufficient RunPod balance',
          'Insufficient RunPod balance for this estimate. Ask an admin to check `/diag` or try Colab.'
        ),
      ],
    });
  }

  const admin = isAdmin(userId);
  let quanter = !admin && (await isQuanter(interaction.member));
  const requiresRunpodAck = Boolean(
    quote.requires_runpod_spend_ack ||
      (provider === 'auto' && String(quote.provider_selected || '').toLowerCase() === 'runpod')
  );
  // Never allow a quanter to silently start a paid RunPod fallback without admin acknowledgement.
  if (quanter && requiresRunpodAck) {
    quanter = false;
  }

  const ourOrgs = config.LEDGER_ORGS.map((o) => `${o.toLowerCase()}/`);
  const community = await Promise.race([
    findExl3Quants(flight.model_id || modelId),
    new Promise((r) => setTimeout(() => r([]), 5000)),
  ])
    .then((qs) =>
      qs.filter(
        (x) =>
          x.bpw != null &&
          !ourOrgs.some((o) => x.id.toLowerCase().startsWith(o)) &&
          bpws.some((b) => Math.abs(x.bpw - b) < 0.051)
      )
    )
    .catch(() => []);

  const cardFacts = {
    model: modelLine({ ...flight, subfolder }),
    ...quoteFacts(quote),
    options: optionsLine({
      sc,
      scLite,
      donorRepo,
      donorBpw,
      headBits: effHeadBits,
      visionBits: towerBits,
      codebook,
      mtpBits,
      ngramBits,
      hq,
      draftModel,
      gpuCount,
      testPrompt,
      alreadyUploaded,
    }),
    community: community
      .slice(0, 3)
      .map((x) => `[${x.id}](https://huggingface.co/${x.id})`)
      .concat(community.length > 3 ? [`${community.length - 3} more, see \`/quants\``] : []),
    note: settings.paused ? 'The bot is paused. Approval waits for `/resume`.' : null,
  };

  let job;
  try {
    job = await controlPlane.createJob({
      kind: 'quant',
      model_id: flight.model_id || modelId,
      variants: variantsToRun,
      provider,
      requester_id: userId,
      requester_name: interaction.user.username,
      is_quanter: quanter,
      is_admin: admin,
      auto_start: false,
      ack_runpod_spend: false,
      subfolder,
      revision: flight.revision || '',
      hf_org: config.HF_ORG,
      codebook,
      sc,
      sc_lite: scLite,
      head_bits: effHeadBits,
      vision_bits: towerBits,
      mtp_bits: mtpBits,
      ngram_bits: ngramBits,
      hq,
      draft_model: draftModel,
      donor_repo: donorRepo,
      donor_bpw: donorBpw,
      gpu_count: gpuCount,
      size_gb: flight.size_gb || 0,
      params_b: flight.params_b,
      is_moe: !!flight.is_moe,
      test_prompt: testPrompt,
      already_uploaded: alreadyUploaded,
      metadata: {
        channel_id: interaction.channelId,
        card: cardFacts,
      },
    });
  } catch (err) {
    const detail = err?.detail || toUserMessage(err);
    const title = err?.status === 409 ? 'Request Blocked' : 'Could Not Create Job';
    return interaction.editReply({ embeds: [embeds.error(title, detail)] });
  }

  const effectiveQuote = job.quote || quote;
  const effectiveRequiresRunpodAck = Boolean(
    effectiveQuote.requires_runpod_spend_ack ||
      (provider === 'auto' && String(effectiveQuote.provider_selected || '').toLowerCase() === 'runpod')
  );
  const effectiveCardFacts = {
    ...cardFacts,
    ...quoteFacts(effectiveQuote),
  };
  const jobForCard = {
    ...job,
    quote: effectiveQuote,
    metadata: {
      ...(job.metadata || {}),
      channel_id: interaction.channelId,
      card: effectiveCardFacts,
    },
  };

  const startedImmediately = job.status === controlPlane.JOB_STATUS.queued;
  const posted = await interaction.channel.send({
    embeds: [
      cards.requestCard(jobForCard, {
        state: startedImmediately ? 'started' : 'pending',
        at: startedImmediately ? Date.now() : null,
      }),
    ],
    components: [
      startedImmediately
        ? stopButtons(job.id)
        : pendingButtons(job.id, { requiresRunpodAck: effectiveRequiresRunpodAck }),
    ],
  });

  await controlPlane
    .patchJobMetadata(job.id, {
      channel_id: interaction.channelId,
      card_message_id: posted.id,
      card: effectiveCardFacts,
    })
    .catch((err) => log.warn(`Could not persist card_message_id for ${job.id}: ${err.message}`));

  if (startedImmediately) {
    await interaction.editReply({
      embeds: [
        embeds.success(
          'Request started',
          'Your quantization is starting; watch the thread. `/stop` or the Stop button ends it.'
        ),
      ],
    });
    attachJobStream({
      client: interaction.client,
      job: {
        ...jobForCard,
        metadata: {
          ...(jobForCard.metadata || {}),
          channel_id: interaction.channelId,
          card_message_id: posted.id,
        },
      },
      channel: interaction.channel,
      onThread: (t) =>
        posted
          .edit({ components: [cards.threadRow(t.url, stopButtons(job.id).components)] })
          .catch(() => {}),
    }).catch((err) => {
      log.error(`Failed to attach SSE stream for quanter job ${job.id}`, { error: err.message });
    });
    return;
  }

  dmAdminsForApproval(interaction.client, jobForCard, posted.id, interaction.channelId).catch(() => {});

  await interaction.editReply({
    embeds: [
      embeds.success(
        'Request submitted',
        effectiveRequiresRunpodAck
          ? 'Posted for admin approval (fell back from Colab to RunPod; admin must confirm RunPod spend).'
          : 'Your quantization request was posted for admin approval. You can cancel it before approval.'
      ),
    ],
  });
}

function createProgressState(variants, initialProvider) {
  const rows = new Map();
  for (const v of variants) {
    rows.set(String(v), {
      variant: String(v),
      stage: 'Provisioning',
      overall: 0,
      provStep: 1,
      gpu: null,
      dl: null,
      scStage: null,
      layer: null,
      layers: null,
      etaAt: null,
      message: null,
      error: null,
    });
  }
  return {
    rows,
    providerLabel: initialProvider,
    spent: null,
  };
}

function applyStreamEvent(state, ev) {
  const kind = ev?.kind || ev?.event || '';
  const stage = ev?.stage || ev?.payload?.stage || '';
  const payload = ev?.payload && typeof ev.payload === 'object' ? ev.payload : ev || {};
  const variant = payload.variant != null ? String(payload.variant) : null;

  const targetRows = () => {
    if (variant && state.rows.has(variant)) return [state.rows.get(variant)];
    return [...state.rows.values()].filter((r) => !['Complete', 'Failed'].includes(r.stage));
  };

  if (payload.cost_usd != null && Number.isFinite(Number(payload.cost_usd))) {
    state.spent = Number(payload.cost_usd);
  }
  if (payload.gpu_type) {
    for (const r of targetRows()) r.gpu = payload.gpu_type;
  }

  if (kind === 'lifecycle') {
    if (stage === 'provisioning') {
      for (const r of targetRows()) {
        r.stage = 'Provisioning';
        r.provStep = 1;
        r.message = payload.msg || 'Waiting for a GPU';
      }
    } else if (stage === 'bootstrapping') {
      for (const r of targetRows()) {
        r.stage = 'Bootstrapping';
        r.overall = Math.max(r.overall, 5);
        r.message = payload.msg || 'Bootstrapping runtime';
      }
    } else if (stage === 'running') {
      for (const r of targetRows()) {
        if (r.stage === 'Provisioning' || r.stage === 'Bootstrapping') {
          r.stage = 'Provisioning';
          r.provStep = 4;
          r.message = payload.msg || 'Starting runner';
        }
      }
    } else if (stage === 'preempted') {
      for (const r of targetRows()) {
        r.stage = 'Preempted';
        r.message = payload.msg || 'Preempted; waiting to resume on another Colab account';
      }
    } else if (stage === 'resuming') {
      for (const r of targetRows()) {
        r.stage = 'Resuming';
        r.message = payload.msg || 'Resuming from checkpoint on next Colab account';
      }
    }
    return;
  }

  if (kind === 'status' && payload.status === controlPlane.JOB_STATUS.interrupted) {
    for (const r of targetRows()) {
      r.stage = 'Preempted';
      r.message = payload.error || payload.msg || 'Interrupted; waiting to stop or retry';
    }
    return;
  }

  if (stage === 'checkpoint') {
    // Do not clobber active quantize layer progress with background checkpoint syncs.
    return;
  }

  if (stage === 'download') {
    for (const r of targetRows()) {
      r.stage = 'Downloading';
      if (payload.pct != null) r.overall = Math.max(r.overall, Math.round(Number(payload.pct) * 0.15));
      r.message = payload.msg || 'Downloading weights';
    }
    return;
  }

  if (stage.startsWith('sc:')) {
    const scStage = stage.slice(3);
    for (const r of targetRows()) {
      r.stage = 'Calibrating';
      r.scStage = scStage;
      if (payload.pct != null) r.overall = Math.max(r.overall, Math.min(50, 15 + Math.round(Number(payload.pct) * 0.35)));
      r.message = payload.msg || null;
    }
    return;
  }

  if (stage === 'quantize') {
    for (const r of targetRows()) {
      r.stage = 'Quantizing';
      if (payload.layer != null) r.layer = Number(payload.layer);
      if (payload.layers != null) r.layers = Number(payload.layers);
      if (payload.eta_s != null && Number(payload.eta_s) > 0) {
        r.etaAt = Date.now() + Number(payload.eta_s) * 1000;
      }
      if (payload.pct != null) {
        r.overall = Math.max(r.overall, Math.min(88, 20 + Math.round(Number(payload.pct) * 0.68)));
      }
    }
    return;
  }

  if (stage === 'kl') {
    for (const r of targetRows()) {
      r.stage = 'Measuring KL';
      r.overall = Math.max(r.overall, 90);
    }
    return;
  }

  if (stage === 'testing') {
    for (const r of targetRows()) {
      r.stage = 'Testing';
      r.overall = Math.max(r.overall, 93);
    }
    return;
  }

  if (stage === 'upload') {
    for (const r of targetRows()) {
      if (kind === 'stage_done') {
        r.stage = 'Complete';
        r.overall = 100;
      } else {
        r.stage = 'Uploading';
        r.overall = Math.max(r.overall, 95);
      }
    }
    return;
  }

  if (kind === 'error' || stage === 'fatal') {
    for (const r of targetRows()) {
      r.stage = 'Failed';
      r.error = payload.msg || payload.error || 'Job failed';
    }
  }
}

/**
 * Open or reconnect to the Discord thread for `job`, subscribe to control-plane SSE events,
 * update the progress card, and post the closing result/stopped card on terminal status.
 */
export async function attachJobStream({ client, job, channel = null, onThread = null, recovering = false }) {
  const jobId = job.id;
  const meta = job.metadata || {};
  const cfg = job.config || {};
  const variants = cfg.variants || job.variants || ['4.0'];
  const modelId = job.model_id ?? job.modelId;
  const requesterId = job.requester_id ?? job.userId;
  const requesterName = job.requester_name ?? job.username ?? 'request';
  const startedAt =
    (job.started_at ?? job.approved_at ?? job.created_at) != null
      ? Number(job.started_at ?? job.approved_at ?? job.created_at) * 1000
      : Date.now();
  const estimate = meta.card?.estimate ?? null;

  const ch = channel || (meta.channel_id ? await client.channels.fetch(meta.channel_id).catch(() => null) : null);
  if (!ch || !ch.threads) {
    throw new Error(`Could not resolve channel for job ${jobId}`);
  }

  let thread;
  let progressMsg;
  if (recovering && meta.thread_id && meta.progress_message_id) {
    thread = await ch.threads.fetch(meta.thread_id).catch(() => null);
    if (!thread) throw new Error(`Progress thread ${meta.thread_id} no longer exists`);
    progressMsg = await thread.messages.fetch(meta.progress_message_id).catch(() => null);
  } else {
    thread = await ch.threads.create({
      name: truncate(`${String(modelId).split('/').pop()} [${requesterName}]`, 100),
      autoArchiveDuration: 1440,
    });
    onThread?.(thread);
  }

  const pstate = createProgressState(variants, cards.providerDisplay(job));
  if (!progressMsg) {
    progressMsg = await thread.send({
      embeds: [
        cards.progressCard(job, {
          rows: [...pstate.rows.values()],
          startedAt,
          estimate,
          providerLabel: pstate.providerLabel,
        }),
      ],
      components: [stopButtons(jobId)],
    });
    await controlPlane
      .patchJobMetadata(jobId, {
        thread_id: thread.id,
        progress_message_id: progressMsg.id,
      })
      .catch((err) => log.warn(`Could not persist thread metadata for ${jobId}: ${err.message}`));
  }

  const renderProgress = throttle(() => {
    progressMsg
      .edit({
        embeds: [
          cards.progressCard(job, {
            rows: [...pstate.rows.values()],
            startedAt,
            spent: pstate.spent,
            estimate,
            providerLabel: pstate.providerLabel,
          }),
        ],
        components: [stopButtons(jobId)],
      })
      .catch((err) => log.debug(`progress edit failed for ${jobId}: ${err.message}`));
  }, 4000);

  let terminalStatus = null;
  const sub = controlPlane.subscribeJobEvents(jobId, {
    onEvent: (ev) => {
      applyStreamEvent(pstate, ev);
      const st = ev?.payload?.status ?? ev?.status;
      if ((ev.kind === 'status' || ev.event === 'status') && controlPlane.TERMINAL_STATUSES.includes(st)) {
        terminalStatus = st;
        return;
      }
      renderProgress();
    },
    onError: (err) => {
      log.warn(`SSE error for job ${jobId}: ${err.message}`);
    },
  });

  await sub.done;
  renderProgress.cancel();

  const finalJob = await controlPlane
    .getJob(jobId)
    .catch(() => ({ ...job, status: terminalStatus || job.status || 'running' }));
  const finalStatus = finalJob.status || terminalStatus;

  if (!controlPlane.TERMINAL_STATUSES.includes(finalStatus)) {
    log.warn(`SSE stream closed for non-terminal job ${jobId} (status=${finalStatus}); preserving progress UI`);
    return finalJob;
  }

  // Strip Stop button from request card while preserving Open thread link.
  const cardMsgId = finalJob.metadata?.card_message_id ?? meta.card_message_id;
  if (ch && cardMsgId) {
    const reqMsg = await ch.messages.fetch(cardMsgId).catch(() => null);
    await reqMsg?.edit({ components: [cards.threadRow(thread.url)] }).catch(() => {});
  }

  if (finalStatus === 'stopped' || finalStatus === 'cancelled') {
    const spend = jobSpend(finalJob);
    await progressMsg
      .edit({
        embeds: [
          cards.stoppedCard(finalJob, {
            where: whereNow([...pstate.rows.values()]),
            spend,
            startedAt,
          }),
        ],
        components: [],
      })
      .catch(() => {});
    return finalJob;
  }

  if (finalJob.metadata?.result_message_id) {
    return finalJob;
  }

  const results = normalizeOutputs(finalJob.result?.outputs, variants, finalJob.error);
  const outcome = jobOutcome(variants, results);
  const spend = jobSpend(finalJob) || jobSpend(results);

  const files = [];
  for (const r of results) {
    const svg = extractSvg(answerOf(r.sample));
    if (!svg) continue;
    try {
      files.push({ attachment: renderSvgToPng(sanitizeSvg(svg)), name: `sample-${r.bpw ?? r.variant}bpw.png` });
    } catch (e) {
      log.debug(`SVG render failed for ${r.bpw ?? r.variant} bpw: ${e.message}`);
    }
  }

  const embed = cards.resultCard(finalJob, {
    results,
    outcome,
    spend,
    startedAt,
    endedAt: Date.now(),
  });
  if (files.length) embed.setImage(`attachment://${files[0].name}`);

  const resultMsg = await thread.send({
    content: requesterId ? `<@${requesterId}>` : undefined,
    embeds: [embed],
    files: files.slice(0, 10),
    components: outcome.allDone ? [] : [retryButtons(jobId, outcome.failed, variants)],
    allowedMentions: requesterId ? { users: [requesterId] } : undefined,
  });
  await progressMsg.delete().catch(() => {});
  await controlPlane
    .patchJobMetadata(jobId, { result_message_id: resultMsg.id })
    .catch(() => {});

  return finalJob;
}

const retrying = new Set();

export async function handleRetry(interaction) {
  const jobId = interaction.customId.split(':')[2];
  if (!jobId) return;
  if (retrying.has(jobId)) {
    return interaction.reply({ content: 'Already creating a retry.', flags: MessageFlags.Ephemeral });
  }
  retrying.add(jobId);

  try {
    let oldJob;
    try {
      oldJob = await controlPlane.getJob(jobId);
    } catch (err) {
      if (err?.status === 404) {
        return interaction.reply({ content: 'That job is no longer available.', flags: MessageFlags.Ephemeral });
      }
      throw err;
    }

    const ownerId = oldJob.requester_id ?? oldJob.userId;
    if (interaction.user.id !== ownerId && !isAdmin(interaction.user.id)) {
      return interaction.reply({
        content: 'Only the requester or an admin can retry a job.',
        flags: MessageFlags.Ephemeral,
      });
    }
    if (oldJob.retried_as) {
      return interaction.reply({
        content: `Already retried as job \`${String(oldJob.retried_as).slice(0, 8)}\`.`,
        flags: MessageFlags.Ephemeral,
      });
    }

    await interaction.deferUpdate();

    const channelId = oldJob.metadata?.channel_id || interaction.channel?.parentId || interaction.channelId;
    const channel = await interaction.client.channels.fetch(channelId).catch(() => null);
    if (!channel) {
      await interaction
        .followUp({ content: 'The channel this job came from is gone.', flags: MessageFlags.Ephemeral })
        .catch(() => {});
      return;
    }

    let newJob;
    try {
      newJob = await controlPlane.retryJob(jobId, {
        requesterId: interaction.user.id,
        requesterName: interaction.user.username,
      });
    } catch (err) {
      await interaction
        .followUp({ content: err?.detail || toUserMessage(err), flags: MessageFlags.Ephemeral })
        .catch(() => {});
      return;
    }

    const requiresRunpodAck = Boolean(
      newJob.quote?.requires_runpod_spend_ack ||
        (newJob.provider_requested === 'auto' && newJob.provider_selected === 'runpod')
    );

    const cardFacts = {
      ...(oldJob.metadata?.card || {}),
      ...quoteFacts(newJob.quote),
      options: optionsLine(newJob),
    };

    const posted = await channel.send({
      embeds: [
        cards.requestCard(
          { ...newJob, metadata: { ...(newJob.metadata || {}), card: cardFacts } },
          { state: 'pending' }
        ),
      ],
      components: [pendingButtons(newJob.id, { requiresRunpodAck })],
    });

    await controlPlane
      .patchJobMetadata(newJob.id, {
        channel_id: channel.id,
        card_message_id: posted.id,
        card: cardFacts,
      })
      .catch(() => {});

    dmAdminsForApproval(
      interaction.client,
      { ...newJob, metadata: { ...(newJob.metadata || {}), card: cardFacts } },
      posted.id,
      channel.id
    ).catch(() => {});

    await interaction.message.edit({ components: [] }).catch(() => {});
    await interaction
      .followUp({
        content: `Retry request \`${newJob.id.slice(0, 8)}\` posted for approval.`,
        flags: MessageFlags.Ephemeral,
      })
      .catch(() => {});
  } finally {
    retrying.delete(jobId);
  }
}
