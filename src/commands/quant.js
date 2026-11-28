import { getLogger } from '../logger.js';
import {
  MessageFlags,
  ActionRowBuilder,
  ButtonBuilder,
  ButtonStyle,
} from 'discord.js';
import { randomUUID } from 'node:crypto';
import config from '../config.js';
import * as hf from '../services/huggingface.js';
import * as db from '../services/db.js';
import * as embeds from '../utils/embeds.js';
import * as cards from '../utils/cards.js';
import { sanitizeErrorText, toUserMessage } from '../errors/taxonomy.js';
import { defaultHeadBits } from '../utils/archSupport.js';
import { exl3RepoName } from '../utils/hfExl3.js';
import {
  getBalance, convertHours, calibrationHours,
} from '../services/runpod.js';
import { runViaCli, attachToCli, runVariantWithRetry, finalizeCollection } from '../services/runpodCli.js';
import { answerOf, extractSvg, renderSvgToPng, sanitizeSvg } from '../utils/svg.js';
import { truncate } from '../utils/format.js';
import { claimRunSlot, releaseRunSlot } from '../services/access.js';
import { findExl3Quants } from '../services/exl3Index.js';
import { quoteCost } from '../services/gpuQuote.js';
import { notifyAdmins, cardUrl } from '../services/approvalNotify.js';
import { stopButtons } from './stop.js';

const log = getLogger('cmd:quant');
const MAX_VARIANTS = 12;
const DONOR_KEY = '__donor__';

/**
 * Throttle progress embed edits to max once per `ms` (leading + trailing), so
 * a burst of progress events becomes a smooth ~once-per-4s cadence instead of
 * spamming Discord (which rate-limits message edits and would freeze the embed).
 * Exposes `.cancel()` to drop any pending trailing edit; call it before a final
 * embed write so a late trailing render can't clobber the "Complete" frame.
 */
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
    pending = setTimeout(
      () => {
        pending = null;
        last = Date.now();
        fn(...args);
      },
      ms - (now - last)
    );
  };
  wrapped.cancel = () => {
    clearTimeout(pending);
    pending = null;
  };
  return wrapped;
}

function approvalButtons(jobId) {
  return new ActionRowBuilder().addComponents(
    new ButtonBuilder()
      .setCustomId(`bq:approve:${jobId}`)
      .setLabel('Approve')
      .setStyle(ButtonStyle.Success),
    new ButtonBuilder()
      .setCustomId(`bq:deny:${jobId}`)
      .setLabel('Deny')
      .setStyle(ButtonStyle.Danger)
  );
}

/**
 * /quant: validate the request, then post it for admin approval instead of
 * running immediately. The actual quantization runs from runApprovedJob once
 * an admin clicks Approve (see approval.js).
 */
// One pod per bitrate is right for plain quants: the work is independent and
// they finish in parallel. Under SC it is not -- sc_trace, sc_rfn_probe and
// sc_measure depend on the model, not the bitrate, and quant.py already shares
// them across every variant in a job (only sc_optimize is per-bitrate).
// Fanning out meant N pods each generating the same 512,000 calibration
// tokens: measured at ~25 min and ~16 min on a 0.8B, so three bitrates paid
// for that twice over and got nothing back.
// What a finished job achieved, judged on the variants that were asked for.
// A self-calibrated job's own donor lands in `results` too, and on the first
// 27B run it was the only thing that did: the 3.6bpw SC variant died in
// sc_measure, the 4.0 donor pushed, the note read "partial upload success
// (1/2)" without saying which, and the job was recorded as completed.
// The donor is flagged rather than told apart by bitrate: a 4.0 SC target gets
// a 4.0 donor, and by label alone the donor would pass for the SC variant.
export function jobOutcome(variants, results) {
  const asked = new Set(variants.map(String));
  const label = (r) => String(r.variant ?? r.bpw);
  const wanted = (r) => !r.donor && !r.drafter && asked.has(label(r));
  const requested = results.filter(wanted);
  const failed = requested.filter((r) => !r.pushed);
  const extras = results.filter((r) => !wanted(r) && r.pushed);
  return {
    status: requested.length && failed.length === requested.length ? 'failed' : 'completed',
    allDone: requested.length > 0 && failed.length === 0,
    failed: failed.map(label),
    reason: failed.map((r) => r.error).find(Boolean) || null,
    extras: extras.map((r) => r.url || label(r)),
  };
}

/** What the job's pods cost in total, and on what, from the [cost] lines. */
export function jobSpend(results) {
  const pods = (results || []).flatMap((r) => r.podCost?.pods || []);
  if (!pods.length) return null;
  const cards = [...new Set(pods.map((p) => `${p.gpu} (${p.cloud.toLowerCase()})`))].join(', ');
  return { cost: pods.reduce((a, p) => a + p.cost, 0), cards, pods };
}

// The least a donor may be. sc_trace generates the whole calibration set
// through it, so its errors are what the quant gets calibrated toward. This
// used to be the target rounded up, floored at 4.0 for speed -- a 3.6 SC was
// traced through a 4.0 -- while turboderp's SC branches and ezexl3 both trace
// through 6bpw or better, and sharkwipf measured a 6bpw teacher against a full
// bf16 one on Gemma 4 26B-A4B and found no difference outside noise. Nothing
// says 4.0 is that close.
export const DONOR_FLOOR_BPW = 6;

// What to quantize as a donor when none exists: at least the floor, at least
// the target (sc_rfn_probe walks its module tree against it), and rounded up to
// a half-bit so it is a sensible artifact in its own right. A 6.0 is also the
// quant people ask for most once there is an SC family.
export function donorBitrateFor(targetBpw) {
  const t = Number(targetBpw);
  if (!Number.isFinite(t)) throw new TypeError(`Invalid target bpw: ${targetBpw}`);
  const half = Math.ceil(t * 2) / 2;
  return Math.min(8, Math.max(DONOR_FLOOR_BPW, half)).toFixed(1);
}

// The sets #quant-bot keeps asking for by hand: 2.05-ish through 3.5 for
// 16-24 GB cards, and the usual 4-6. Anything else is still typed out.
export const BPW_PRESETS = {
  low: ['2.0', '2.5', '3.0', '3.5'],
  mid: ['4.0', '4.5', '5.0'],
  high: ['6.0', '8.0'],
  ladder: ['2.0', '2.5', '3.0', '3.5', '4.0', '5.0', '6.0'],
};

/** Presets expanded in place, numbers left as typed, duplicates dropped. */
export function expandBpw(input) {
  const out = [];
  for (const tok of String(input).split(',').map((t) => t.trim().toLowerCase()).filter(Boolean)) {
    out.push(...(BPW_PRESETS[tok] ?? [tok]));
  }
  return [...new Set(out)];
}

// How long a pod may run before the controller kills it. The launcher default
// is 8h, which is a conversion with room to spare and not an SC ladder: those
// run every bitrate on one pod after the calibration, and a 27B low ladder is
// ~3.5h of calibration plus four conversions. Killed at 8h it has billed the
// lot and published part. This is the high estimate with a quarter on top --
// the backstop for a hung pod, not a budget.
export function podRuntimeHours({ sc = false, scLite = false, sizeGb = 0, isMoe = false, nVariants = 1 }) {
  const conv = convertHours(sizeGb, isMoe).high;
  const h = sc ? calibrationHours(sizeGb, { traceOnly: scLite }).high + nVariants * conv : conv;
  return Math.min(24, Math.max(8, Math.ceil(h * 1.25)));
}

export function podGroups(variants, sc) {
  return sc ? [variants.slice()] : variants.map((v) => [v]);
}

// ── What the request card says ──────────────────────────────────────────────

/** "27.8B dense with vision, 55.6 GB". */
export function modelLine({ paramsB = null, isMoe = false, hasVision = false, sizeGb = 0, subfolder = null }) {
  const kind = isMoe ? 'MoE' : 'dense';
  const head = paramsB ? `${paramsB}B ${kind}` : kind === 'MoE' ? 'MoE' : 'Dense';
  return `${head}${hasVision ? ' with vision' : ''}`
    + (sizeGb ? `, ${Number(sizeGb).toFixed(1)} GB` : '')
    + (subfolder ? `, from ${subfolder}/` : '');
}

/** Only what differs from a plain quant, one per line. */
export function optionsLine(j) {
  const o = [];
  if (j.sc) {
    o.push(j.scLite ? 'Self-calibration, trace only' : 'Self-calibration');
    o.push(j.donorRepo ? `Donor ${j.donorRepo}` : `Builds a ${j.donorBpw} bpw donor first`);
  }
  if (j.headBits != null) o.push(`Head ${j.headBits} bits`);
  if (j.visionBits != null) o.push(`Vision ${j.visionBits} bits`);
  if (j.codebook && j.codebook !== config.CODEBOOK) o.push(`Codebook ${j.codebook}`);
  if (j.mtpBits != null) o.push(`MTP ${j.mtpBits} bits`);
  if (j.ngramBits != null) o.push(`N-gram ${j.ngramBits} bits`);
  if (j.hq) o.push(`HQ ${j.hq}`);
  if (j.draftModel) o.push(`Drafter ${j.draftModel}`);
  if ((j.gpuCount || 1) > 1) o.push(`${j.gpuCount} GPUs`);
  if ((j.minVram || 24) > 24) o.push(`At least ${j.minVram} GB of VRAM`);
  if (j.testPrompt) o.push('Test prompt');
  if (j.alreadyUploaded?.length) o.push(`Reuses ${j.alreadyUploaded.join(', ')}`);
  return o.join('\n') || null;
}

/** The quote as the card shows it: the card it rests on and a range. */
export function quoteFacts(q) {
  if (!q) return { gpu: null, estimate: null };
  const range = q.high > q.low * 1.15
    ? `${cards.money(q.low)} to ${cards.money(q.high)}` : cards.money(q.low);
  if (!q.live) return { gpu: null, estimate: range };
  const kl = q.klPod ? `, KL on ${cards.gpuName(q.klPod.pod.name)}` : '';
  return { gpu: `${cards.gpuName(q.best.name)}${kl}`, estimate: range };
}

/** Post a request card for `job` in its channel, pending or already started. */
async function postRequest({ channel, client, job, quanter = false }) {
  const card = await channel.send({
    embeds: [cards.requestCard(job, { state: quanter ? 'started' : 'pending', at: quanter ? Date.now() : null })],
    components: [quanter ? stopButtons(job.id) : approvalButtons(job.id)],
  });
  await db.patchJob(job.id, { cardMessageId: card.id });
  if (!quanter) {
    const est = job.card?.estimate ? ` (est. ${job.card.estimate})` : '';
    notifyAdmins(client,
      `\`${job.modelId}\` ${job.variants.join(', ')}${job.sc ? (job.scLite ? ' SC (trace)' : ' SC') : ''} from `
        + `${job.username} is awaiting approval${est}: `
        + `${cardUrl({ channelId: job.channelId, cardMessageId: card.id })}`).catch(() => {});
  }
  return card;
}

/** Retry for what failed: the whole job, or just the bitrates that did not land. */
export function retryButtons(jobId, failed, variants) {
  const some = failed.length && failed.length < variants.length;
  return new ActionRowBuilder().addComponents(
    new ButtonBuilder()
      .setCustomId(`bq:retry:${jobId}`)
      .setLabel(some ? `Retry ${failed.join(', ')}` : 'Retry')
      .setStyle(ButtonStyle.Secondary)
  );
}

/** Where a stopped job had got to, for its card. */
export function whereNow(rows) {
  const r = rows.find((x) => x.stage === 'Quantizing' && x.layer)
    || rows.find((x) => !['Complete', 'Failed'].includes(x.stage));
  if (!r) return null;
  if (r.stage === 'Quantizing' && r.layer) return `at layer ${r.layer} of ${r.layers}`;
  return { Downloading: 'while downloading', Calibrating: 'during self-calibration',
           'Measuring KL': 'during the KL eval', Uploading: 'while uploading',
           Provisioning: 'before the quant started' }[r.stage] || null;
}

export async function handleQuant(interaction) {
  await interaction.deferReply({ flags: MessageFlags.Ephemeral });

  // Every early return below is a reply only the requester sees, and none was
  // logged. From 09-18 to 10-25 five /quant's ended between preflight and the
  // job write with nothing on our side to say why, and "Quant bot is dead :("
  // in #quant-bot was the only report of it. One line per reply says where
  // each request ended.
  const editReply = interaction.editReply.bind(interaction);
  interaction.editReply = (payload) => {
    const title = payload?.embeds?.[0]?.data?.title;
    if (title) log.info(`/quant ${interaction.options.getString('url')} by ${interaction.user.username}: ${title}`);
    return editReply(payload);
  };

  const urlInput = interaction.options.getString('url', true);
  const bpwInput = interaction.options.getString('bpw', true);
  // Optional smoke-test prompt: run on each finished quant so the requester
  // sees a real reply. Capped so it stays a quick check, not a chat session.
  const testPrompt = (interaction.options.getString('prompt') || '').trim().slice(0, 1000) || null;
  // Trellis codebook. Recorded in the quant itself, so it decides which
  // ExLlamaV3 builds can read what we publish; config.CODEBOOK is the default.
  const codebook = interaction.options.getString('codebook') || config.CODEBOOK;
  // sc_mode implies sc: nobody picks a calibration depth for a quant they did
  // not want calibrated. trace is turboderp's advice for big models -- the
  // model's own sampled output as calibration plus -hq 2, without measuring.
  const scMode = interaction.options.getString('sc_mode');
  const sc = (interaction.options.getBoolean('sc') ?? false) || !!scMode;
  const scLite = sc && scMode === 'trace';
  const mtpBits = interaction.options.getNumber('mtp_bits');
  const ngramBits = interaction.options.getInteger('ngram_bits');
  // sc_mode:trace without it means -hq 2, and the name has to say so up front.
  const hqOpt = interaction.options.getInteger('hq');
  const hq = hqOpt ?? (scLite ? 2 : null);
  const draftInput = (interaction.options.getString('draft_model') || '').trim();
  // Omitted means exllamav3 decides, and its default is NOT a flat 6: it is the
  // tower's own declared default_vision_bits, 6 on the arches with a validated
  // tower and 16 -- copy it whole -- everywhere else. 1.4.9 is where that split
  // appeared; older builds copied every tower, so the same request gives a
  // different artifact now, and 16 is the way back. preflight resolves which
  // off the generated table, so the name can say -V6 without asking.
  // exllamav3's converter runs one worker thread per device and tile-splits
  // large tensors across them, and it shows: an 8B took 31.0 min on one 3090
  // and 17.9 on two, a 27B ~95 min on one A100 and 57.7 on two. Not linear,
  // so a second card is ~15-20% more per job for ~40% less wait. Opt-in.
  const gpuCount = interaction.options.getInteger('gpu_count');
  const visionBits = interaction.options.getInteger('vision_bits');
  // Only for repos that keep their model in a subdirectory. Preflight picks it
  // on its own when there is exactly one unquantized candidate, so this is the
  // tie-breaker, not the normal path.
  const subfolderOpt = (interaction.options.getString('subfolder') || '').trim().replace(/^\/+|\/+$/g, '');
  // Omitted means exllamav3 decides.
  const headBits = interaction.options.getInteger('head_bits');
  const userId = interaction.user.id;

  // The request is intentionally just model + bpw; the rest is exllamav3's own
  // defaults unless the requester says otherwise.
  const category = 'General';
  const format = 'exl3';
  const provider = 'runpod';

  // ── Parse & validate variant list ─────────────────────────────────────────
  let variants = expandBpw(bpwInput);
  if (variants.length === 0) {
    return interaction.editReply({
      embeds: [embeds.error('Invalid Variants', 'Provide comma-separated values, e.g. `3.0,4.0,5.0`')],
    });
  }
  // A typo used to be filtered out as NaN and the rest ran without it.
  const unknown = variants.filter((t) => Number.isNaN(Number(t)));
  if (unknown.length) {
    return interaction.editReply({
      embeds: [
        embeds.error(
          'Invalid BPW',
          `Not a number or a preset: ${unknown.join(', ')}. Presets: ` +
            Object.entries(BPW_PRESETS).map(([k, v]) => `\`${k}\` (${v.join(', ')})`).join(', ')
        ),
      ],
    });
  }

  // By value, so 4 and 4.0 are one variant, not two pods.
  let bpws = [...new Set(variants.map((s) => parseFloat(s)).filter((n) => !isNaN(n)))];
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
      embeds: [
        embeds.error('BPW Out of Range', `Values must be between 1-8. Got: ${invalid.join(', ')}`),
      ],
    });
  }
  // Normalize to one-decimal form so repo names are consistent
  // (3 -> "3.0", matching the -exl3-3.0bpw convention).
  variants = bpws.map((b) => (Number.isInteger(b) ? b.toFixed(1) : String(b)));

  // exllamav3 takes 1-8, or 16 for an unquantized head; 9-15 are not lattice
  // sizes it has codebooks for. Discord caps the range at 1-16, so only the
  // hole in the middle needs catching.
  if (visionBits !== null && visionBits > 8 && visionBits !== 16) {
    return interaction.editReply({
      embeds: [
        embeds.error('Invalid vision bits', 'Vision bits must be 1-8, or 16 to copy the tower unquantized.'),
      ],
    });
  }
  if (headBits !== null && headBits > 8 && headBits !== 16) {
    return interaction.editReply({
      embeds: [
        embeds.error('Invalid head bits', 'Head bits must be 1-8, or 16 to leave the head unquantized.'),
      ],
    });
  }
  // -mb takes whole bits, the three half-integer mul1 rates, or 16.
  if (mtpBits !== null && !(Number.isInteger(mtpBits) && (mtpBits <= 8 || mtpBits === 16))
      && ![1.5, 2.5, 3.5].includes(mtpBits)) {
    return interaction.editReply({
      embeds: [embeds.error('Invalid MTP bits', 'MTP bits must be 1-8, 1.5, 2.5, 3.5, or 16.')],
    });
  }

  // A plain quant leaves the defaults out of its name -- that is what a bare
  // `-exl3-4.0bpw` means. SC states everything, because the recipe picks head
  // bits per budget and turboderp's SC branches name them (H3 through H6 on one
  // model), so a bare bitrate would not identify the artifact.
  if (sc && headBits === null) {
    return interaction.editReply({
      embeds: [
        embeds.error(
          'Self-calibration needs head bits',
          'The recipe carries head bits and they go in the published name, so there is ' +
            'no default to fall back on. Pass `head_bits` (1-8, or 16).'
        ),
      ],
    });
  }

  // ── Parse model URL ───────────────────────────────────────────────────────
  let modelId;
  try {
    modelId = hf.parseModelId(urlInput);
  } catch {
    return interaction.editReply({
      embeds: [embeds.error('Invalid Model', 'Provide a valid HuggingFace URL or `org/model` ID.')],
    });
  }

  // ── Pre-flight: validate HF token + model exists ──────────────────────────
  await interaction.editReply({
    embeds: [embeds.info('Running pre-flight checks...', 'Verifying HuggingFace credentials and model access...')],
  });

  let flight;
  try {
    flight = await hf.preflight(urlInput);
  } catch (err) {
    log.error('Preflight failed', { error: err.message, userId });
    return interaction.editReply({ embeds: [embeds.error('Pre-flight Failed', toUserMessage(err))] });
  }

  if (!flight.modelExists) {
    return interaction.editReply({
      embeds: [embeds.error('Model Not Found', `\`${modelId}\` does not exist or is not accessible.`)],
    });
  }
  // Under SC the name carries the tower state, so it has to be settled before
  // the job runs -- inspectUploadRepo checks the final name up front. This used
  // to make the requester state it by hand; preflight resolves the arch default
  // off the generated table now, so it names itself.
  const effVisionBits = visionBits ?? (flight.hasVision ? flight.visionBitsAuto : null);
  // SC has to pin head bits rather than leave them to the converter: the name
  // states them, and run_runpod_job refuses --sc without them for that reason.
  // Resolving this only for the name left the flag unsent and every SC job from
  // Discord died at launch unless the requester happened to type a number.
  const effHeadBits = sc ? headBits ?? defaultHeadBits() : headBits;
  // Pinning the tower to the number the arch already picks says nothing the
  // plain name does not, and would publish a -V6 beside an identical unsuffixed
  // build. Drop it back to auto so both spellings land on one repo.
  const towerBits = visionBits !== null && visionBits === flight.visionBitsAuto ? null : visionBits;

  // The drafter has to be one exllamav3 converts (DFlash2DraftModel and kin),
  // which preflight checks against the same table. Found out here, not after
  // the model's own quants have been paid for.
  let draftModel = null;
  if (draftInput) {
    try {
      draftModel = hf.parseModelId(draftInput);
      await hf.preflight(draftModel);
    } catch (err) {
      return interaction.editReply({
        embeds: [embeds.error('Drafter not usable', `\`${draftInput}\`: ${toUserMessage(err)}`)],
      });
    }
  }

  // Preflight resolves this when the repo has one obvious source; an explicit
  // option wins so someone can quant the FP8 copy if they really mean to.
  const subfolder = subfolderOpt || flight.subfolder || null;
  if (!flight.canWrite) {
    return interaction.editReply({
      embeds: [embeds.error('Token Error', 'The HF token does not have write permissions. Update `HF_TOKEN` in .env.')],
    });
  }

  // Pre-check upload targets for idempotency
  const modelName = modelId.split('/').pop();
  const precheckedRepos = {};
  const alreadyUploaded = [];
  const uploadedVariants = new Set();
  if (format === 'exl3') {
    try {
      for (let i = 0; i < bpws.length; i++) {
        const bpw = bpws[i];
        const variantStr = variants[i];
        const repoName = exl3RepoName(modelName, bpw, {
          sc,
          scLite,
          headBits: sc ? effHeadBits : null,
          visionBits: sc ? effVisionBits : towerBits,
          mtpBits,
          ngramBits,
          hq,
        });
        const state = await hf.inspectUploadRepo(repoName, {
          sourceModel: modelId,
          bpw,
          hasVision: flight.hasVision,
          quantOptions: { headBits: effHeadBits, visionBits: towerBits },
        });
        precheckedRepos[String(bpw)] = state;
        // config_missing is a repo whose config.json could not be read -- an
        // upload still in flight, or weights that never landed. That is not a
        // settings conflict, and blocking on it would leave no way to retry.
        if (state.exists && state.settingsMatch === false && state.reason !== 'config_missing') {
          return interaction.editReply({
            embeds: [
              embeds.error(
                'Existing Repo Conflict',
                String(state.reason).includes('vision_tower_differs')
                  ? `\`${state.repoId}\` has an fp16 vision tower: it predates tower ` +
                    'quantization, so a re-run now would be different weights under the same ' +
                    'name. Pass `vision_bits:16` to rebuild it as-is, or `vision_bits:6` to ' +
                    'quantize the tower and publish alongside it as `-V6`.'
                  : `\`${state.repoId}\` was quantized with different settings (${state.reason ?? 'settings mismatch'}).`
              ),
            ],
          });
        }
        if (state.exists && state.settingsMatch) {
          alreadyUploaded.push(`${bpw} bpw`);
          uploadedVariants.add(variantStr);
        }
      }
    } catch (err) {
      return interaction.editReply({ embeds: [embeds.error('Repo Pre-check Failed', toUserMessage(err))] });
    }

    if (alreadyUploaded.length === bpws.length) {
      return interaction.editReply({
        embeds: [
          embeds.success('Already Quantized', `Matching uploads already exist for all requested BPWs: ${alreadyUploaded.join(', ')}`),
        ],
      });
    }
    if (uploadedVariants.size > 0) {
      variants = variants.filter((v) => !uploadedVariants.has(v));
      bpws = variants.map(Number);
    }
  }

  // Self-calibration donor
  let donorRepo = null;
  let donorBpw = null;
  if (sc) {
    const wanted = Math.max(...bpws);
    try {
      // An existing 4.0 no longer qualifies; the job builds a 6.0 instead.
      donorRepo = await hf.findDonorQuant(modelName, Math.max(DONOR_FLOOR_BPW, wanted));
    } catch (err) {
      return interaction.editReply({
        embeds: [embeds.error('Could not look for a donor', toUserMessage(err))],
      });
    }
    if (!donorRepo) {
      donorBpw = donorBitrateFor(wanted);
      log.info(`SC has no donor for ${modelId}; will build ${donorBpw}bpw first`);
    } else {
      log.info(`SC donor for ${modelId}: ${donorRepo}`);
    }
  }

  // Cost gate: refuse if RunPod can't even afford the optimistic estimate
  const billable = Math.max(1, variants.length);
  const costOpts = {
    sc, scLite, sizeGb: flight.sizeGb, needsDonor: !!donorBpw, isMoe: !!flight.isMoe,
    gpuCount: gpuCount || 1,
  };
  if (provider === 'runpod') {
    const bal = await getBalance();
    const est = await quoteCost(billable, costOpts);
    if (bal && est.low > bal.balance) {
      return interaction.editReply({
        embeds: [
          embeds.error(
            'Insufficient RunPod balance',
            `Estimated cost ~$${est.low.toFixed(0)}-${est.high.toFixed(0)} for ${billable} variant(s), ` +
              `but the RunPod balance is only $${bal.balance.toFixed(2)}. Top up before requesting.`
          ),
        ],
      });
    }
  }

  // Persist the request, then run it or post it for approval
  const slot = await claimRunSlot({ userId, member: interaction.member });
  if (!slot.ok) {
    return interaction.editReply({
      embeds: [
        embeds.error(
          'One job at a time',
          slot.running
            ? `Your \`${slot.running.modelId}\` job is still running. Stop it with \`/stop\`, or wait for it to finish.`
            : 'Another request of yours is still being submitted.'
        ),
      ],
    });
  }
  // Paused: a quanter's job waits for approval like anyone's, rather than
  // starting on its own while an admin has said nothing new should.
  const paused = !!(await db.loadSettings().catch(() => ({}))).paused;
  if (paused && slot.quanter) {
    releaseRunSlot(userId);
    slot.quanter = false;
  }

  const jobId = randomUUID();
  try {
    await db.upsertJob({
      id: jobId,
      status: slot.quanter ? db.JOB_STATUS.queued : db.JOB_STATUS.pending_approval,
      createdAt: Date.now(),
      userId,
      username: interaction.user.username,
      modelId,
      url: urlInput,
      format,
      variants,
      bpws,
      testPrompt,
      codebook,
      sc,
      scLite,
      mtpBits,
      ngramBits,
      hq,
      draftModel,
      donorRepo,
      donorBpw,
      visionBits: towerBits,
      headBits: effHeadBits,
      gpuCount,
      // For sizing each pod's runtime limit at launch.
      sizeGb: flight.sizeGb || 0,
      isMoe: !!flight.isMoe,
      subfolder,
      categories: [category],
      provider,
      precheckedRepos,
      alreadyUploaded,
      channelId: interaction.channelId,
      threadId: null,
      progressMessageId: null,
      partialResults: [],
    });
  } finally {
    // The scan can see the job from here on, so the claim has done its job.
    releaseRunSlot(userId);
  }

  // What the card says beyond the job itself, worked out once and kept on the
  // job, so it reads the same after approval, a restart, or a retry.
  const q = provider === 'runpod' ? await quoteCost(billable, costOpts).catch(() => null) : null;
  const bal = provider === 'runpod' ? await getBalance().catch(() => null) : null;

  // Someone else may already have made it. Said on the card so an admin is not
  // paying for a copy by accident -- #quant-bot has had two people uploading the
  // same model the same week. Best-effort: a slow HF search costs one line.
  const ourOrgs = config.LEDGER_ORGS.map((o) => `${o.toLowerCase()}/`);
  const community = await Promise.race([
    findExl3Quants(modelId),
    new Promise((r) => setTimeout(() => r([]), 5000)),
  ]).then((qs) => qs.filter((x) => x.bpw != null
      && !ourOrgs.some((o) => x.id.toLowerCase().startsWith(o))
      && bpws.some((b) => Math.abs(x.bpw - b) < 0.051)))
    .catch(() => []);

  const stored = (await db.loadJobs())[jobId];
  const card = {
    model: modelLine({ ...flight, subfolder }),
    ...quoteFacts(q),
    balance: bal?.balance ?? null,
    options: optionsLine(stored),
    community: community.slice(0, 3).map((x) => `[${x.id}](https://huggingface.co/${x.id})`)
      .concat(community.length > 3 ? [`${community.length - 3} more, see \`/quants\``] : []),
    note: paused ? 'The bot is paused. Approval waits for `/resume`.' : null,
  };
  await db.patchJob(jobId, {
    card,
    // For a retry to quote again with.
    costOpts,
    // Kept on the job so the completion can put what it cost beside it.
    ...(q ? { quote: { low: q.low, high: q.high, live: q.live, card: q.best?.id ?? null } } : {}),
  });
  const job = (await db.loadJobs())[jobId];

  // The card is posted either way, so a quanter's unapproved job is still
  // something an admin can see and stop.
  const posted = await postRequest({
    channel: interaction.channel, client: interaction.client, job, quanter: slot.quanter,
  });

  if (slot.quanter) {
    await interaction.editReply({
      embeds: [
        embeds.success(
          'Request started',
          'Your quantization is starting; watch the thread. `/stop` ends it and terminates its pods.'
        ),
      ],
    });
    try {
      await runApprovedJob({
        interaction,
        job: (await db.loadJobs())[jobId],
        onThread: (t) => posted.edit({ components: [cards.threadRow(t.url, stopButtons(jobId).components)] })
          .catch(() => {}),
      });
    } catch (err) {
      log.error(`Failed to start quanter job ${jobId}`, { error: err.message });
      await db.patchJob(jobId, {
        status: db.JOB_STATUS.failed,
        failedAt: Date.now(),
        error: sanitizeErrorText(err.message),
      });
      await interaction
        .followUp({
          content: `Could not start the job: ${toUserMessage(err) || err.message}`,
          flags: MessageFlags.Ephemeral,
        })
        .catch(() => {});
    }
    return;
  }

  await interaction.editReply({
    embeds: [
      embeds.success(
        'Request submitted',
        'Your quantization request was posted for admin approval. You will be pinged in a thread once it starts.'
      ),
    ],
  });
}

/**
 * Run a previously-approved job. Called from approval.js with the approving
 * admin's button interaction and the stored pending-approval job record. Owns
 * the progress thread + live embed + execution, exactly as before, minus the
 * EXP accounting.
 */
/**
 * Pick a job back up after a bot restart, driving the embed it already has.
 *
 * runApprovedJob touches the interaction in exactly two places -- the channel
 * to open a thread in, and approvedBy -- and the second only runs when this is
 * not a resume. So a shim carrying the client is all it needs, and the whole
 * completion path (cards, collection, the thread's final message) stays shared
 * with a normal run rather than being reimplemented here and drifting.
 */
export function resumeJob({ client, job, resumeFrom, lost = null }) {
  return runApprovedJob({ interaction: { channel: null, client }, job, resumeFrom, lost });
}

export async function runApprovedJob({ interaction, job, resumeFrom = null, lost = null, onThread = null }) {
  const {
    id: jobId,
    userId,
    username,
    modelId,
    format,
    variants,
    testPrompt = null,
    codebook = config.CODEBOOK,
    visionBits = null,
    // Older records predate the option; null keeps exllamav3's default.
    headBits = null,
    gpuCount = null,
    subfolder = null,
    sc = false,
    scLite = false,
    mtpBits = null,
    ngramBits = null,
    hq = null,
    draftModel = null,
    donorRepo = null,
    donorBpw = null,
    sizeGb = 0,
    isMoe = false,
    minVram = null,
    categories,
    provider,
  } = job;
  const category = (categories && categories[0]) || 'General';
  const startedAt = resumeFrom ? job.startedAt ?? job.approvedAt ?? Date.now() : Date.now();
  const estimate = job.card?.estimate ?? null;

  const channel =
    interaction.channel ||
    (await interaction.client.channels.fetch(job.channelId).catch(() => null));
  if (!channel || !channel.threads) {
    throw new Error('Could not resolve a channel to open the progress thread in.');
  }
  // Resuming: the thread and the embed outlived the bot, so edit the message
  // that is already there. Opening a second thread would strand the first one
  // mid-progress with nothing ever finishing it.
  const thread = resumeFrom
    ? await channel.threads.fetch(job.threadId).catch(() => null)
    : await channel.threads.create({
        name: truncate(`${modelId.split('/').pop()} [${username || 'request'}]`, 100),
        autoArchiveDuration: 1440,
      });
  if (!thread) throw new Error(`Progress thread ${job.threadId} is gone; nothing to resume into.`);
  if (!resumeFrom) onThread?.(thread);

  const firstRows = variants.map((v) => ({ variant: v, stage: 'Provisioning', overall: 0, provStep: 1 }));
  const progressMsg = resumeFrom
    ? await thread.messages.fetch(job.progressMessageId)
    : await thread.send({
        embeds: [cards.progressCard(job, { rows: firstRows, startedAt, estimate })],
        components: [stopButtons(jobId)],
      });

  await db.patchJob(jobId, resumeFrom
    ? { status: db.JOB_STATUS.running, resumedAt: Date.now() }
    : {
        status: db.JOB_STATUS.queued,
        approvedAt: Date.now(),
        approvedBy: interaction.user.id,
        threadId: thread.id,
        progressMessageId: progressMsg.id,
      });

  // Assigned by the runpod path below; declared here so finish() can cancel
  // its pending render before the result goes up.
  let renderParallel = null;

  /**
   * The job's one closing message. Posted new rather than edited in, because a
   * mention only notifies on a new message, and the progress card is deleted
   * so the thread ends on the result. Cross-linking runs first and quietly: its
   * collection link goes on the card, and a failure there is the log's business.
   */
  async function finish(results, { error = null } = {}) {
    renderParallel?.cancel();
    const outcome = jobOutcome(variants, results);
    const spend = jobSpend(results);

    let collectionUrl = null;
    // Run for any exl3 job, whatever this run's tracking says: the finalizer
    // finds the repos on HF, so it cross-links what landed even when a
    // controller died after the upload.
    if (format === 'exl3') {
      try {
        const fin = await finalizeCollection({ modelId, hfOrg: config.HF_ORG });
        if (fin.ok && results.some((r) => r.pushed)) collectionUrl = fin.collectionUrl || null;
        if (!fin.ok) log.warn(`cross-link for ${modelId} failed`);
      } catch (e) {
        log.warn(`cross-link for ${modelId} failed: ${e.message}`);
      }
    }

    // A smoke-test reply that is an SVG goes up as a picture, one per bitrate.
    const files = [];
    for (const r of results) {
      const svg = extractSvg(answerOf(r.sample));
      if (!svg) continue;
      try {
        files.push({ attachment: renderSvgToPng(sanitizeSvg(svg)), name: `sample-${r.bpw}bpw.png` });
      } catch (e) {
        log.debug(`SVG render failed for ${r.bpw} bpw: ${e.message}`);
      }
    }

    try {
      const embed = cards.resultCard(job, { results, outcome, spend, startedAt, collectionUrl });
      if (files.length) embed.setImage(`attachment://${files[0].name}`);
      const msg = await thread.send({
        content: `<@${userId}>`,
        embeds: [embed],
        files: files.slice(0, 10),
        components: outcome.allDone ? [] : [retryButtons(jobId, outcome.failed, variants)],
        allowedMentions: { users: [userId] },
      });
      await progressMsg.delete().catch((e) => log.debug(`progress card delete failed: ${e.message}`));
      await db.patchJob(jobId, { resultMessageId: msg.id });
    } catch (e) {
      log.error('Could not post the result card', { error: e.message });
    }

    try {
      const models = await db.loadModels();
      models[modelId] = {
        url: modelId,
        categories: [category],
        authors: [userId],
        quantizedBPWs: results.filter((r) => r.pushed && !r.drafter).map((r) => r.bpw ?? r.variant),
        results,
        completedAt: Date.now(),
      };
      await db.saveModels(models);
      await db.patchJob(jobId, {
        status: db.JOB_STATUS[outcome.status],
        // Against job.quote, to refit the quote from what jobs really cost.
        actualCost: spend,
        completedAt: Date.now(),
        partialResults: results,
        ...(error ? { failedAt: Date.now(), error: sanitizeErrorText(error) } : {}),
      });
    } catch (e) {
      log.error('Completion bookkeeping failed', { error: e.message });
    }
  }

  const handleError = (err) => finish(
    variants.map((v) => ({ bpw: v, variant: v, url: null, pushed: false, reused: false, error: err.message })),
    { error: err.message }
  );

  // A resume with no controller left to read: the card is still counting, so
  // end it with the reason.
  if (lost) {
    await handleError(new Error(lost));
    return { thread };
  }

  // RunPod EXL3: one pod per variant, in parallel. Each run_runpod_job grabs
  // its own pod (unique name tag -> safe orphan cleanup) and quantizes a single
  // bpw, so per-pod volume is small (easier to find stock) and the variants
  // finish concurrently instead of one after another. Progress from all pods is
  // aggregated into a single card, one field per bpw.
  if (provider === 'runpod' && format === 'exl3') {
    await db.patchJob(jobId, { status: db.JOB_STATUS.running, ...(resumeFrom ? {} : { startedAt }) });

    // Pod ids as the controllers announce them. /stop reads them back off the
    // job: the controller log is the other copy, and that one is only reachable
    // while the controller record still matches this job.
    const podIds = new Set(job.podIds ?? []);
    // For "Cost so far": pods still up bill by the hour since they were seen,
    // and the ones that are done by their [cost] lines.
    const livePods = new Map();
    let spentDone = 0;

    const pstate = {};
    variants.forEach((v) => {
      pstate[v] = { variant: v, stage: 'Provisioning', overall: 0, provStep: 1 };
    });
    // The rows the card draws. Normally the requested bitrates, but a job that
    // has to build its own donor first shows that too.
    let renderVariants = variants;
    let lastFrame = '';
    renderParallel = throttle(async () => {
      const now = Date.now();
      let spent = spentDone;
      for (const p of livePods.values()) spent += (p.rate * (now - p.at)) / 3_600_000;
      const embed = cards.progressCard(job, {
        rows: renderVariants.map((v) => pstate[v]),
        startedAt,
        spent: livePods.size || spentDone ? spent : null,
        estimate,
      });
      // The cost ticks on its own, so compare the card without it: an edit only
      // goes out when a row actually moved.
      const frame = JSON.stringify(embed.toJSON().fields.filter((f) => f.name !== 'Cost so far'));
      if (frame === lastFrame) return;
      lastFrame = frame;
      try {
        await progressMsg.edit({ embeds: [embed] });
      } catch (err) {
        log.debug(`progress card edit failed: ${err.message}`);
      }
    });
    renderParallel();

    // Run one variant on its own pod, retrying the WHOLE thing on failure.
    // run_runpod_job can drop a variant to a transient post-create error
    // (SSH/API blip, rate limit) that spikes under concurrency; a fresh attempt
    // almost always succeeds, and it self-heals in the card instead of leaving
    // a dead "Failed" line. Each attempt's pod self-terminates, so retries
    // never stack cost. The retry gate (err.retryable !== false) lives in
    // runVariantWithRetry: a signal-killed or pod-created failure is terminal,
    // so cancelling a broken model can't respawn a controller (the runaway).
    const MAX_ATTEMPTS = 3;

    const ROW_KEYS = ['stage', 'overall', 'message', 'provStep', 'scStage', 'gpu', 'layer', 'layers', 'etaAt', 'dl'];
    let activeResume = resumeFrom;

    // Progress handler shared by a fresh run and a resumed one, so a reattached
    // job draws the same card the original was drawing.
    const onGroupProgress = (stateKeys) => (d) => {
      if (d.podId && !podIds.has(d.podId)) {
        podIds.add(d.podId);
        db.patchJob(jobId, { podIds: [...podIds] }).catch((err) =>
          log.debug(`could not record pod ${d.podId}: ${err.message}`)
        );
      }
      if (d.podId && d.rate && !livePods.has(d.podId)) {
        livePods.set(d.podId, { rate: d.rate, at: d.podAt || Date.now(), group: stateKeys[0] });
      }
      const targets = d.currentBPW && stateKeys.includes(d.currentBPW) ? [d.currentBPW] : stateKeys;
      for (const kKey of targets) {
        const row = { ...pstate[kKey] };
        for (const k of ROW_KEYS) if (d[k] !== undefined && d[k] !== null) row[k] = d[k];
        pstate[kKey] = row;
      }
      renderParallel();
    };

    function settle(stateKeys, costs) {
      for (const [id, p] of livePods) if (p.group === stateKeys[0]) livePods.delete(id);
      spentDone += (costs || []).reduce((a, c) => a + c.cost, 0);
    }

    function markComplete(stateKeys, vs, res) {
      const byVariant = new Map((res || []).map((r) => [String(r.variant ?? r.bpw), r]));
      stateKeys.forEach((kKey, idx) => {
        const r = byVariant.get(String(vs[idx]));
        pstate[kKey] = {
          ...pstate[kKey],
          stage: r?.pushed ? 'Complete' : 'Failed',
          overall: r?.pushed ? 100 : pstate[kKey].overall,
          error: r?.error ?? null,
        };
      });
      renderParallel();
    }

    function markFailed(stateKeys, err) {
      for (const kKey of stateKeys) pstate[kKey] = { ...pstate[kKey], stage: 'Failed', error: err.message };
      renderParallel();
    }

    async function runGroup(vs, over = {}) {
      const v = vs[0];
      const stateKeys = over.donor ? [DONOR_KEY] : vs;
      const effSc = over.sc ?? sc;
      const spent = [];
      const withSpend = (res) => {
        if (res?.length && spent.length) {
          res[0].podCost = { cost: spent.reduce((a, c) => a + c.cost, 0), pods: spent };
        }
        return res;
      };
      const handle = activeResume?.get(over.donor ? DONOR_KEY : v)
        ?? (over.donor ? activeResume?.get(v) : undefined);
      if (handle) {
        try {
          const res = await attachToCli(handle, {
            variants: vs, onProgress: onGroupProgress(stateKeys), sc: effSc,
          });
          if (res[0]?.podCosts) spent.push(...res[0].podCosts);
          settle(stateKeys, res[0]?.podCosts);
          markComplete(stateKeys, vs, res);
          return withSpend(res);
        } catch (err) {
          if (err.podCosts) spent.push(...err.podCosts);
          settle(stateKeys, err.podCosts);
          markFailed(stateKeys, err);
          return withSpend(vs.map((x) => ({ bpw: x, variant: x, url: null, pushed: false, reused: false, duration: '', error: err.message })));
        }
      }
      if (activeResume) {
        const err = new Error('Interrupted by a bot restart');
        markFailed(stateKeys, err);
        return vs.map((x) => ({ bpw: x, variant: x, url: null, pushed: false, reused: false, duration: '', error: err.message }));
      }
      try {
        return withSpend(await runVariantWithRetry(v, {
          maxAttempts: MAX_ATTEMPTS,
          run: async () => {
            const res = await runViaCli({
              jobId,
              modelId,
              variants: vs,
              hfOrg: config.HF_ORG,
              testPrompt,
              codebook,
              visionBits,
              headBits,
              gpuCount,
              subfolder,
              sc,
              scLite,
              mtpBits,
              ngramBits,
              hq,
              donorRepo,
              minVram,
              maxRuntimeH: podRuntimeHours({
                sc: effSc, scLite: over.scLite ?? scLite, sizeGb, isMoe, nVariants: vs.length,
              }),
              ...over,
              onProgress: onGroupProgress(stateKeys),
            }).catch((err) => {
              if (err.podCosts) spent.push(...err.podCosts);
              settle(stateKeys, err.podCosts);
              throw err;
            });
            if (res[0]?.podCosts) spent.push(...res[0].podCosts);
            settle(stateKeys, res[0]?.podCosts);
            markComplete(stateKeys, vs, res);
            return res;
          },
          onRetry: (next, max) => {
            for (const kKey of stateKeys) {
              pstate[kKey] = { ...pstate[kKey], stage: 'Retrying', overall: 0, message: `attempt ${next}/${max}` };
            }
            renderParallel();
          },
        }));
      } catch (err) {
        markFailed(stateKeys, err);
        return withSpend(vs.map((x) => ({ bpw: x, variant: x, url: null, pushed: false, reused: false, duration: '', error: err.message })));
      }
    }

    let effDonorRepo = donorRepo;
    let donorResult = null;
    if (sc && !effDonorRepo && donorBpw) {
      renderVariants = [DONOR_KEY, ...variants];
      pstate[DONOR_KEY] = {
        variant: donorBpw,
        label: `${donorBpw} bpw donor`,
        stage: 'Provisioning',
        overall: 0,
        provStep: 1,
      };
      for (const v of variants) pstate[v] = { ...pstate[v], stage: 'Queued', message: 'Waiting for the donor' };
      renderParallel();
      const res = await runGroup([donorBpw], {
        donor: true, sc: false, scLite: false, donorRepo: null, mtpBits: null, ngramBits: null, hq: null,
      });
      effDonorRepo = res?.[0]?.url
        ? res[0].url.replace('https://huggingface.co/', '')
        : null;
      if (!effDonorRepo) {
        const afterDonor = (await db.loadJobs().catch(() => ({})))[jobId];
        const donorResults = [{ ...res[0], donor: true }];
        if (afterDonor?.status === db.JOB_STATUS.stopped) {
          renderParallel.cancel();
          await progressMsg
            .edit({
              embeds: [cards.stoppedCard(afterDonor, {
                where: whereNow(renderVariants.map((kKey) => pstate[kKey])),
                spend: jobSpend(donorResults),
                startedAt,
              })],
              components: [],
            })
            .catch((err) => log.debug(`stopped card edit failed: ${err.message}`));
          await db.patchJob(jobId, { actualCost: jobSpend(donorResults), partialResults: donorResults }).catch(() => {});
          return { thread };
        }
        const why = cards.errorLine(res?.[0]?.error || 'no upload URL seen');
        await finish([{ ...res[0], donor: true },
          ...variants.map((v) => ({ bpw: v, variant: v, url: null, pushed: false, reused: false,
            error: `The ${donorBpw} bpw donor failed: ${why}` }))]);
        return { thread };
      }
      donorResult = { ...res[0], donor: true };
      log.info(`built SC donor ${effDonorRepo} for ${modelId}`);
      await db.patchJob(jobId, { donorRepo: effDonorRepo })
        .catch((err) => log.debug(`could not record donor: ${err.message}`));
      // Clear resume state so SC variants launch normally after a resumed donor finishes.
      activeResume = null;
    }

    const groups = podGroups(variants, sc);
    const settled = await Promise.all(
      // Stagger starts so 3 controllers don't hit the RunPod API in lockstep.
      groups.map((g, i) =>
        new Promise((r) => setTimeout(r, i * 4000))
          // The drafter rides on the first pod only; one copy is enough.
          .then(() => runGroup(g, { donorRepo: effDonorRepo, draftModel: i === 0 ? draftModel : null }))
      )
    );
    // Killing the controllers fails every variant, so the normal completion
    // path would post a failure over the stop. A stopped job is already final.
    const after = (await db.loadJobs().catch(() => ({})))[jobId];
    const results = [...(donorResult ? [donorResult] : []), ...settled.flat()];
    if (after?.status === db.JOB_STATUS.stopped) {
      renderParallel.cancel();
      await progressMsg
        .edit({
          embeds: [cards.stoppedCard(after, {
            where: whereNow(renderVariants.map((v) => pstate[v])), spend: jobSpend(results), startedAt,
          })],
          components: [],
        })
        .catch((err) => log.debug(`stopped card edit failed: ${err.message}`));
      await db.patchJob(jobId, { actualCost: jobSpend(results), partialResults: results }).catch(() => {});
    } else {
      await finish(results);
    }
    return { thread };
  }

  await handleError(new Error(`Unsupported execution target: provider=${provider}, format=${format}`));
  return { thread };
}

// Retry

const VRAM_TIERS = [24, 32, 48, 80, 96];
const inFlightRetries = new Set();

/**
 * The floor a retry should rent at. Out of memory on one card means the next
 * size up, whether it was the GPU or the pod's RAM that ran out: RunPod gives
 * bigger cards bigger pods.
 */
export function retryMinVram(errors, prev = null) {
  if (!errors.some((e) => /^Out of (GPU memory|system RAM)/.test(String(e || '')))) return prev;
  const card = Math.max(prev || 24, ...errors.map((e) => Number(/\((\d+) GB card\)/.exec(e || '')?.[1] || 0)));
  return VRAM_TIERS.find((t) => t > card) ?? 96;
}

// Fields a retry starts afresh rather than copies.
const RUN_STATE = ['status', 'createdAt', 'approvedAt', 'approvedBy', 'startedAt', 'resumedAt', 'completedAt',
  'failedAt', 'stoppedAt', 'stoppedBy', 'stoppedPods', 'rejectedAt', 'rejectedBy', 'error', 'threadId',
  'progressMessageId', 'cardMessageId', 'resultMessageId', 'podIds', 'partialResults', 'actualCost', 'quote',
  'retriedAs'];

/**
 * The Retry button on a failed or partial result: a new request for what did
 * not land, posted for approval like any other. The requester or an admin.
 */
export async function handleRetry(interaction) {
  const jobId = interaction.customId.split(':')[2];
  const reply = (content) => interaction.reply({ content, flags: MessageFlags.Ephemeral });
  if (inFlightRetries.has(jobId)) return reply('This job was already retried.');
  inFlightRetries.add(jobId);
  try {
    const job = (await db.loadJobs())[jobId];
    if (!job) return reply('That job is no longer on record.');
    if (job.userId !== interaction.user.id && !config.ADMIN_IDS.includes(interaction.user.id)) {
      return reply('Only the requester or an admin can retry this.');
    }
    if (job.retriedAs) return reply('This job was already retried.');
    // The quote and the balance below can take longer than the 3 seconds
    // Discord gives a button to answer.
    await interaction.deferUpdate();
    const channel = await interaction.client.channels.fetch(job.channelId).catch(() => null);
    if (!channel) {
      return interaction.followUp({ content: 'The channel this job came from is gone.', flags: MessageFlags.Ephemeral });
    }
    const failed = (job.partialResults || []).filter((r) => !r.pushed && !r.donor && !r.drafter);
    const variants = failed.length ? failed.map((r) => String(r.variant ?? r.bpw)) : job.variants;
    const minVram = retryMinVram(failed.map((r) => r.error), job.minVram);
    const id = randomUUID();
    const fresh = Object.fromEntries(Object.entries(job).filter(([k]) => !RUN_STATE.includes(k)));
    const next = {
      ...fresh,
      id,
      status: db.JOB_STATUS.pending_approval,
      createdAt: Date.now(),
      variants,
      bpws: variants.map(Number),
      minVram,
      alreadyUploaded: [],
      retryOf: jobId,
    };
    const needsDonor = !!(next.sc && !next.donorRepo && next.donorBpw);
    const retryCostOpts = { ...(job.costOpts || {}), needsDonor, minVram: minVram || undefined };
    next.costOpts = retryCostOpts;
    const q = await quoteCost(variants.length, retryCostOpts).catch(() => null);
    const bal = await getBalance().catch(() => null);
    next.card = { ...(job.card || {}), ...quoteFacts(q), balance: bal?.balance ?? null, options: optionsLine(next),
                  note: null };
    if (q) next.quote = { low: q.low, high: q.high, live: q.live, card: q.best?.id ?? null };
    await db.upsertJob(next);
    await db.patchJob(jobId, { retriedAs: id });
    await postRequest({ channel, client: interaction.client, job: next });
    // The button has done its job.
    await interaction.editReply({ components: [] });
  } finally {
    inFlightRetries.delete(jobId);
  }
}
