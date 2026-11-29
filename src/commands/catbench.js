import { existsSync, readFileSync } from 'node:fs';
import { AttachmentBuilder, EmbedBuilder } from 'discord.js';
import { getLogger } from '../logger.js';
import config from '../config.js';
import * as hf from '../services/huggingface.js';
import * as gallery from '../services/catbench.js';
import * as upstream from '../services/contribute.js';
import * as controlPlane from '../services/controlPlane.js';
import { sanitizeSvg, renderSvgToPng } from '../utils/svg.js';
import { truncate } from '../utils/format.js';
import { providerDisplay, COLOR as CARD_COLOR } from '../utils/cards.js';
import { stopButtons } from './stop.js';
import { toUserMessage } from '../errors/taxonomy.js';

const log = getLogger('cmd:catbench');

const COLOR = CARD_COLOR.running;
const lastRun = new Map(); // userId -> ms

function cooldownLeft(userId) {
  if (config.ADMIN_IDS.includes(userId)) return 0;
  const prev = lastRun.get(userId);
  if (!prev) return 0;
  return Math.max(0, config.CATBENCH_COOLDOWN_MS - (Date.now() - prev));
}

export function resetCooldowns() {
  lastRun.clear();
}

function resultEmbeds({ name, svgImage, pythonImage, footer }) {
  const head = new EmbedBuilder()
    .setTitle(`CatBench · ${truncate(name, 80)}`)
    .setColor(COLOR)
    .setURL(gallery.GALLERY_URL);
  const embeds = [];
  if (svgImage) embeds.push(head.setImage(svgImage).setDescription('**SVG** · asked for one directly'));
  else embeds.push(head.setDescription('**SVG** · nothing renderable came back'));
  if (pythonImage) {
    embeds.push(
      new EmbedBuilder()
        .setColor(COLOR)
        .setDescription('**Python** · matplotlib, run in a sandbox')
        .setImage(pythonImage)
    );
  }
  if (footer) embeds[embeds.length - 1].setFooter({ text: truncate(footer, 200) });
  return embeds;
}

/**
 * Prefer replyMsg.edit() (bot-token authenticated, never expires at Discord's 15-minute
 * interaction token limit), falling back to interaction.editReply() and channel.send().
 */
async function editProgress(interaction, replyMsg, payload) {
  if (replyMsg && typeof replyMsg.edit === 'function') {
    try {
      await replyMsg.edit(payload);
      return true;
    } catch (err) {
      log.debug(`replyMsg.edit failed: ${err.message}`);
    }
  }
  try {
    await interaction.editReply(payload);
    return true;
  } catch {
    return false;
  }
}

async function deliver(interaction, replyMsg, what, payload) {
  if (replyMsg && typeof replyMsg.edit === 'function') {
    try {
      await replyMsg.edit(payload);
      log.info(`${what} -> message edit`);
      return true;
    } catch (err) {
      log.debug(`${what}: replyMsg.edit failed (${err.message}), trying editReply`);
    }
  }
  try {
    await interaction.editReply(payload);
    log.info(`${what} -> reply`);
    return true;
  } catch (err) {
    const ch =
      interaction.channel ||
      (await interaction.client.channels.fetch(interaction.channelId).catch(() => null));
    if (!ch) {
      log.error(`${what} -> nowhere: token gone (${err.message}) and no channel`);
      return false;
    }
    const at = `<@${interaction.user.id}>`;
    try {
      await ch.send({ ...payload, content: payload.content ? `${at} ${payload.content}` : at });
      log.info(`${what} -> channel`);
      return true;
    } catch (e) {
      log.error(`${what} -> nowhere: ${e.message}`);
      return false;
    }
  }
}

function cachedFooter(entry) {
  if (entry.source === 'upstream') return 'already in the CatBench gallery';
  const day = entry.at ? String(entry.at).slice(0, 10) : 'earlier';
  const engine = [entry.loader, entry.engine].filter(Boolean).join(' ');
  return `benched here ${day}${engine ? ` · ${engine}` : ''}`;
}

async function showCached(interaction, entry) {
  const files = [];
  const image = (file, url, name) => {
    if (file && existsSync(file)) {
      files.push(new AttachmentBuilder(file, { name }));
      return `attachment://${name}`;
    }
    return url || null;
  };
  const svgImage = image(entry.svgFile, entry.svg, 'svg.jpg');
  const pythonImage = image(entry.pythonFile, entry.python, 'python.jpg');

  await interaction.editReply({
    embeds: resultEmbeds({
      name: entry.name,
      svgImage,
      pythonImage,
      footer: cachedFooter(entry),
    }),
    files,
  });
}

async function storedSources(entry) {
  const load = async (file, url) => {
    if (file && existsSync(file)) return readFileSync(file, 'utf8');
    if (!url) return '';
    const res = await fetch(url, { signal: AbortSignal.timeout(20_000) });
    return res.ok ? res.text() : '';
  };
  return {
    svgSource: await load(entry.svgSourceFile, entry.svgSourceUrl),
    pythonSource: await load(entry.pythonSourceFile, entry.pythonSourceUrl),
    upstreamRenderOk: entry.upstreamRenderOk,
  };
}

async function announce(interaction, modelId, sources) {
  let res;
  try {
    res = await upstream.contribute(modelId, sources);
  } catch (err) {
    log.warn(`contribute ${modelId} failed: ${err.message}`);
    res = { ok: false, why: err.message };
  }
  const line = !res.ok
    ? `Not contributed: ${truncate(res.why, 160)}`
    : res.skipped
      ? `\`${res.stem}\` is already in the gallery, nothing to send.`
      : `${res.added ? 'Pushed' : 'Already on the branch'} \`${res.stem}\` · ` +
        `${res.pending} waiting · open the PR when you want: <${res.url}>`;
  log.info(`contribute ${modelId}: ${line}`);
  await interaction.followUp({ content: line }).catch(async () => {
    const ch =
      interaction.channel ||
      (await interaction.client.channels.fetch(interaction.channelId).catch(() => null));
    await ch?.send({ content: `<@${interaction.user.id}> ${line}` }).catch(() => {});
  });
}

export function formatGalleryList(names, maxChars = 3900) {
  const sep = ' · ';
  const full = names.join(sep);
  if (full.length <= maxChars) return full;
  const out = [];
  let len = 0;
  for (let i = 0; i < names.length; i++) {
    const token = names[i];
    const next = out.length ? len + sep.length + token.length : token.length;
    const afterRemaining = names.length - (i + 1);
    const reserve = afterRemaining > 0 ? sep.length + `...and ${afterRemaining} more`.length : 0;
    if (next + reserve > maxChars) {
      out.push(`...and ${names.length - i} more`);
      break;
    }
    out.push(token);
    len = next;
  }
  return out.join(sep);
}

async function showList(interaction) {
  const all = await gallery.listAll();
  if (!all.length) {
    return interaction.editReply({
      content: `Could not reach the CatBench gallery. ${gallery.GALLERY_URL}`,
    });
  }
  const names = all.map((e) => `\`${e.name}\``);
  const body = formatGalleryList(names, 3900);

  const embed = new EmbedBuilder()
    .setTitle(`Benched already · ${all.length}`)
    .setColor(COLOR)
    .setURL(gallery.GALLERY_URL)
    .setDescription(body)
    .setFooter({ text: 'Cached models answer immediately. Uncached models run on Colab or RunPod.' });
  return interaction.editReply({ embeds: [embed] });
}

export async function autocompleteCatbench(interaction) {
  const typed = (interaction.options.getFocused() || '').toLowerCase();
  let all = [];
  try {
    all = await gallery.listAll();
  } catch {
    /* offline */
  }
  const hits = all
    .filter((e) => !typed || e.name.toLowerCase().includes(typed) || e.key.includes(typed))
    .slice(0, 25)
    .map((e) => ({ name: `${e.name} (benched)`.slice(0, 100), value: e.name.slice(0, 100) }));
  return interaction.respond(hits);
}

function stageLabelFromEvent(ev) {
  const stage = String(ev?.stage || ev?.payload?.stage || '').toLowerCase();
  const payload = ev?.payload && typeof ev.payload === 'object' ? ev.payload : ev || {};
  const map = {
    provisioning: 'Provisioning',
    bootstrapping: 'Bootstrapping',
    download: 'Downloading',
    load: 'Loading',
    generate: 'Generating',
    render: 'Rendering',
    preempted: 'Preempted',
    resuming: 'Resuming',
    done: 'Finishing',
  };
  return {
    stage: map[stage] || null,
    detail: payload.msg || null,
  };
}

export async function handleCatbench(interaction) {
  const input = (interaction.options.getString('model') || '').trim();
  const refresh = interaction.options.getBoolean('refresh') ?? false;
  const wantsPr = interaction.options.getBoolean('contribute') ?? false;
  const provider = interaction.options.getString('provider') || 'auto';
  const optRevision = (interaction.options.getString('revision') || '').trim();

  let revision = optRevision;
  let parsed = '';
  try {
    const ref = hf.parseModelRef(input);
    parsed = ref.modelId;
    revision = optRevision || ref.revision;
  } catch {
    /* bare gallery name */
  }

  if (!input) {
    await interaction.deferReply();
    return showList(interaction);
  }

  await interaction.deferReply();
  // Capture the reply message right away so edits use the bot token and survive >15m runs.
  const replyMsg = await interaction.fetchReply().catch(() => null);

  const userId = interaction.user.id;
  const isAdmin = config.ADMIN_IDS.includes(userId);

  if (refresh && !isAdmin) {
    return interaction.editReply({
      content: 'Only an admin can force a re-run. Cached results avoid renting a fresh runtime.',
    });
  }
  if (wantsPr && !isAdmin) {
    return interaction.editReply({
      content: 'Only an admin can contribute a run to the CatBench gallery.',
    });
  }
  if (wantsPr && !upstream.enabled()) {
    return interaction.editReply({
      content: `Contributing is disabled: ${upstream.whyDisabled()}.`,
    });
  }

  let entry = null;
  if (!refresh) {
    try {
      entry = await gallery.lookup(parsed ? gallery.modelRef(parsed, revision) : input);
    } catch (err) {
      log.warn(`gallery lookup failed: ${err.message}`);
    }
  }
  if (entry) {
    await showCached(interaction, entry);
    if (wantsPr && entry.source === 'ours') {
      await announce(interaction, entry.modelId || input, {
        ...(await storedSources(entry)),
        name: entry.name,
      });
    } else if (wantsPr) {
      await interaction
        .followUp({ content: "That entry already belongs to upstream's gallery." })
        .catch(() => {});
    }
    return;
  }

  const modelId = parsed;
  if (!modelId) {
    return interaction.editReply({
      content:
        `\`${truncate(input, 60)}\` is not in the gallery and is not a HuggingFace model ID. ` +
        'Give me `org/model`, or run `/catbench` with no model to see what is benched.',
    });
  }

  const wait = cooldownLeft(userId);
  if (wait) {
    return interaction.editReply({
      content: `You benched a model recently. Try again in ${Math.ceil(wait / 60000)} min.`,
    });
  }

  const name = gallery.benchName(modelId, revision);
  const started = Date.now();

  let gate;
  try {
    gate = await controlPlane.preflightCatbench({
      model_id: modelId,
      revision,
      max_gb: config.CATBENCH_MAX_GB,
    });
  } catch (err) {
    return interaction.editReply({ content: err?.detail || toUserMessage(err) });
  }
  if (!gate?.ok) {
    return interaction.editReply({ content: gate?.error || `Preflight rejected \`${modelId}\`.` });
  }

  let job;
  try {
    job = await controlPlane.createCatbenchJob({
      model_id: gate.model_id || modelId,
      revision: gate.revision ?? revision,
      provider,
      requester_id: userId,
      requester_name: interaction.user.tag || interaction.user.username,
      is_admin: isAdmin,
      max_gb: config.CATBENCH_MAX_GB,
      size_gb: gate.gb,
      format: gate.format || 'bf16',
      ack_runpod_spend: provider === 'runpod',
      metadata: {
        channel_id: interaction.channelId,
        progress_message_id: replyMsg?.id || null,
      },
    });
  } catch (err) {
    const detail = err?.detail || toUserMessage(err);
    if (err?.status === 409 && /ack_runpod_spend|fell back/i.test(detail)) {
      return interaction.editReply({
        content:
          `${detail}\nRe-run \`/catbench\` with \`provider:runpod\` to explicitly run on RunPod.`,
      });
    }
    return interaction.editReply({ content: detail });
  }

  lastRun.set(userId, Date.now());
  if (replyMsg?.id) {
    controlPlane
      .patchJobMetadata(job.id, {
        channel_id: interaction.channelId,
        progress_message_id: replyMsg.id,
      })
      .catch(() => {});
  }

  const provLabel = providerDisplay(job);
  const shortId = String(job.id || '').slice(0, 8);
  let stage = 'Provisioning';
  let detail = `Starting on ${provLabel}`;
  let lastEdit = 0;

  const renderProgress = async () => {
    lastEdit = Date.now();
    const mins = Math.floor((Date.now() - started) / 60000);
    const weightInfo = gate.gb != null ? `~${gate.gb} GB` : 'sizing';
    const embed = new EmbedBuilder()
      .setTitle(`Benching \`${truncate(name, 60)}\``)
      .setColor(COLOR)
      .setDescription(
        `**${stage}** · ${truncate(detail || '...', 120)}\n` +
          `Provider: ${provLabel} · ${weightInfo} · ${mins}m elapsed`
      )
      .setFooter({ text: `Job ${shortId}` });
    await editProgress(interaction, replyMsg, {
      embeds: [embed],
      components: [stopButtons(job.id)],
    });
  };

  await renderProgress();

  const beat = setInterval(() => {
    if (Date.now() - lastEdit < 45_000) return;
    renderProgress().catch(() => {});
  }, 15_000);

  let terminalStatus = null;
  try {
    const sub = controlPlane.streamCatbenchEvents(job.id, {
      onEvent: (ev) => {
        const st = ev?.payload?.status ?? ev?.status;
        if ((ev.kind === 'status' || ev.event === 'status') && controlPlane.TERMINAL_STATUSES.includes(st)) {
          terminalStatus = st;
          return;
        }
        const mapped = stageLabelFromEvent(ev);
        if (mapped.stage) stage = mapped.stage;
        if (mapped.detail) detail = mapped.detail;
        if (Date.now() - lastEdit >= 8000) {
          renderProgress().catch(() => {});
        }
      },
      onError: (err) => log.warn(`CatBench SSE error for ${job.id}: ${err.message}`),
    });
    await sub.done;
  } finally {
    clearInterval(beat);
  }

  const finalJob = await controlPlane
    .getCatbenchJob(job.id)
    .catch(() => ({ ...job, status: terminalStatus || job.status || 'running' }));
  const status = finalJob.status || terminalStatus;

  if (!controlPlane.TERMINAL_STATUSES.includes(status)) {
    log.warn(`CatBench SSE stream closed for non-terminal job ${job.id} (status=${status}); preserving progress UI`);
    return;
  }

  if (status === 'stopped' || status === 'cancelled') {
    return deliver(interaction, replyMsg, `${modelId} stopped`, {
      embeds: [
        new EmbedBuilder()
          .setTitle(`CatBench · ${truncate(name, 80)}`)
          .setColor(CARD_COLOR.idle)
          .setDescription('CatBench run was stopped.')
          .setFooter({ text: `Job ${shortId} · ${provLabel}` }),
      ],
      components: [],
    });
  }

  if (status !== 'completed' || !finalJob.result) {
    return deliver(interaction, replyMsg, `${modelId} failed`, {
      embeds: [
        new EmbedBuilder()
          .setTitle(`CatBench · ${truncate(name, 80)}`)
          .setColor(CARD_COLOR.failed)
          .setDescription(truncate(finalJob.error || 'CatBench run failed.', 300))
          .setFooter({ text: `Job ${shortId} · ${provLabel}` }),
      ],
      components: [],
    });
  }

  const result = finalJob.result;
  const files = [];
  let svgImage = null;
  let svgPng = null;
  if (result.svg) {
    try {
      svgPng = renderSvgToPng(sanitizeSvg(result.svg), 640);
      files.push(new AttachmentBuilder(svgPng, { name: 'svg.png' }));
      svgImage = 'attachment://svg.png';
    } catch (e) {
      log.warn(`svg render failed: ${e.message}`);
    }
  }

  let pythonImage = null;
  let pythonPng = null;
  if (result.python_png_b64) {
    pythonPng = Buffer.from(result.python_png_b64, 'base64');
    files.push(new AttachmentBuilder(pythonPng, { name: 'python.png' }));
    pythonImage = 'attachment://python.png';
  }

  const mins = Math.round((result.wall_seconds || (Date.now() - started) / 1000) / 60);
  const cost =
    result.cost_usd != null && Number(result.cost_usd) > 0
      ? ` · ~$${Number(result.cost_usd).toFixed(2)}`
      : '';
  const provNote = result.provider ? ` · ${result.provider}` : '';

  if (!svgImage && !pythonImage) {
    const why =
      `SVG: ${result.svg_error || 'no render'} · ` +
      `Python: ${result.python_error || 'no render'}`;
    return deliver(interaction, replyMsg, `${modelId} drew nothing usable (${why})`, {
      embeds: [
        new EmbedBuilder()
          .setTitle(`CatBench · ${truncate(name, 80)}`)
          .setColor(COLOR)
          .setURL(gallery.GALLERY_URL)
          .setDescription(`Nothing renderable came back.\n${why}`)
          .setFooter({ text: truncate(`fresh run${provNote} · ${mins}m${cost} · not saved`, 200) }),
      ],
      components: [],
    });
  }

  const grade = gallery.gradeRun(result, { svgPng, pythonPng });
  await deliver(interaction, replyMsg, `${modelId} benched in ${mins}m${cost}`, {
    embeds: resultEmbeds({
      name,
      svgImage,
      pythonImage,
      footer: grade.ok
        ? `fresh run${provNote} · ${mins}m${cost}`
        : `fresh run${provNote} · ${mins}m${cost} · not saved (${truncate(grade.why, 90)})`,
    }),
    files,
    components: [],
  });

  if (!grade.ok) {
    log.info(`not caching ${modelId}: ${grade.why}`);
  } else {
    await gallery
      .saveRun(modelId, {
        jobId: job.id,
        svgPng,
        pythonPng,
        displayName: name,
      })
      .catch((e) => log.warn(`could not cache result: ${e.message}`));
    if (wantsPr) {
      await announce(interaction, modelId, {
        svgSource: result.svg,
        pythonSource: result.python_source,
        upstreamRenderOk: result.upstream_render_ok,
        name,
      });
    }
  }
}
