import { MessageFlags, ActionRowBuilder, ButtonBuilder, ButtonStyle } from 'discord.js';
import { getLogger } from '../logger.js';
import * as controlPlane from '../services/controlPlane.js';
import * as embeds from '../utils/embeds.js';
import { stoppedCard, threadRow } from '../utils/cards.js';
import { isAdmin, isQuanter } from '../services/access.js';
import { providerTag } from '../services/jobView.js';
import { toUserMessage } from '../errors/taxonomy.js';
import { STOPPABLE_STATUS_QUERY } from '../utils/jobStatus.js';

export { STOPPABLE_STATUS_QUERY };

const log = getLogger('cmd:stop');

const STOPPABLE = [
  controlPlane.JOB_STATUS.queued,
  controlPlane.JOB_STATUS.running,
  controlPlane.JOB_STATUS.interrupted,
];

const stopping = new Set();

export function stopButtons(jobId) {
  return new ActionRowBuilder().addComponents(
    new ButtonBuilder().setCustomId(`bq:stop:${jobId}`).setLabel('Stop').setStyle(ButtonStyle.Danger)
  );
}

/**
 * Admins stop any job; requesters can stop their own CatBench job; quanters can stop their own quant job.
 */
export async function canStop({ userId, member, job }) {
  if (isAdmin(userId)) return true;
  const ownerId = job?.requester_id ?? job?.userId;
  if (!job || ownerId !== userId) return false;
  if (job.kind === 'catbench') return true;
  return isQuanter(member);
}

/** Stop an active job through the FastAPI control plane. */
export async function stopJob(job, { by, reason = '' } = {}) {
  const res =
    job.kind === 'catbench'
      ? await controlPlane.stopCatbenchJob(job.id, { stoppedBy: by, reason })
      : await controlPlane.stopJob(job.id, { stoppedBy: by, reason });
  const terminated = res?.terminated_instances ?? [];
  const failed = res?.failed_instances ?? [];
  log.warn(
    `Job ${job.id} stopped by ${by}: terminated ${terminated.join(', ') || 'none'}` +
      `${failed.length ? ` (failed ${failed.join(', ')})` : ''}`
  );
  return {
    job: res?.job || job,
    terminated,
    failed,
  };
}

async function announceStopped(client, job) {
  if (!job) return;
  const meta = job.metadata || {};
  const channelId = meta.channel_id ?? job.channelId;
  const cardMessageId = meta.card_message_id ?? job.cardMessageId;
  const threadId = meta.thread_id ?? job.threadId;
  const progressMessageId = meta.progress_message_id ?? job.progressMessageId;

  const channel = channelId ? await client.channels.fetch(channelId).catch(() => null) : null;
  const thread = threadId ? await client.channels.fetch(threadId).catch(() => null) : null;

  if (channel && cardMessageId) {
    const card = await channel.messages.fetch(cardMessageId).catch(() => null);
    await card?.edit({ components: thread ? [threadRow(thread.url)] : [] }).catch(() => {});
  }
  if (thread && progressMessageId) {
    const msg = await thread.messages.fetch(progressMessageId).catch(() => null);
    await msg?.edit({ embeds: [stoppedCard(job)], components: [] }).catch(() => {});
  } else if (job.kind === 'catbench' && channel && progressMessageId) {
    const msg = await channel.messages.fetch(progressMessageId).catch(() => null);
    await msg?.edit({ components: [] }).catch(() => {});
  }
}

function summary(result) {
  const terminated = result.terminated || [];
  const failed = result.failed || [];
  const inst = terminated.length
    ? `Terminated ${terminated.join(', ')}.`
    : 'No active compute instance needed termination.';
  const bad = failed.length
    ? ` Failed to terminate ${failed.join(', ')}; check provider console.`
    : '';
  return `${inst}${bad}`;
}

async function resolveJob(userId, wanted) {
  const resp = await controlPlane.listJobs({ status: STOPPABLE_STATUS_QUERY, limit: 50 });
  const live = resp?.jobs ?? [];
  if (wanted) {
    const key = wanted.trim().toLowerCase();
    return live.find((j) => j.id.toLowerCase() === key || j.id.toLowerCase().startsWith(key)) ?? null;
  }
  return (
    live
      .filter((j) => (j.requester_id ?? j.userId) === userId)
      .sort((a, b) => (b.started_at ?? b.created_at ?? 0) - (a.started_at ?? a.created_at ?? 0))[0] ?? null
  );
}

/** Autocomplete for `/stop job:<id>`. */
export async function autocompleteStop(interaction) {
  const typed = (interaction.options.getFocused() || '').trim().toLowerCase();
  const admin = isAdmin(interaction.user.id);
  const resp = await controlPlane
    .listJobs({ status: STOPPABLE_STATUS_QUERY, limit: 25 })
    .catch(() => ({ jobs: [] }));
  const jobs = (resp?.jobs ?? []).filter((j) => admin || (j.requester_id ?? j.userId) === interaction.user.id);
  const choices = jobs
    .filter((j) => {
      if (!typed) return true;
      const id = String(j.id || '').toLowerCase();
      const model = String(j.model_id ?? j.modelId ?? '').toLowerCase();
      return id.startsWith(typed) || model.includes(typed);
    })
    .slice(0, 25)
    .map((j) => ({
      name: `${String(j.id).slice(0, 8)} - ${j.model_id ?? j.modelId} (${providerTag(j)})`.slice(0, 100),
      value: String(j.id),
    }));
  return interaction.respond(choices);
}

async function liveJobList() {
  const resp = await controlPlane
    .listJobs({ status: STOPPABLE_STATUS_QUERY, limit: 10 })
    .catch(() => ({ jobs: [] }));
  return (resp?.jobs ?? [])
    .map((j) => `\`${String(j.id).slice(0, 8)}\` · \`${j.model_id}\` · ${providerTag(j)} · <@${j.requester_id}>`)
    .join('\n');
}

/** /stop [job]: no job means the caller's own active job. */
export async function handleStop(interaction) {
  await interaction.deferReply({ flags: MessageFlags.Ephemeral });

  const wanted = interaction.options.getString('job');
  const job = await resolveJob(interaction.user.id, wanted);
  if (!job) {
    const list = isAdmin(interaction.user.id) ? await liveJobList() : '';
    return interaction.editReply({
      embeds: [
        embeds.error(
          'Nothing to stop',
          wanted
            ? `No running job matches \`${wanted}\`.`
            : ['You have no running job.', list && `\nRunning now:\n${list}`].filter(Boolean).join('\n')
        ),
      ],
    });
  }

  if (stopping.has(job.id)) {
    return interaction.editReply({ embeds: [embeds.warning('Already stopping', 'That job is being stopped.')] });
  }
  stopping.add(job.id);
  try {
    if (!(await canStop({ userId: interaction.user.id, member: interaction.member, job }))) {
      return interaction.editReply({
        embeds: [
          embeds.error('Not allowed', 'An admin can stop any job; quanters and CatBench requesters can stop their own.'),
        ],
      });
    }
    const result = await stopJob(job, { by: interaction.user.id });
    await announceStopped(interaction.client, result.job);
    return interaction.editReply({
      embeds: [embeds.warning(`Stopped \`${job.model_id ?? job.modelId}\``, summary(result))],
    });
  } finally {
    stopping.delete(job.id);
  }
}

/** The Stop button on request cards, progress embeds, and CatBench embeds. */
export async function handleStopButton(interaction) {
  const jobId = interaction.customId.split(':')[2];
  if (!jobId) return false;
  if (stopping.has(jobId)) {
    await interaction.reply({
      content: 'That job is already being stopped.',
      flags: MessageFlags.Ephemeral,
    });
    return true;
  }
  stopping.add(jobId);
  try {
    let job;
    try {
      job = await controlPlane.getJob(jobId);
    } catch (err) {
      if (err?.status === 404) {
        await interaction.reply({ content: 'That job is no longer available.', flags: MessageFlags.Ephemeral });
        return true;
      }
      throw err;
    }

    if (!(await canStop({ userId: interaction.user.id, member: interaction.member, job }))) {
      await interaction.reply({
        content: 'An admin can stop any job; quanters and CatBench requesters can stop their own.',
        flags: MessageFlags.Ephemeral,
      });
      return true;
    }
    if (!STOPPABLE.includes(job.status)) {
      await interaction.reply({
        content: `That job is not running (status: ${job.status}).`,
        flags: MessageFlags.Ephemeral,
      });
      return true;
    }

    await interaction.deferUpdate();
    let result;
    try {
      result = await stopJob(job, { by: interaction.user.id });
    } catch (err) {
      await interaction.followUp({ content: toUserMessage(err), flags: MessageFlags.Ephemeral }).catch(() => {});
      return true;
    }
    await announceStopped(interaction.client, result.job);
    await interaction.followUp({ content: summary(result), flags: MessageFlags.Ephemeral }).catch(() => {});
  } finally {
    stopping.delete(jobId);
  }
  return true;
}
