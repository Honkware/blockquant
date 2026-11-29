import { MessageFlags } from 'discord.js';
import { getLogger } from '../logger.js';
import { isAdmin } from '../services/access.js';
import * as controlPlane from '../services/controlPlane.js';
import { requestCard, threadRow } from '../utils/cards.js';
import { attachJobStream } from './quant.js';
import { stopButtons } from './stop.js';
import { toUserMessage } from '../errors/taxonomy.js';

const log = getLogger('cmd:approval');

const inFlightActions = new Set();

/**
 * Handle Approve / Deny buttons on a pending quant request (`bq:approve:<id>`, `bq:deny:<id>`).
 */
export async function handleApproval(interaction) {
  const [ns, action, jobId] = interaction.customId.split(':');
  if (ns !== 'bq' || !jobId || !['approve', 'deny'].includes(action)) return false;

  if (!isAdmin(interaction.user.id)) {
    await interaction.reply({
      content: 'Only an admin can approve or deny requests.',
      flags: MessageFlags.Ephemeral,
    });
    return true;
  }

  if (inFlightActions.has(jobId)) {
    await interaction.reply({
      content: 'This request is already being handled.',
      flags: MessageFlags.Ephemeral,
    });
    return true;
  }
  inFlightActions.add(jobId);

  try {
    let job;
    try {
      job = await controlPlane.getJob(jobId);
    } catch (err) {
      if (err?.status === 404) {
        await interaction.reply({
          content: 'That request is no longer available.',
          flags: MessageFlags.Ephemeral,
        });
        return true;
      }
      throw err;
    }

    if (job.status !== controlPlane.JOB_STATUS.pending_approval) {
      await interaction.reply({
        content: `This request was already handled (status: ${job.status}).`,
        flags: MessageFlags.Ephemeral,
      });
      return true;
    }

    if (action === 'deny') {
      const updated = await controlPlane.denyJob(jobId, {
        rejectedBy: interaction.user.id,
      });
      await interaction.update({
        embeds: [requestCard(updated || job, { state: 'denied', by: interaction.user.id, at: Date.now() })],
        components: [],
      });
      log.info(`Request ${jobId} denied by ${interaction.user.tag}`);
      return true;
    }

    let approved;
    try {
      // The request card explicitly flags RunPod fallback spend before an admin clicks Approve.
      approved = await controlPlane.approveJob(jobId, {
        approvedBy: interaction.user.id,
        ackRunpodSpend: true,
      });
    } catch (err) {
      const msg = err?.detail || toUserMessage(err);
      await interaction.reply({
        content: msg,
        flags: MessageFlags.Ephemeral,
      });
      return true;
    }

    await interaction.update({
      embeds: [requestCard(approved || job, { state: 'approved', by: interaction.user.id, at: Date.now() })],
      components: [stopButtons(jobId)],
    });
    log.info(`Request ${jobId} approved by ${interaction.user.tag}`);

    attachJobStream({
      client: interaction.client,
      job: approved || job,
      channel: interaction.channel,
      onThread: (t) =>
        interaction.message
          .edit({ components: [threadRow(t.url, stopButtons(jobId).components)] })
          .catch(() => {}),
    }).catch((err) => {
      log.error(`Failed to attach stream for approved job ${jobId}`, { error: err.message });
    });

    return true;
  } finally {
    inFlightActions.delete(jobId);
  }
}

/**
 * Handle Cancel button (`bq:cancel:<id>`) on a pending request card.
 * Allowed for the original requester or an admin while the job is pending_approval.
 */
export async function handleCancelButton(interaction) {
  const [ns, action, jobId] = interaction.customId.split(':');
  if (ns !== 'bq' || action !== 'cancel' || !jobId) return false;

  if (inFlightActions.has(jobId)) {
    await interaction.reply({
      content: 'This request is already being handled.',
      flags: MessageFlags.Ephemeral,
    });
    return true;
  }
  inFlightActions.add(jobId);

  try {
    let job;
    try {
      job = await controlPlane.getJob(jobId);
    } catch (err) {
      if (err?.status === 404) {
        await interaction.reply({
          content: 'That request is no longer available.',
          flags: MessageFlags.Ephemeral,
        });
        return true;
      }
      throw err;
    }

    const requesterId = job.requester_id ?? job.userId;
    if (requesterId !== interaction.user.id && !isAdmin(interaction.user.id)) {
      await interaction.reply({
        content: 'Only the requester or an admin can cancel this request.',
        flags: MessageFlags.Ephemeral,
      });
      return true;
    }

    if (job.status !== controlPlane.JOB_STATUS.pending_approval) {
      await interaction.reply({
        content: `This request can no longer be cancelled (status: ${job.status}).`,
        flags: MessageFlags.Ephemeral,
      });
      return true;
    }

    const cancelled = await controlPlane.cancelJob(jobId, {
      cancelledBy: interaction.user.id,
    });
    await interaction.update({
      embeds: [requestCard(cancelled || job, { state: 'cancelled', by: interaction.user.id, at: Date.now() })],
      components: [],
    });
    log.info(`Request ${jobId} cancelled by ${interaction.user.tag}`);
    return true;
  } finally {
    inFlightActions.delete(jobId);
  }
}
