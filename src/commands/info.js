import { MessageFlags } from 'discord.js';
import config from '../config.js';
import * as db from '../services/db.js';
import * as detached from '../services/detached.js';
import * as embeds from '../utils/embeds.js';
import { getBalance } from '../services/runpod.js';
import { activeLines, historyLines, liveControllers } from '../services/jobView.js';

const reply = (interaction, embed) => interaction.reply({ embeds: [embed], flags: MessageFlags.Ephemeral });

export function joinLinesCapped(lines, maxChars = 3900) {
  const full = lines.join('\n');
  if (full.length <= maxChars) return full;
  const out = [];
  let len = 0;
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const next = out.length ? len + 1 + line.length : line.length;
    const afterRemaining = lines.length - (i + 1);
    const reserve = afterRemaining > 0 ? 1 + `...and ${afterRemaining} more`.length : 0;
    if (next + reserve > maxChars) {
      out.push(`...and ${lines.length - i} more`);
      break;
    }
    out.push(line);
    len = next;
  }
  return out.join('\n');
}

export async function handleHistory(interaction) {
  const lines = historyLines(await db.loadJobs().catch(() => ({})));
  return reply(interaction, embeds.info('Recent Jobs', joinLinesCapped(lines) || 'No jobs yet.'));
}

export async function handleQueueStatus(interaction) {
  const [jobs, settings] = await Promise.all([
    db.loadJobs().catch(() => ({})),
    db.loadSettings().catch(() => ({})),
  ]);
  const lines = activeLines(jobs);
  const parts = [
    settings.paused ? '**Paused:** new jobs wait for `/resume`' : '',
    ...lines,
  ].filter(Boolean);
  return reply(interaction, embeds.info('Queue', joinLinesCapped(parts) || 'Nothing running or waiting.'));
}

export async function handleHealth(interaction) {
  await interaction.deferReply({ flags: MessageFlags.Ephemeral });
  const [jobs, settings, bal] = await Promise.all([
    db.loadJobs().catch(() => ({})),
    db.loadSettings().catch(() => ({})),
    getBalance(),
  ]);
  const uptimeSec = Math.floor(process.uptime());
  const uptime =
    uptimeSec > 3600
      ? `${Math.floor(uptimeSec / 3600)}h ${Math.floor((uptimeSec % 3600) / 60)}m`
      : `${Math.floor(uptimeSec / 60)}m ${uptimeSec % 60}s`;
  const vals = Object.values(jobs);
  const running = vals.filter((j) => j.status === db.JOB_STATUS.running).length;
  const pending = vals.filter((j) => j.status === db.JOB_STATUS.pending_approval).length;
  const image = (config.RUNPOD_IMAGE || '').split(':').pop();

  return interaction.editReply({
    embeds: [
      embeds.info('Health', [
        `**Uptime:** ${uptime}${settings.paused ? '  ·  **paused**' : ''}`,
        `**Jobs:** ${running} running, ${pending} awaiting approval, ${liveControllers(detached.list()).length} controller(s) alive`,
        `**RunPod:** ${bal ? `$${bal.balance.toFixed(2)} balance, $${bal.spendPerHr.toFixed(2)}/h now` : 'balance unavailable'}`,
        image ? `**Image:** \`${image.slice(0, 19)}\`` : '',
        `**Node:** ${process.version}`,
      ].filter(Boolean).join('\n')),
    ],
  });
}
