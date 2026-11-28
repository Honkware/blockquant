import { MessageFlags } from 'discord.js';
import os from 'node:os';
import config from '../config.js';
import * as db from '../services/db.js';
import * as detached from '../services/detached.js';
import { liveControllers } from '../services/jobView.js';
import * as embeds from '../utils/embeds.js';

function isAdmin(userId) {
  return config.ADMIN_IDS.includes(userId);
}

/**
 * /config quanter-role [role]: set the role that skips approval, or clear it
 * by leaving the option off. Stored in the settings file rather than .env
 * because it has to take effect without a restart.
 */
export async function handleConfig(interaction) {
  if (!isAdmin(interaction.user.id)) {
    return interaction.reply({
      embeds: [embeds.error('Forbidden', 'Admin only.')],
      flags: MessageFlags.Ephemeral,
    });
  }

  const role = interaction.options.getRole('role');
  await db.patchSettings({ quanterRoleId: role ? role.id : null });

  return interaction.reply({
    embeds: [
      role
        ? embeds.success(
            'Quanter role set',
            `Members of <@&${role.id}> can run \`/quant\` without approval, one job at a time, and \`/stop\` their own.`
          )
        : embeds.warning('Quanter role cleared', 'Every request needs admin approval again.'),
    ],
    flags: MessageFlags.Ephemeral,
  });
}

export async function handlePause(interaction) {
  if (!isAdmin(interaction.user.id)) {
    return interaction.reply({
      embeds: [embeds.error('Forbidden', 'Admin only.')],
      flags: MessageFlags.Ephemeral,
    });
  }
  await db.patchSettings({ paused: true });
  await interaction.reply({
    embeds: [embeds.warning('Paused', 'New jobs wait for `/resume`. Running jobs keep going; `/stop` ends one.')],
    flags: MessageFlags.Ephemeral,
  });
}

export async function handleResume(interaction) {
  if (!isAdmin(interaction.user.id)) {
    return interaction.reply({
      embeds: [embeds.error('Forbidden', 'Admin only.')],
      flags: MessageFlags.Ephemeral,
    });
  }
  await db.patchSettings({ paused: false });
  await interaction.reply({
    embeds: [embeds.success('Resumed', 'Requests waiting for approval can be approved again.')],
    flags: MessageFlags.Ephemeral,
  });
}

export async function handleDiag(interaction) {
  if (!isAdmin(interaction.user.id)) {
    return interaction.reply({
      embeds: [embeds.error('Forbidden', 'Admin only.')],
      flags: MessageFlags.Ephemeral,
    });
  }

  await interaction.deferReply({ flags: MessageFlags.Ephemeral });

  const [jobs, settings] = await Promise.all([
    db.loadJobs().catch(() => ({})),
    db.loadSettings().catch(() => ({})),
  ]);
  const counts = Object.values(jobs).reduce((acc, job) => {
    const k = job.status ?? 'unknown';
    acc[k] = (acc[k] ?? 0) + 1;
    return acc;
  }, {});
  const mem = process.memoryUsage();
  const controllers = liveControllers(detached.list());

  await interaction.editReply({
    embeds: [
      embeds.info(
        'Diagnostics',
        [
          `**Host:** ${os.hostname()} (${os.platform()} ${os.release()})`,
          `**Node:** ${process.version}`,
          `**Paused:** ${settings.paused ? 'yes' : 'no'}`,
          `**Controllers alive:** ${controllers.length}${controllers.length
            ? ` (${controllers.map((c) => `${c.meta?.modelId ?? c.id} pid ${c.pid}`).join(', ').slice(0, 300)})` : ''}`,
          `**Job DB:** ${
            Object.entries(counts)
              .map(([k, v]) => `${k}=${v}`)
              .join(', ') || 'empty'
          }`,
          `**Memory:** rss=${(mem.rss / 1048576).toFixed(1)}MB heap=${(mem.heapUsed / 1048576).toFixed(1)}MB`,
        ].join('\n')
      ),
    ],
  });
}
