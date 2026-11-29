import { MessageFlags } from 'discord.js';
import os from 'node:os';
import { isAdmin } from '../services/access.js';
import * as controlPlane from '../services/controlPlane.js';
import { counts } from '../services/jobView.js';
import * as embeds from '../utils/embeds.js';

function formatProviderAdmin(name, info) {
  if (!info) return `${name}: unconfigured`;
  const status = info.available ? 'available' : 'unavailable';
  const bits = [status];
  if (info.balance != null) {
    if (info.unit === 'usd') bits.push(`$${Number(info.balance).toFixed(2)} balance`);
    else bits.push(`${Number(info.balance).toFixed(1)} ${String(info.unit || 'CU').toUpperCase()}`);
  }
  if (info.rate_per_hour != null) {
    if (info.unit === 'usd') bits.push(`$${Number(info.rate_per_hour).toFixed(2)}/h`);
    else bits.push(`${Number(info.rate_per_hour).toFixed(1)} ${String(info.unit || 'CU').toUpperCase()}/h`);
  }
  if (info.details?.eligible_accounts != null && info.details?.total_accounts != null) {
    bits.push(`${info.details.eligible_accounts}/${info.details.total_accounts} accounts ready`);
  }
  return `${name}: ${bits.join(', ')}`;
}

/**
 * /config show | /config quanter-role [role]
 */
export async function handleConfig(interaction) {
  if (!isAdmin(interaction.user.id)) {
    return interaction.reply({
      embeds: [embeds.error('Forbidden', 'Admin only.')],
      flags: MessageFlags.Ephemeral,
    });
  }

  const sub = interaction.options.getSubcommand(false) || 'quanter-role';

  if (sub === 'show') {
    await interaction.deferReply({ flags: MessageFlags.Ephemeral });
    const [settings, health] = await Promise.all([
      controlPlane.getSettings(),
      controlPlane.getHealth({ admin: true }).catch(() => null),
    ]);
    const roleLabel = settings.quanter_role_id ? `<@&${settings.quanter_role_id}>` : 'none (approval required for all)';
    const lines = [
      `**Paused:** ${settings.paused ? 'yes' : 'no'}`,
      `**Quanter role:** ${roleLabel}`,
      `**Default provider:** \`${settings.default_provider || 'auto'}\``,
      `**Max variants:** ${settings.max_variants ?? 12}`,
      `**Stale pending reminder:** after ${settings.stale_pending_hours ?? 6}h, repeat every ${settings.reminder_interval_hours ?? 12}h`,
      `**KL eval / split:** ${settings.kl_eval ? 'on' : 'off'} / ${settings.kl_split ? 'on' : 'off'}`,
      health?.providers?.colab ? `**Colab:** ${health.providers.colab.available ? 'available' : 'unavailable'}` : null,
      health?.providers?.runpod ? `**RunPod:** ${health.providers.runpod.available ? 'available' : 'unavailable'}` : null,
    ].filter(Boolean);

    return interaction.editReply({
      embeds: [embeds.info('Bot Settings', lines.join('\n'))],
    });
  }

  const role = interaction.options.getRole('role');
  await controlPlane.patchSettings({ quanter_role_id: role ? role.id : null });

  return interaction.reply({
    embeds: [
      role
        ? embeds.success(
            'Quanter role set',
            `Members of <@&${role.id}> can run \`/quant\` without approval (unless RunPod spend fallback triggers), one job at a time, and \`/stop\` their own.`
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
  await controlPlane.patchSettings({ paused: true });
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
  await controlPlane.patchSettings({ paused: false });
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

  const [health, settings, jobsResp] = await Promise.all([
    controlPlane.getHealth({ admin: true }).catch(() => null),
    controlPlane.getSettings().catch(() => ({})),
    controlPlane.listJobs({ limit: 200 }).catch(() => ({ jobs: [] })),
  ]);

  const byStatus = counts(jobsResp?.jobs ?? []);
  const mem = process.memoryUsage();

  const lines = [
    `**Bot host:** ${os.hostname()} (${os.platform()} ${os.release()})`,
    `**Node:** ${process.version}`,
    `**Memory:** rss=${(mem.rss / 1048576).toFixed(1)}MB heap=${(mem.heapUsed / 1048576).toFixed(1)}MB`,
    `**Control plane:** ${health ? `${health.status} (v${health.version}, active_runs=${health.active_runs})` : 'unreachable'}`,
    `**Paused:** ${settings.paused ? 'yes' : 'no'} (default provider: ${settings.default_provider || 'auto'})`,
    `**${formatProviderAdmin('Colab', health?.providers?.colab)}**`,
    `**${formatProviderAdmin('RunPod', health?.providers?.runpod)}**`,
    `**Jobs:** ${
      Object.entries(byStatus)
        .map(([k, v]) => `${k}=${v}`)
        .join(', ') || 'empty'
    }`,
  ];

  await interaction.editReply({
    embeds: [embeds.info('Diagnostics', lines.join('\n'))],
  });
}
