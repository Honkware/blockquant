import { MessageFlags } from 'discord.js';
import * as controlPlane from '../services/controlPlane.js';
import * as embeds from '../utils/embeds.js';
import { activeLines, historyLines } from '../services/jobView.js';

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
  await interaction.deferReply({ flags: MessageFlags.Ephemeral });

  const modelFilter = (interaction.options?.getString?.('model') || '').trim();
  const userOpt = interaction.options?.getUser?.('user') || null;
  const statusOpt = interaction.options?.getString?.('status') || '';

  const exactModelId = /^[\w.-]+\/[\w.-]+$/.test(modelFilter) ? modelFilter : undefined;
  const resp = await controlPlane
    .listJobs({
      status: statusOpt || 'completed,failed,stopped,rejected,cancelled,interrupted',
      requester_id: userOpt?.id,
      model_id: exactModelId,
      limit: 50,
    })
    .catch(() => ({ jobs: [] }));

  let jobs = resp?.jobs ?? [];
  if (modelFilter && !exactModelId) {
    const needle = modelFilter.toLowerCase();
    jobs = jobs.filter((j) => String(j.model_id ?? j.modelId ?? '').toLowerCase().includes(needle));
  }

  const lines = historyLines(jobs, 15);
  return interaction.editReply({
    embeds: [embeds.info('Recent Jobs', joinLinesCapped(lines, 3900) || 'No matching jobs yet.')],
  });
}

export async function handleQueueStatus(interaction) {
  await interaction.deferReply({ flags: MessageFlags.Ephemeral });

  const [jobsResp, settings] = await Promise.all([
    controlPlane.listJobs({ status: 'pending_approval,queued,running', limit: 50 }).catch(() => ({ jobs: [] })),
    controlPlane.getSettings().catch(() => ({})),
  ]);
  const lines = activeLines(jobsResp?.jobs ?? []);
  const parts = [
    settings.paused ? '**Paused:** new jobs wait for `/resume`' : '',
    ...lines,
  ].filter(Boolean);

  return interaction.editReply({
    embeds: [embeds.info('Queue', joinLinesCapped(parts, 3900) || 'Nothing running or waiting.')],
  });
}

/**
 * Public /health command: shows bot/API liveness, queue counts, and provider availability ONLY.
 * Account balances and burn rates are never exposed here (see admin-only /diag).
 */
export async function handleHealth(interaction) {
  await interaction.deferReply({ flags: MessageFlags.Ephemeral });

  const [health, jobsResp] = await Promise.all([
    controlPlane.getHealth({ admin: false }).catch(() => null),
    controlPlane.listJobs({ status: 'queued,running,pending_approval', limit: 100 }).catch(() => ({ jobs: [] })),
  ]);

  const uptimeSec = Math.floor(process.uptime());
  const uptime =
    uptimeSec > 3600
      ? `${Math.floor(uptimeSec / 3600)}h ${Math.floor((uptimeSec % 3600) / 60)}m`
      : `${Math.floor(uptimeSec / 60)}m ${uptimeSec % 60}s`;

  const jobs = jobsResp?.jobs ?? [];
  const running = jobs.filter((j) => ['queued', 'running'].includes(j.status)).length;
  const pending = jobs.filter((j) => j.status === 'pending_approval').length;

  const colabState = health?.providers?.colab
    ? health.providers.colab.available
      ? 'available'
      : 'unavailable'
    : 'unconfigured';
  const runpodState = health?.providers?.runpod
    ? health.providers.runpod.available
      ? 'available'
      : 'unavailable'
    : 'unconfigured';

  return interaction.editReply({
    embeds: [
      embeds.info(
        'Health',
        [
          `**Uptime:** ${uptime}${health?.paused ? ' · **paused**' : ''}`,
          `**Control plane:** ${health ? `${health.status} (v${health.version})` : 'unreachable'}`,
          `**Jobs:** ${running} active, ${pending} awaiting approval`,
          `**Providers:** Colab ${colabState}, RunPod ${runpodState}`,
          `**Node:** ${process.version}`,
        ].join('\n')
      ),
    ],
  });
}
