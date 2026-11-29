import { ActivityType, Client, GatewayIntentBits, REST, Routes } from 'discord.js';
import config from './config.js';
import { getLogger } from './logger.js';
import * as controlPlane from './services/controlPlane.js';
import { commands } from './commands/definitions.js';
import { routeCommand } from './commands/router.js';
import { recoverJobs } from './services/recover.js';
import { attachJobStream } from './commands/quant.js';
import { remindPending } from './services/approvalNotify.js';
import { registerTypedCommandHint } from './services/typedCommandHint.js';

const log = getLogger('bot');

function trimPresence(text, max = 128) {
  return text.length <= max ? text : `${text.slice(0, max - 3)}...`;
}

function applyPresence(client, payload = {}) {
  if (!client.user) return;

  const waiting = payload.waiting ?? 0;
  const state = payload.state ?? 'idle';
  const stage = payload.stage ?? 'Working';
  const bpw = payload.currentBPW;

  let name = 'for /quant jobs';

  if (state === 'paused') {
    name = waiting > 0 ? `queue paused (${waiting} waiting)` : 'queue paused';
  } else if (state === 'active' && payload.modelId) {
    const stageText = bpw ? `${stage} ${bpw}bpw` : stage;
    name = `${payload.modelId} (${stageText})`;
  } else if (waiting > 0) {
    name = `${waiting} job${waiting === 1 ? '' : 's'} waiting`;
  }

  client.user.setPresence({
    activities: [{ type: ActivityType.Watching, name: trimPresence(name) }],
    status: 'online',
  });
}

const client = new Client({
  intents: [
    GatewayIntentBits.Guilds,
    GatewayIntentBits.GuildMessages,
    GatewayIntentBits.MessageContent,
  ],
});

client.on('interactionCreate', routeCommand);
registerTypedCommandHint(client);

client.once('clientReady', async () => {
  const settings = await controlPlane.getSettings().catch(() => ({}));
  applyPresence(client, { state: settings.paused ? 'paused' : 'idle' });
  log.info(`Online as ${client.user.tag} - serving ${client.guilds.cache.size} guild(s)`);
});

let reminderTimer = null;

async function start() {
  log.info(`Starting BlockQuant thin bot (API: ${config.BLOCKQUANT_API_URL})`);
  if (!config.BLOCKQUANT_API_TOKEN) {
    log.warn('BLOCKQUANT_API_TOKEN is empty; control plane API calls will fail until configured.');
  }

  const rest = new REST({ version: '10' }).setToken(config.BOT_TOKEN);
  try {
    log.info('Registering slash commands...');
    await rest.put(Routes.applicationGuildCommands(config.CLIENT_ID, config.GUILD_ID), {
      body: commands.map((c) => c.toJSON()),
    });
    log.info(`Registered ${commands.length} commands`);
  } catch (err) {
    log.error('Failed to register commands', { error: err.message });
    process.exit(1);
  }

  await client.login(config.BOT_TOKEN);

  // Re-attach SSE progress streams for active jobs on startup.
  await recoverJobs({ client, resume: attachJobStream });

  // Hourly reminder sweep for stale pending approval requests.
  reminderTimer = setInterval(
    () => remindPending(client).catch((e) => log.warn(`reminder failed: ${e.message}`)),
    3_600_000
  );
}

async function shutdown(signal) {
  log.info(`Received ${signal}, shutting down...`);
  if (reminderTimer) clearInterval(reminderTimer);
  controlPlane.closeAllStreams();
  client.destroy();
  process.exit(0);
}

process.on('SIGINT', () => shutdown('SIGINT'));
process.on('SIGTERM', () => shutdown('SIGTERM'));
process.on('unhandledRejection', (err) => {
  log.error('Unhandled rejection', { error: err?.message, stack: err?.stack });
});

start().catch((err) => {
  log.error('Fatal startup error', { error: err.message, stack: err.stack });
  process.exit(1);
});
