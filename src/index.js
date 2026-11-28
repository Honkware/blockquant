import { ActivityType, Client, GatewayIntentBits, REST, Routes } from 'discord.js';
import config from './config.js';
import { getLogger } from './logger.js';
import * as db from './services/db.js';
import { commands } from './commands/definitions.js';
import { routeCommand } from './commands/router.js';
import { listPods, terminatePod } from './services/runpod.js';
import { reapOrphans as reap } from './services/reaper.js';
import { recoverJobs } from './services/recover.js';
import { resumeJob } from './commands/quant.js';
import { remindPending } from './services/approvalNotify.js';
import { registerTypedCommandHint } from './services/typedCommandHint.js';

const log = getLogger('bot');

// Safety net: every controller names its pod `bq-<pid>-<ts%100000>-<ts>`. If
// that controller is gone, nobody will terminate the pod. Lives in
// services/reaper.js so it is testable; see backend/scripts/pod_watchdog.py for
// the same checks applied to pods this one does not match.
async function reapOrphans() {
  return reap({ listPods, terminatePod });
}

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
  const settings = await db.loadSettings().catch(() => ({}));
  applyPresence(client, { state: settings.paused ? 'paused' : 'idle' });
  log.info(`Online as ${client.user.tag} - serving ${client.guilds.cache.size} guild(s)`);
});

async function start() {
  log.info('Starting BlockQuant v2.0 (ExLlamaV3 / EXL3)');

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

  // Pick up the jobs a restart cut off. After login: it fetches threads and
  // cards over REST, and the client has no token for that before.
  await recoverJobs({ client, resume: resumeJob });

  // Orphan reaper: sweep on startup (catches pods leaked by a crashed
  // previous session) and every 2 min thereafter.
  reapOrphans().catch(() => {});
  setInterval(() => reapOrphans().catch(() => {}), 120_000);

  // Requests nobody has approved. Hourly tick; each job is reminded about
  // at most every 12h, starting 6h after it was made.
  setInterval(() => remindPending(client).catch((e) => log.warn(`reminder failed: ${e.message}`)), 3_600_000);
}

async function shutdown(signal) {
  log.info(`Received ${signal}, shutting down...`);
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
