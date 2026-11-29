import { getLogger } from '../logger.js';
import { MessageFlags } from 'discord.js';
import { autocompleteQuant, handleQuant, handleRetry } from './quant.js';
import { handleCatbench, autocompleteCatbench } from './catbench.js';
import { handleApproval, handleCancelButton } from './approval.js';
import { autocompleteStop, handleStop, handleStopButton } from './stop.js';
import { handleQuants } from './quants.js';
import { handleHealth, handleHistory, handleQueueStatus } from './info.js';
import { handleConfig, handleDiag, handlePause, handleResume } from './admin.js';
import { toUserMessage } from '../errors/taxonomy.js';

const log = getLogger('commands');

const handlers = {
  quant: handleQuant,
  quants: handleQuants,
  stop: handleStop,
  config: handleConfig,
  catbench: handleCatbench,
  queue: handleQueueStatus,
  health: handleHealth,
  history: handleHistory,
  pause: handlePause,
  resume: handleResume,
  diag: handleDiag,
};

const autocompleteHandlers = {
  catbench: autocompleteCatbench,
  quant: autocompleteQuant,
  stop: autocompleteStop,
};

/**
 * Route an incoming interaction to the correct handler.
 * Catches all errors so the bot never crashes from a command.
 */
export async function routeCommand(interaction) {
  if (interaction.isButton()) {
    try {
      if (interaction.customId.startsWith('bq:stop:')) await handleStopButton(interaction);
      else if (interaction.customId.startsWith('bq:cancel:')) await handleCancelButton(interaction);
      else if (interaction.customId.startsWith('bq:retry:')) await handleRetry(interaction);
      else await handleApproval(interaction);
    } catch (err) {
      log.error('Error handling button', { error: err.message, stack: err.stack });
      try {
        if (!interaction.replied && !interaction.deferred) {
          await interaction.reply({ content: toUserMessage(err), flags: MessageFlags.Ephemeral });
        }
      } catch {
        // interaction expired
      }
    }
    return;
  }

  if (interaction.isAutocomplete()) {
    const fn = autocompleteHandlers[interaction.commandName];
    if (!fn) return;
    try {
      await fn(interaction);
    } catch (err) {
      log.debug(`autocomplete failed (${interaction.commandName}): ${err.message}`);
      await interaction.respond([]).catch(() => {});
    }
    return;
  }

  if (!interaction.isChatInputCommand()) return;

  const name = interaction.commandName;
  const handler = handlers[name];

  if (!handler) {
    log.warn(`No handler for command: ${name}`);
    return interaction.reply({ content: 'Unknown command.', flags: MessageFlags.Ephemeral });
  }

  log.info(`/${name} by ${interaction.user.tag} (${interaction.user.id})`);

  try {
    await handler(interaction);
  } catch (err) {
    log.error(`Error in /${name}`, {
      error: err.message,
      stack: err.stack,
      userId: interaction.user.id,
    });

    const msg = toUserMessage(err);
    try {
      if (interaction.deferred || interaction.replied) {
        await interaction.editReply({ content: msg, embeds: [], components: [] });
      } else {
        await interaction.reply({ content: msg, flags: MessageFlags.Ephemeral });
      }
    } catch {
      // interaction may have expired
    }
  }
}
