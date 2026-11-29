import { EmbedBuilder } from 'discord.js';

// Unified dark, emoji-free palette matching src/utils/cards.js.
export const COLORS = Object.freeze({
  info: 0x5865f2,
  success: 0x2ea043,
  warning: 0xd29922,
  error: 0xda3633,
  neutral: 0x888780,
});

const MAX_TITLE = 256;
const MAX_DESCRIPTION = 4096;

function cap(value, max) {
  const text = String(value ?? '');
  if (text.length <= max) return text;
  return `${text.slice(0, max - 3)}...`;
}

function build(title, description, color) {
  const embed = new EmbedBuilder().setColor(color);
  if (title != null && String(title).length > 0) {
    embed.setTitle(cap(title, MAX_TITLE));
  }
  if (description != null && String(description).length > 0) {
    embed.setDescription(cap(description, MAX_DESCRIPTION));
  }
  return embed;
}

export function info(title, description) {
  return build(title, description, COLORS.info);
}

export function success(title, description) {
  return build(title, description, COLORS.success);
}

export function error(title, description) {
  return build(title, description, COLORS.error);
}

export function warning(title, description) {
  return build(title, description, COLORS.warning);
}

export function neutral(title, description) {
  return build(title, description, COLORS.neutral);
}
