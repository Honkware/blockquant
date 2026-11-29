import { EmbedBuilder } from 'discord.js';

// Unified dark, emoji-free palette matching src/utils/cards.js.
export const COLORS = Object.freeze({
  info: 0x5865f2,
  success: 0x2ea043,
  warning: 0xd29922,
  error: 0xda3633,
  neutral: 0x888780,
});

export function info(title, description) {
  return new EmbedBuilder().setTitle(title).setDescription(description).setColor(COLORS.info);
}

export function success(title, description) {
  return new EmbedBuilder().setTitle(title).setDescription(description).setColor(COLORS.success);
}

export function error(title, description) {
  return new EmbedBuilder().setTitle(title).setDescription(description).setColor(COLORS.error);
}

export function warning(title, description) {
  return new EmbedBuilder().setTitle(title).setDescription(description).setColor(COLORS.warning);
}

export function neutral(title, description) {
  return new EmbedBuilder().setTitle(title).setDescription(description).setColor(COLORS.neutral);
}
