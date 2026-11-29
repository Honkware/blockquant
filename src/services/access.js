import config from '../config.js';
import * as controlPlane from './controlPlane.js';

export function isAdmin(userId) {
  return config.ADMIN_IDS.includes(userId);
}

/**
 * The role that skips admin approval, or null while none is set.
 */
export async function quanterRoleId() {
  const settings = await controlPlane.getSettings().catch(() => ({}));
  return settings?.quanter_role_id || settings?.quanterRoleId || null;
}

/**
 * Extract role IDs from either a GuildMember (roles.cache) or raw interaction member payload.
 */
export function memberRoleIds(member) {
  const roles = member?.roles;
  if (!roles) return [];
  if (Array.isArray(roles)) return roles;
  if (roles.cache) return [...roles.cache.keys()];
  return [];
}

export async function isQuanter(member) {
  const roleId = await quanterRoleId();
  return !!roleId && memberRoleIds(member).includes(roleId);
}

const ACTIVE = [controlPlane.JOB_STATUS.queued, controlPlane.JOB_STATUS.running];

function toMs(t) {
  if (t == null) return 0;
  return t < 1e12 ? Math.round(t * 1000) : t;
}

/** Active (queued or running) jobs owned by userId, oldest first. */
export function activeJobsFor(jobs, userId) {
  const list = Array.isArray(jobs) ? jobs : Object.values(jobs ?? {});
  return list
    .filter((job) => (job.requester_id ?? job.userId) === userId && ACTIVE.includes(job.status))
    .sort((a, b) => toMs(a.created_at ?? a.createdAt) - toMs(b.created_at ?? b.createdAt));
}
