import { describe, it, expect, vi, beforeEach } from 'vitest';

process.env.BOT_TOKEN ??= 'test';
process.env.CLIENT_ID ??= 'test';
process.env.GUILD_ID ??= 'test';
process.env.ADMIN_IDS = 'admin-1';

const h = vi.hoisted(() => ({ settings: {} }));

vi.mock('../src/services/controlPlane.js', () => ({
  JOB_STATUS: {
    pending_approval: 'pending_approval',
    queued: 'queued',
    running: 'running',
    stopped: 'stopped',
    completed: 'completed',
  },
  getSettings: async () => h.settings,
}));

const { isAdmin, isQuanter, activeJobsFor, quanterRoleId } = await import('../src/services/access.js');

const ROLE = 'role-quanter';
const member = (roleIds) => ({ roles: { cache: new Map(roleIds.map((r) => [r, {}])) } });

beforeEach(() => {
  h.settings = { quanter_role_id: ROLE };
});

describe('isQuanter and quanterRoleId', () => {
  it('reads quanter_role_id from control plane settings', async () => {
    expect(await quanterRoleId()).toBe(ROLE);
    expect(await isQuanter(member([ROLE]))).toBe(true);
    expect(await isQuanter({ roles: [ROLE] })).toBe(true);
    expect(await isQuanter(member(['other']))).toBe(false);
  });

  it('is false while no role is configured or member has no roles', async () => {
    h.settings = { quanter_role_id: null };
    expect(await isQuanter(member([ROLE]))).toBe(false);
    expect(await isQuanter(undefined)).toBe(false);
  });

  it('recognizes configured admins', () => {
    expect(isAdmin('admin-1')).toBe(true);
    expect(isAdmin('plain-1')).toBe(false);
  });
});

describe('activeJobsFor', () => {
  it('returns queued and running jobs for a requester, oldest first', () => {
    const jobs = [
      { id: 'a', requester_id: 'u', status: 'queued', created_at: 200 },
      { id: 'b', requester_id: 'u', status: 'running', created_at: 100 },
      { id: 'c', requester_id: 'u', status: 'completed', created_at: 300 },
      { id: 'd', requester_id: 'u', status: 'pending_approval', created_at: 400 },
      { id: 'e', requester_id: 'u', status: 'stopped', created_at: 500 },
      { id: 'f', requester_id: 'other', status: 'running', created_at: 600 },
    ];
    expect(activeJobsFor(jobs, 'u').map((j) => j.id)).toEqual(['b', 'a']);
  });
});
