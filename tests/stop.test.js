import { describe, it, expect, vi, beforeEach } from 'vitest';

process.env.BOT_TOKEN ??= 'test';
process.env.CLIENT_ID ??= 'test';
process.env.GUILD_ID ??= 'test';
process.env.ADMIN_IDS = 'admin-1';

const mock = vi.hoisted(() => ({
  settings: { quanter_role_id: 'role-quanter' },
  listJobs: vi.fn(),
  getJob: vi.fn(),
  stopJob: vi.fn(),
  stopCatbenchJob: vi.fn(),
}));

vi.mock('../src/services/controlPlane.js', () => ({
  JOB_STATUS: {
    pending_approval: 'pending_approval',
    queued: 'queued',
    running: 'running',
    interrupted: 'interrupted',
    stopped: 'stopped',
  },
  getSettings: async () => mock.settings,
  listJobs: (...a) => mock.listJobs(...a),
  getJob: (...a) => mock.getJob(...a),
  stopJob: (...a) => mock.stopJob(...a),
  stopCatbenchJob: (...a) => mock.stopCatbenchJob(...a),
}));

const { canStop, stopJob, autocompleteStop, handleStop, handleStopButton } = await import(
  '../src/commands/stop.js'
);

const ROLE = 'role-quanter';
const member = (roleIds) => ({ roles: { cache: new Map(roleIds.map((r) => [r, {}])) } });
const job = (over = {}) => ({
  id: 'job-111122223333',
  kind: 'quant',
  requester_id: 'quanter-1',
  model_id: 'org/model',
  provider_selected: 'colab',
  status: 'running',
  config: { variants: ['4.0'] },
  metadata: {},
  ...over,
});

beforeEach(() => {
  vi.clearAllMocks();
  mock.settings = { quanter_role_id: ROLE };
});

describe('canStop', () => {
  it('lets an admin stop any job', async () => {
    expect(await canStop({ userId: 'admin-1', member: member([]), job: job() })).toBe(true);
  });

  it('lets a quanter stop their own quant job (cache or raw roles array)', async () => {
    expect(await canStop({ userId: 'quanter-1', member: member([ROLE]), job: job() })).toBe(true);
    expect(await canStop({ userId: 'quanter-1', member: { roles: [ROLE] }, job: job() })).toBe(true);
  });

  it('refuses a quanter stopping somebody else\'s quant job', async () => {
    expect(await canStop({ userId: 'quanter-2', member: member([ROLE]), job: job() })).toBe(false);
  });

  it('refuses a plain member stopping their own quant job', async () => {
    expect(await canStop({ userId: 'quanter-1', member: member(['other']), job: job() })).toBe(false);
  });

  it('lets any requester stop their own CatBench job, but not someone else\'s', async () => {
    const cbJob = job({ kind: 'catbench', requester_id: 'plain-user' });
    expect(await canStop({ userId: 'plain-user', member: member([]), job: cbJob })).toBe(true);
    expect(await canStop({ userId: 'stranger', member: member([]), job: cbJob })).toBe(false);
  });
});

describe('stopJob and /stop command + autocomplete', () => {
  it('calls controlPlane.stopJob for quant and stopCatbenchJob for catbench', async () => {
    mock.stopJob.mockResolvedValue({
      job: job({ status: 'stopped' }),
      terminated_instances: ['colab-1'],
      failed_instances: [],
    });
    const res = await stopJob(job(), { by: 'admin-1' });
    expect(mock.stopJob).toHaveBeenCalledWith('job-111122223333', { stoppedBy: 'admin-1', reason: '' });
    expect(res.terminated).toEqual(['colab-1']);

    mock.stopCatbenchJob.mockResolvedValue({
      job: job({ kind: 'catbench', status: 'stopped' }),
      terminated_instances: ['pod-9'],
      failed_instances: [],
    });
    const cbRes = await stopJob(job({ kind: 'catbench' }), { by: 'plain-user' });
    expect(mock.stopCatbenchJob).toHaveBeenCalled();
    expect(cbRes.terminated).toEqual(['pod-9']);
  });

  it('autocompletes active jobs scoped to user unless admin', async () => {
    mock.listJobs.mockResolvedValue({
      jobs: [
        job({ id: 'aaaa111122223333', requester_id: 'u1', model_id: 'Qwen/Qwen3-8B' }),
        job({ id: 'bbbb111122223333', requester_id: 'u2', model_id: 'Meta/Llama-8B' }),
      ],
    });
    const userResp = vi.fn();
    await autocompleteStop({
      user: { id: 'u1' },
      options: { getFocused: () => '' },
      respond: userResp,
    });
    expect(userResp.mock.calls[0][0]).toHaveLength(1);
    expect(userResp.mock.calls[0][0][0].value).toBe('aaaa111122223333');

    const adminResp = vi.fn();
    await autocompleteStop({
      user: { id: 'admin-1' },
      options: { getFocused: () => 'llama' },
      respond: adminResp,
    });
    expect(adminResp.mock.calls[0][0]).toHaveLength(1);
    expect(adminResp.mock.calls[0][0][0].value).toBe('bbbb111122223333');
  });

  it('handles /stop and bq:stop button via control plane', async () => {
    const active = job({ id: 'aaaa111122223333', requester_id: 'quanter-1' });
    mock.listJobs.mockResolvedValue({ jobs: [active] });
    mock.getJob.mockResolvedValue(active);
    mock.stopJob.mockResolvedValue({
      job: { ...active, status: 'stopped', stopped_by: 'quanter-1' },
      terminated_instances: ['inst-1'],
      failed_instances: [],
    });

    const editReply = vi.fn();
    await handleStop({
      user: { id: 'quanter-1' },
      member: member([ROLE]),
      client: { channels: { fetch: vi.fn() } },
      deferReply: vi.fn(),
      editReply,
      options: { getString: () => 'aaaa1111' },
    });
    expect(mock.stopJob).toHaveBeenCalledTimes(1);
    expect(editReply).toHaveBeenCalled();

    const followUp = vi.fn(async () => {});
    await handleStopButton({
      customId: 'bq:stop:aaaa111122223333',
      user: { id: 'admin-1' },
      member: member([]),
      client: { channels: { fetch: vi.fn() } },
      deferUpdate: vi.fn(),
      followUp,
      reply: vi.fn(),
    });
    expect(mock.stopJob).toHaveBeenCalledTimes(2);
    expect(followUp).toHaveBeenCalled();
  });

  it('includes interrupted jobs in /stop, /stop autocomplete, and admin active list', async () => {
    const interrupted = job({
      id: 'int12345deadbeef',
      requester_id: 'quanter-1',
      status: 'interrupted',
      model_id: 'Qwen/Qwen3-8B',
    });
    mock.listJobs.mockResolvedValue({ jobs: [interrupted] });
    mock.stopJob.mockResolvedValue({
      job: { ...interrupted, status: 'stopped', stopped_by: 'quanter-1' },
      terminated_instances: [],
      failed_instances: [],
    });

    const acResp = vi.fn();
    await autocompleteStop({
      user: { id: 'quanter-1' },
      options: { getFocused: () => 'int123' },
      respond: acResp,
    });
    expect(mock.listJobs).toHaveBeenCalledWith({ status: 'queued,running,interrupted', limit: 25 });
    expect(acResp.mock.calls[0][0]).toHaveLength(1);
    expect(acResp.mock.calls[0][0][0].value).toBe('int12345deadbeef');

    const editReply = vi.fn();
    await handleStop({
      user: { id: 'quanter-1' },
      member: member([ROLE]),
      client: { channels: { fetch: vi.fn() } },
      deferReply: vi.fn(),
      editReply,
      options: { getString: () => null },
    });
    expect(mock.listJobs).toHaveBeenCalledWith({ status: 'queued,running,interrupted', limit: 50 });
    expect(mock.stopJob).toHaveBeenCalledWith('int12345deadbeef', { stoppedBy: 'quanter-1', reason: '' });
  });
});
