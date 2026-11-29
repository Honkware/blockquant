import { describe, it, expect, vi, beforeEach } from 'vitest';

process.env.BOT_TOKEN ??= 'test';
process.env.CLIENT_ID ??= 'test';
process.env.GUILD_ID ??= 'test';

const mock = vi.hoisted(() => ({ listJobs: vi.fn() }));

vi.mock('../src/services/controlPlane.js', () => ({
  listJobs: (...a) => mock.listJobs(...a),
}));

const { recoverJobs } = await import('../src/services/recover.js');

beforeEach(() => {
  vi.clearAllMocks();
});

describe('recoverJobs over control plane SSE', () => {
  it('re-attaches SSE streams for queued/running/interrupted quant jobs with thread metadata', async () => {
    mock.listJobs.mockResolvedValue({
      jobs: [
        {
          id: 'job-1',
          kind: 'quant',
          model_id: 'org/model',
          status: 'running',
          metadata: { thread_id: 't1', progress_message_id: 'm1' },
        },
        {
          id: 'job-int-1',
          kind: 'quant',
          model_id: 'org/preempted',
          status: 'interrupted',
          metadata: { thread_id: 't2', progress_message_id: 'm2' },
        },
        {
          id: 'job-2',
          kind: 'quant',
          model_id: 'org/no-thread',
          status: 'queued',
          metadata: {},
        },
        {
          id: 'cb-1',
          kind: 'catbench',
          model_id: 'org/kitten',
          status: 'running',
          metadata: { channel_id: 'c1', progress_message_id: 'pm1' },
        },
      ],
    });

    const resumed = [];
    const count = await recoverJobs({
      client: { id: 'client' },
      resume: async (arg) => resumed.push(arg),
    });

    expect(mock.listJobs).toHaveBeenCalledWith({
      status: 'queued,running,interrupted',
      kind: 'quant',
      limit: 100,
    });
    expect(count).toBe(2);
    expect(resumed).toHaveLength(2);
    expect(resumed.map((r) => r.job.id)).toEqual(['job-1', 'job-int-1']);
    expect(resumed[1]).toMatchObject({ job: { id: 'job-int-1', status: 'interrupted' }, recovering: true });
  });

  it('handles control plane unavailability gracefully on startup', async () => {
    mock.listJobs.mockRejectedValue(new Error('ECONNREFUSED'));
    const count = await recoverJobs({ client: {}, resume: vi.fn() });
    expect(count).toBe(0);
  });
});
