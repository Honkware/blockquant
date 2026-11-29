import { describe, it, expect, vi, beforeEach } from 'vitest';

process.env.BOT_TOKEN ??= 'test';
process.env.CLIENT_ID ??= 'test';
process.env.GUILD_ID ??= 'g';
process.env.ADMIN_IDS = 'admin-1';

const mock = vi.hoisted(() => ({
  listJobs: vi.fn(),
  getHealth: vi.fn(),
  patchJobMetadata: vi.fn(),
}));

vi.mock('../src/services/controlPlane.js', () => ({
  JOB_STATUS: {
    pending_approval: 'pending_approval',
    queued: 'queued',
    running: 'running',
    completed: 'completed',
    failed: 'failed',
    rejected: 'rejected',
  },
  listJobs: (...a) => mock.listJobs(...a),
  getHealth: (...a) => mock.getHealth(...a),
  patchJobMetadata: (...a) => mock.patchJobMetadata(...a),
}));

const { stalePending, cardUrl, remindPending, formatAdminQuotaLine } = await import(
  '../src/services/approvalNotify.js'
);

const H = 3_600_000;
const NOW = 1_730_000_000_000;
const job = (id, over) => ({
  id,
  status: 'pending_approval',
  created_at: Math.floor((NOW - 8 * H) / 1000),
  ...over,
});

beforeEach(() => {
  vi.clearAllMocks();
});

describe('who gets a reminder', () => {
  it('reminds about a request that has waited past the threshold', () => {
    expect(stalePending([job('a')], NOW).map((j) => j.id)).toEqual(['a']);
  });

  it('leaves a fresh request alone', () => {
    expect(stalePending([job('a', { created_at: Math.floor((NOW - H) / 1000) })], NOW)).toEqual([]);
  });

  it('does not remind about the same request every hour', () => {
    expect(
      stalePending([job('a', { reminded_at: Math.floor((NOW - 2 * H) / 1000) })], NOW)
    ).toEqual([]);
    expect(
      stalePending([job('a', { reminded_at: Math.floor((NOW - 13 * H) / 1000) })], NOW)
    ).toHaveLength(1);
  });

  it('ignores anything already decided', () => {
    for (const status of ['running', 'completed', 'rejected', 'failed']) {
      expect(stalePending([job('a', { status })], NOW)).toEqual([]);
    }
  });
});

describe('card links and admin quota formatting', () => {
  it('links the card from metadata or flat ids', () => {
    expect(cardUrl({ metadata: { channel_id: 'c', card_message_id: 'm' } })).toMatch(
      /\/channels\/[^/]+\/c\/m$/
    );
    expect(cardUrl({ channelId: 'c', cardMessageId: 'm' })).toMatch(/\/channels\/[^/]+\/c\/m$/);
    expect(cardUrl({ metadata: { channel_id: 'c' } })).toBe(null);
  });

  it('formats admin balances cleanly', () => {
    const line = formatAdminQuotaLine({
      providers: {
        colab: { available: true, balance: 84.5, rate_per_hour: 1.5 },
        runpod: { available: true, balance: 12.34, rate_per_hour: 0.69 },
      },
    });
    expect(line).toContain('Colab: 84.5 CU');
    expect(line).toContain('RunPod: $12.34 ($0.69/h)');
  });
});

describe('remindPending via control plane', () => {
  it('fetches stale pending jobs, DMs admins with balances, and patches reminded_at in epoch seconds', async () => {
    mock.listJobs.mockResolvedValue({
      jobs: [
        {
          id: 'job-stale-1',
          model_id: 'Qwen/Qwen3-8B',
          status: 'pending_approval',
          requester_name: 'alice',
          provider_selected: 'runpod',
          config: { variants: ['4.0'], sc: true },
          quote: { fallback_to_runpod: true },
          metadata: { channel_id: 'ch1', card_message_id: 'msg1' },
          created_at: Math.floor((NOW - 9 * H) / 1000),
        },
      ],
    });
    mock.getHealth.mockResolvedValue({
      providers: {
        colab: { available: false, balance: 0 },
        runpod: { available: true, balance: 19.5, rate_per_hour: 0.79 },
      },
    });
    mock.patchJobMetadata.mockResolvedValue({});

    const sent = [];
    const client = {
      users: {
        fetch: async () => ({
          send: async (txt) => sent.push(txt),
        }),
      },
    };

    const count = await remindPending(client, { now: NOW });
    expect(count).toBe(1);
    expect(mock.listJobs).toHaveBeenCalledWith({
      status: 'pending_approval',
      stale: true,
      limit: 50,
    });
    expect(mock.getHealth).toHaveBeenCalledWith({ admin: true });
    expect(sent).toHaveLength(1);
    expect(sent[0]).toContain('Qwen/Qwen3-8B');
    expect(sent[0]).toContain('[RunPod fallback]');
    expect(sent[0]).toContain('$19.50');
    expect(mock.patchJobMetadata).toHaveBeenCalledWith('job-stale-1', {
      reminded_at: Math.floor(NOW / 1000),
    });
  });
});
