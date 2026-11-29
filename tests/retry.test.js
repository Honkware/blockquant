import { describe, it, expect, vi, beforeEach } from 'vitest';

process.env.BOT_TOKEN ??= 'test';
process.env.CLIENT_ID ??= 'test';
process.env.GUILD_ID ??= 'test';
process.env.ADMIN_IDS = 'admin-1';

const mock = vi.hoisted(() => ({
  getJob: vi.fn(),
  retryJob: vi.fn(),
  patchJobMetadata: vi.fn(),
  getHealth: vi.fn(),
  calls: [],
}));

vi.mock('../src/services/controlPlane.js', () => ({
  JOB_STATUS: { pending_approval: 'pending_approval', failed: 'failed' },
  TERMINAL_STATUSES: ['completed', 'failed', 'stopped', 'rejected', 'cancelled'],
  getJob: (...a) => mock.getJob(...a),
  retryJob: (...a) => {
    mock.calls.push('retryJob');
    return mock.retryJob(...a);
  },
  patchJobMetadata: (...a) => mock.patchJobMetadata(...a),
  getHealth: (...a) => mock.getHealth(...a),
}));

vi.mock('../src/services/approvalNotify.js', () => ({
  notifyAdmins: async () => {},
  cardUrl: () => 'https://discord.com/channels/g/c1/m2',
  formatAdminQuotaLine: () => null,
}));

const { handleRetry } = await import('../src/commands/quant.js');

const failedJob = {
  id: 'job-1',
  requester_id: 'u1',
  requester_name: 'alice',
  model_id: 'org/model',
  status: 'failed',
  config: { variants: ['4.0'] },
  metadata: { channel_id: 'c1', card: { model: '8B dense, 16.0 GB' } },
};

function button(channel, userId = 'u1') {
  return {
    customId: 'bq:retry:job-1',
    user: { id: userId, username: 'alice' },
    channelId: 'c1',
    message: { edit: vi.fn(async () => mock.calls.push('clearOldRetry')) },
    client: { channels: { fetch: async () => channel } },
    deferUpdate: async () => mock.calls.push('defer'),
    followUp: async (m) => mock.calls.push(`followUp:${m.content}`),
    reply: async (m) => mock.calls.push(`reply:${m.content}`),
  };
}

beforeEach(() => {
  vi.clearAllMocks();
  mock.calls.length = 0;
  mock.getJob.mockResolvedValue({ ...failedJob });
  mock.retryJob.mockResolvedValue({
    id: 'job-2-retry',
    requester_id: 'u1',
    requester_name: 'alice',
    model_id: 'org/model',
    status: 'pending_approval',
    provider_requested: 'auto',
    provider_selected: 'colab',
    config: { variants: ['4.0'] },
    quote: { provider_selected: 'colab', colab_tier: 'A100' },
    metadata: {},
  });
  mock.patchJobMetadata.mockResolvedValue({});
  mock.getHealth.mockResolvedValue({ providers: {} });
});

describe('the Retry button', () => {
  it('defers before calling controlPlane.retryJob, posts new pending card with Cancel button, and clears old button', async () => {
    const sent = [];
    const channel = {
      id: 'c1',
      send: vi.fn(async (payload) => {
        sent.push(payload);
        return { id: 'm2' };
      }),
    };
    await handleRetry(button(channel));

    expect(mock.calls.indexOf('defer')).toBeLessThan(mock.calls.indexOf('retryJob'));
    expect(mock.calls).toContain('clearOldRetry');
    expect(sent).toHaveLength(1);
    const ids = sent[0].components[0].toJSON().components.map((b) => b.custom_id);
    expect(ids).toEqual(['bq:approve:job-2-retry', 'bq:deny:job-2-retry', 'bq:cancel:job-2-retry']);
    expect(mock.patchJobMetadata).toHaveBeenCalledWith(
      'job-2-retry',
      expect.objectContaining({ channel_id: 'c1', card_message_id: 'm2' })
    );
  });

  it('rejects non-requester non-admin retries', async () => {
    await handleRetry(button({ id: 'c1', send: vi.fn() }, 'stranger'));
    expect(mock.retryJob).not.toHaveBeenCalled();
    expect(mock.calls).toContain('reply:Only the requester or an admin can retry a job.');
  });

  it('leaves the job retryable when its channel is gone', async () => {
    await handleRetry(button(null));
    expect(mock.retryJob).not.toHaveBeenCalled();
    expect(mock.calls.at(-1)).toBe('followUp:The channel this job came from is gone.');
  });
});
