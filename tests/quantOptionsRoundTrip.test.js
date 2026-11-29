import { describe, it, expect, vi, beforeEach } from 'vitest';

process.env.BOT_TOKEN ??= 'test';
process.env.CLIENT_ID ??= 'test';
process.env.GUILD_ID ??= 'test';
process.env.HF_ORG = 'Honkware';
process.env.ADMIN_IDS = 'admin-1';

const mock = vi.hoisted(() => ({
  getSettings: vi.fn(),
  preflight: vi.fn(),
  quote: vi.fn(),
  createJob: vi.fn(),
  patchJobMetadata: vi.fn(),
  getHealth: vi.fn(),
}));

vi.mock('../src/services/controlPlane.js', () => ({
  JOB_STATUS: {
    pending_approval: 'pending_approval',
    queued: 'queued',
    running: 'running',
  },
  TERMINAL_STATUSES: ['completed', 'failed', 'stopped', 'rejected', 'cancelled'],
  getSettings: (...a) => mock.getSettings(...a),
  preflight: (...a) => mock.preflight(...a),
  quote: (...a) => mock.quote(...a),
  createJob: (...a) => mock.createJob(...a),
  patchJobMetadata: (...a) => mock.patchJobMetadata(...a),
  getHealth: (...a) => mock.getHealth(...a),
}));

vi.mock('../src/services/exl3Index.js', () => ({
  findExl3Quants: async () => [],
}));

const { handleQuant } = await import('../src/commands/quant.js');

beforeEach(() => {
  vi.clearAllMocks();
  mock.getSettings.mockResolvedValue({ default_provider: 'auto', paused: false });
  mock.preflight.mockResolvedValue({
    model_id: 'Qwen/Qwen3-8B',
    revision: 'rev1',
    exists: true,
    access_denied: false,
    arch: 'Qwen3ForCausalLM',
    arch_supported: true,
    can_write: true,
    size_gb: 16.0,
    params_b: 8.0,
    is_moe: false,
    has_vision: true,
    default_vision_bits: 6,
    default_head_bits: 6,
    subfolder: '',
    donor_repo: null,
  });
  mock.quote.mockResolvedValue({
    eligible: true,
    provider_requested: 'colab',
    provider_selected: 'colab',
    fallback_to_runpod: false,
    requires_runpod_spend_ack: false,
    colab_tier: 'A100',
    gpu_name: 'A100',
    low_hours: 0.8,
    high_hours: 1.2,
    variants_to_run: ['4.0'],
    already_uploaded: [],
    conflicts: [],
  });
  mock.createJob.mockImplementation(async (body) => ({
    id: 'job-roundtrip-1',
    kind: 'quant',
    status: 'pending_approval',
    model_id: body.model_id,
    requester_id: body.requester_id,
    requester_name: body.requester_name,
    provider_requested: body.provider,
    provider_selected: 'colab',
    config: { variants: body.variants, sc: body.sc },
    quote: { provider_selected: 'colab', colab_tier: 'A100' },
    metadata: body.metadata,
    created_at: 1_730_000_000,
  }));
  mock.patchJobMetadata.mockResolvedValue({});
  mock.getHealth.mockResolvedValue({ providers: {} });
});

describe('/quant options round-trip into controlPlane quote and createJob payloads', () => {
  it('forwards every slash command option into quote() and createJob()', async () => {
    const opts = {
      url: 'Qwen/Qwen3-8B',
      bpw: '4.0',
      provider: 'colab',
      prompt: 'Draw a tiny star',
      codebook: 'mcg',
      sc_mode: 'trace',
      sc: true,
      mtp_bits: 16,
      ngram_bits: 4,
      hq: 3,
      draft_model: 'Qwen/Qwen3-Draft',
      gpu_count: 2,
      vision_bits: 8,
      subfolder: 'BF16',
      head_bits: 6,
    };

    const interaction = {
      user: { id: 'u1', username: 'alice' },
      member: { roles: [] },
      channelId: 'ch-1',
      channel: { send: vi.fn(async () => ({ id: 'card-msg-1' })) },
      client: { users: { fetch: vi.fn(async () => ({ send: vi.fn() })) } },
      deferReply: vi.fn(async () => {}),
      editReply: vi.fn(async () => {}),
      options: {
        getString: (k) => (typeof opts[k] === 'string' ? opts[k] : null),
        getBoolean: (k) => (typeof opts[k] === 'boolean' ? opts[k] : null),
        getInteger: (k) => (typeof opts[k] === 'number' && k !== 'mtp_bits' ? opts[k] : null),
        getNumber: (k) => (k === 'mtp_bits' ? opts[k] : null),
      },
    };

    await handleQuant(interaction);

    expect(mock.quote).toHaveBeenCalledTimes(1);
    expect(mock.quote.mock.calls[0][0]).toMatchObject({
      model_id: 'Qwen/Qwen3-8B',
      variants: ['4.0'],
      provider: 'colab',
      sc: true,
      sc_lite: true,
      head_bits: 6,
      vision_bits: 8,
      mtp_bits: 16,
      ngram_bits: 4,
      hq: 3,
      gpu_count: 2,
      subfolder: 'BF16',
    });

    expect(mock.createJob).toHaveBeenCalledTimes(1);
    expect(mock.createJob.mock.calls[0][0]).toMatchObject({
      kind: 'quant',
      model_id: 'Qwen/Qwen3-8B',
      variants: ['4.0'],
      provider: 'colab',
      codebook: 'mcg',
      sc: true,
      sc_lite: true,
      head_bits: 6,
      vision_bits: 8,
      mtp_bits: 16,
      ngram_bits: 4,
      hq: 3,
      draft_model: 'Qwen/Qwen3-Draft',
      gpu_count: 2,
      subfolder: 'BF16',
      test_prompt: 'Draw a tiny star',
    });
  });
});
