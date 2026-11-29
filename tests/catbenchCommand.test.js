import { describe, it, expect, vi, beforeEach } from 'vitest';

process.env.BOT_TOKEN ??= 'test';
process.env.CLIENT_ID ??= 'test';
process.env.GUILD_ID ??= 'guild-1';
process.env.ADMIN_IDS = 'admin-1';

const mock = vi.hoisted(() => ({
  preflightCatbench: vi.fn(),
  createCatbenchJob: vi.fn(),
  getCatbenchJob: vi.fn(),
  patchJobMetadata: vi.fn(),
  streamCatbenchEvents: vi.fn(),
  lookup: vi.fn(),
  listAll: vi.fn(),
  saveRun: vi.fn(),
  contribute: vi.fn(),
  contributeEnabled: vi.fn(() => true),
}));

vi.mock('../src/services/controlPlane.js', () => ({
  JOB_STATUS: { queued: 'queued', running: 'running', completed: 'completed', stopped: 'stopped' },
  TERMINAL_STATUSES: ['completed', 'failed', 'stopped', 'rejected', 'cancelled'],
  preflightCatbench: (...a) => mock.preflightCatbench(...a),
  createCatbenchJob: (...a) => mock.createCatbenchJob(...a),
  getCatbenchJob: (...a) => mock.getCatbenchJob(...a),
  patchJobMetadata: (...a) => mock.patchJobMetadata(...a),
  streamCatbenchEvents: (...a) => mock.streamCatbenchEvents(...a),
}));

vi.mock('../src/services/catbench.js', async () => {
  const actual = await vi.importActual('../src/services/catbench.js');
  return {
    ...actual,
    lookup: (...a) => mock.lookup(...a),
    listAll: (...a) => mock.listAll(...a),
    saveRun: (...a) => mock.saveRun(...a),
  };
});

vi.mock('../src/services/contribute.js', () => ({
  enabled: () => mock.contributeEnabled(),
  whyDisabled: () => 'disabled',
  contribute: (...a) => mock.contribute(...a),
}));

const { handleCatbench, resetCooldowns } = await import('../src/commands/catbench.js');

const TINY_PNG_B64 = Buffer.alloc(600, 1).toString('base64');
const GOOD_SVG = '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64"><circle cx="32" cy="32" r="20" fill="orange"/></svg>';

function makeInteraction(opts = {}, extra = {}) {
  const replyMsg = {
    id: 'reply-msg-1',
    edit: vi.fn(async () => {}),
  };
  const channel = {
    id: 'ch-1',
    send: vi.fn(async () => {}),
  };
  return {
    user: { id: 'u1', username: 'alice', tag: 'alice#0001' },
    channelId: 'ch-1',
    channel,
    client: { channels: { fetch: vi.fn(async () => channel) } },
    deferReply: vi.fn(async () => {}),
    fetchReply: vi.fn(async () => replyMsg),
    editReply: vi.fn(async () => {}),
    followUp: vi.fn(async () => {}),
    options: {
      getString: (k) => (typeof opts[k] === 'string' ? opts[k] : null),
      getBoolean: (k) => (typeof opts[k] === 'boolean' ? opts[k] : null),
    },
    _replyMsg: replyMsg,
    ...extra,
  };
}

beforeEach(() => {
  vi.clearAllMocks();
  resetCooldowns();
  mock.lookup.mockResolvedValue(null);
  mock.patchJobMetadata.mockResolvedValue({});
  mock.saveRun.mockResolvedValue({ ok: true, uploaded: true });
  mock.contribute.mockResolvedValue({ ok: true, stem: 'qwen3-8b', added: true, pending: 1, url: 'https://github.com/x/y' });
});

describe('/catbench over control plane and SSE', () => {
  it('rejects on preflight failure without creating a job', async () => {
    mock.preflightCatbench.mockResolvedValue({ ok: false, error: 'GGUF weights are unsupported' });
    const interaction = makeInteraction({ model: 'org/Model-GGUF' });
    await handleCatbench(interaction);

    expect(mock.createCatbenchJob).not.toHaveBeenCalled();
    expect(interaction.editReply).toHaveBeenCalledWith({ content: 'GGUF weights are unsupported' });
  });

  it('captures fetchReply(), renders progress with Stop button, delivers final images via replyMsg.edit, saves, and contributes', async () => {
    mock.preflightCatbench.mockResolvedValue({ ok: true, model_id: 'Qwen/Qwen3-8B', revision: '', gb: 16.0, format: 'bf16' });
    mock.createCatbenchJob.mockResolvedValue({
      id: 'cbjob11122233344',
      kind: 'catbench',
      status: 'queued',
      provider_selected: 'colab',
      quote: { provider_selected: 'colab', colab_tier: 'L4' },
    });
    mock.streamCatbenchEvents.mockImplementation((_id, { onEvent }) => ({
      close: vi.fn(),
      done: (async () => {
        await onEvent({ kind: 'stage_start', stage: 'download', payload: { msg: 'Downloading weights' } });
        await onEvent({ kind: 'status', stage: 'done', payload: { status: 'completed' } });
      })(),
    }));
    mock.getCatbenchJob.mockResolvedValue({
      id: 'cbjob11122233344',
      kind: 'catbench',
      status: 'completed',
      result: {
        status: 'complete',
        model_id: 'Qwen/Qwen3-8B',
        svg: GOOD_SVG,
        python_source: 'import matplotlib.pyplot as plt\nplt.plot([0, 1])',
        python_png_b64: TINY_PNG_B64,
        wall_seconds: 180,
        cost_usd: 0,
        provider: 'colab',
      },
    });

    const interaction = makeInteraction(
      { model: 'Qwen/Qwen3-8B', contribute: true },
      { user: { id: 'admin-1', username: 'admin', tag: 'admin#0001' } }
    );
    await handleCatbench(interaction);

    expect(interaction.fetchReply).toHaveBeenCalledTimes(1);
    expect(mock.patchJobMetadata).toHaveBeenCalledWith('cbjob11122233344', {
      channel_id: 'ch-1',
      progress_message_id: 'reply-msg-1',
    });
    // First edit is progress with Stop button; last edit is final images with components: [].
    const edits = interaction._replyMsg.edit.mock.calls.map((c) => c[0]);
    expect(edits.length).toBeGreaterThanOrEqual(2);
    expect(edits[0].components[0].toJSON().components[0].custom_id).toBe('bq:stop:cbjob11122233344');
    const finalEdit = edits.at(-1);
    expect(finalEdit.components).toEqual([]);
    expect(finalEdit.files).toHaveLength(2);
    expect(mock.saveRun).toHaveBeenCalledWith(
      'Qwen/Qwen3-8B',
      expect.objectContaining({ jobId: 'cbjob11122233344', displayName: 'Qwen3-8B' })
    );
    expect(mock.contribute).toHaveBeenCalledTimes(1);
  });

  it('survives >15m interaction token expiry via replyMsg.edit and falls back to channel.send if message edit fails', async () => {
    mock.preflightCatbench.mockResolvedValue({ ok: true, model_id: 'Qwen/Qwen3-8B', revision: '', gb: 16.0, format: 'bf16' });
    mock.createCatbenchJob.mockResolvedValue({
      id: 'cbjob-long-11111',
      kind: 'catbench',
      status: 'queued',
      provider_selected: 'runpod',
      quote: { provider_selected: 'runpod', gpu_name: 'RTX 4090' },
    });
    mock.streamCatbenchEvents.mockImplementation((_id, { onEvent }) => ({
      close: vi.fn(),
      done: (async () => {
        await onEvent({ kind: 'status', stage: 'done', payload: { status: 'completed' } });
      })(),
    }));
    mock.getCatbenchJob.mockResolvedValue({
      id: 'cbjob-long-11111',
      kind: 'catbench',
      status: 'completed',
      result: {
        status: 'complete',
        model_id: 'Qwen/Qwen3-8B',
        svg: GOOD_SVG,
        python_source: 'import matplotlib.pyplot as plt\nplt.plot([0, 1])',
        python_png_b64: TINY_PNG_B64,
        wall_seconds: 1200,
        cost_usd: 0.25,
        provider: 'runpod',
      },
    });

    const interaction = makeInteraction({ model: 'Qwen/Qwen3-8B', provider: 'runpod' });
    interaction.editReply.mockRejectedValue(new Error('Invalid Webhook Token'));
    await handleCatbench(interaction);
    expect(interaction._replyMsg.edit).toHaveBeenCalled();
    expect(interaction.channel.send).not.toHaveBeenCalled();

    // Now fail both replyMsg.edit and editReply -> falls back to channel.send.
    resetCooldowns();
    const interaction2 = makeInteraction({ model: 'Qwen/Qwen3-8B', provider: 'runpod' });
    interaction2._replyMsg.edit.mockRejectedValue(new Error('Unknown Message'));
    interaction2.editReply.mockRejectedValue(new Error('Invalid Webhook Token'));
    await handleCatbench(interaction2);
    expect(interaction2.channel.send).toHaveBeenCalledTimes(1);
  });

  it('handles stopped event cleanly without saving or contributing', async () => {
    mock.preflightCatbench.mockResolvedValue({ ok: true, model_id: 'Qwen/Qwen3-8B', revision: '', gb: 16.0, format: 'bf16' });
    mock.createCatbenchJob.mockResolvedValue({
      id: 'cbjob-stop-11111',
      kind: 'catbench',
      status: 'queued',
      provider_selected: 'colab',
    });
    mock.streamCatbenchEvents.mockImplementation((_id, { onEvent }) => ({
      close: vi.fn(),
      done: (async () => {
        await onEvent({ kind: 'status', stage: 'stopped', payload: { status: 'stopped' } });
      })(),
    }));
    mock.getCatbenchJob.mockResolvedValue({
      id: 'cbjob-stop-11111',
      kind: 'catbench',
      status: 'stopped',
      result: null,
    });

    const interaction = makeInteraction({ model: 'Qwen/Qwen3-8B' });
    await handleCatbench(interaction);
    const finalEdit = interaction._replyMsg.edit.mock.calls.at(-1)[0];
    expect(finalEdit.components).toEqual([]);
    expect(finalEdit.embeds[0].toJSON().description).toContain('stopped');
    expect(mock.saveRun).not.toHaveBeenCalled();
  });

  it('surfaces explicit RunPod fallback message on HTTP 409 without silent spend', async () => {
    mock.preflightCatbench.mockResolvedValue({ ok: true, model_id: 'Qwen/Qwen3-8B', revision: '', gb: 16.0, format: 'bf16' });
    mock.createCatbenchJob.mockRejectedValue(
      Object.assign(new Error('409'), {
        status: 409,
        detail: 'CatBench fell back from Colab to RunPod (No Colab accounts); ack_runpod_spend=true is required',
      })
    );

    const interaction = makeInteraction({ model: 'Qwen/Qwen3-8B', provider: 'auto' });
    await handleCatbench(interaction);
    expect(interaction.editReply).toHaveBeenCalledWith({
      content: expect.stringContaining('provider:runpod'),
    });
  });

  it('preserves progress message and Stop button when CatBench SSE stream closes non-terminally', async () => {
    for (const mode of ['running', 'reject']) {
      vi.clearAllMocks();
      resetCooldowns();
      mock.lookup.mockResolvedValue(null);
      mock.patchJobMetadata.mockResolvedValue({});
      mock.preflightCatbench.mockResolvedValue({
        ok: true,
        model_id: 'Qwen/Qwen3-8B',
        revision: '',
        gb: 16.0,
        format: 'bf16',
      });
      mock.createCatbenchJob.mockResolvedValue({
        id: `cbjob-open-${mode}`,
        kind: 'catbench',
        status: 'running',
        provider_selected: 'colab',
        quote: { provider_selected: 'colab', colab_tier: 'L4' },
      });
      mock.streamCatbenchEvents.mockImplementation((_id, { onError }) => ({
        close: vi.fn(),
        done: (async () => {
          onError?.(Object.assign(new Error('HTTP 401'), { status: 401 }));
        })(),
      }));
      if (mode === 'running') {
        mock.getCatbenchJob.mockResolvedValue({
          id: `cbjob-open-${mode}`,
          kind: 'catbench',
          status: 'running',
          result: null,
        });
      } else {
        mock.getCatbenchJob.mockRejectedValue(new Error('unreachable'));
      }

      const interaction = makeInteraction({ model: 'Qwen/Qwen3-8B' });
      await handleCatbench(interaction);

      const edits = interaction._replyMsg.edit.mock.calls.map((c) => c[0]);
      expect(edits).toHaveLength(1); // Only initial progress edit; no failure overwrite.
      expect(edits[0].components[0].toJSON().components[0].custom_id).toBe(`bq:stop:cbjob-open-${mode}`);
      expect(interaction.channel.send).not.toHaveBeenCalled();
      expect(mock.saveRun).not.toHaveBeenCalled();
    }
  });
});
