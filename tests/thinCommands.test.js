import { describe, it, expect, vi, beforeEach } from 'vitest';

process.env.BOT_TOKEN ??= 'test';
process.env.CLIENT_ID ??= 'test';
process.env.GUILD_ID ??= 'guild-1';
process.env.ADMIN_IDS = 'admin-1';
process.env.HF_ORG = 'Honkware';

const mock = vi.hoisted(() => ({
  getHealth: vi.fn(),
  getSettings: vi.fn(),
  patchSettings: vi.fn(),
  preflight: vi.fn(),
  quote: vi.fn(),
  createJob: vi.fn(),
  listJobs: vi.fn(),
  getJob: vi.fn(),
  patchJobMetadata: vi.fn(),
  approveJob: vi.fn(),
  denyJob: vi.fn(),
  cancelJob: vi.fn(),
  subscribeJobEvents: vi.fn(),
}));

vi.mock('../src/services/controlPlane.js', () => ({
  JOB_STATUS: {
    pending_approval: 'pending_approval',
    queued: 'queued',
    running: 'running',
    interrupted: 'interrupted',
    completed: 'completed',
    failed: 'failed',
    rejected: 'rejected',
    cancelled: 'cancelled',
    stopped: 'stopped',
  },
  TERMINAL_STATUSES: ['completed', 'failed', 'stopped', 'rejected', 'cancelled'],
  getHealth: (...a) => mock.getHealth(...a),
  getSettings: (...a) => mock.getSettings(...a),
  patchSettings: (...a) => mock.patchSettings(...a),
  preflight: (...a) => mock.preflight(...a),
  quote: (...a) => mock.quote(...a),
  createJob: (...a) => mock.createJob(...a),
  listJobs: (...a) => mock.listJobs(...a),
  getJob: (...a) => mock.getJob(...a),
  patchJobMetadata: (...a) => mock.patchJobMetadata(...a),
  approveJob: (...a) => mock.approveJob(...a),
  denyJob: (...a) => mock.denyJob(...a),
  cancelJob: (...a) => mock.cancelJob(...a),
  subscribeJobEvents: (...a) => mock.subscribeJobEvents(...a),
}));

vi.mock('../src/services/exl3Index.js', () => ({
  findExl3Quants: async () => [],
}));

const { handleQuant, autocompleteQuant, attachJobStream, retryButtons } = await import('../src/commands/quant.js');
const { handleApproval, handleCancelButton } = await import('../src/commands/approval.js');
const { handleConfig, handlePause, handleResume, handleDiag } = await import('../src/commands/admin.js');
const { handleHealth, handleQueueStatus, handleHistory } = await import('../src/commands/info.js');

function makeInteraction(opts = {}, extra = {}) {
  return {
    user: { id: 'u1', username: 'alice', tag: 'alice#0001' },
    member: { roles: [] },
    channelId: 'ch-1',
    channel: {
      id: 'ch-1',
      send: vi.fn(async () => ({ id: 'card-1', edit: vi.fn(async () => {}) })),
      messages: { fetch: vi.fn(async () => ({ edit: vi.fn(async () => {}) })) },
      threads: {
        create: vi.fn(async () => ({
          id: 'th-1',
          url: 'https://discord.com/channels/guild-1/th-1',
          send: vi.fn(async () => ({ id: 'prog-1', edit: vi.fn(async () => {}), delete: vi.fn(async () => {}) })),
        })),
      },
    },
    client: {
      users: { fetch: vi.fn(async () => ({ send: vi.fn(async () => {}) })) },
      channels: { fetch: vi.fn(async () => null) },
    },
    deferReply: vi.fn(async () => {}),
    editReply: vi.fn(async () => {}),
    reply: vi.fn(async () => {}),
    update: vi.fn(async () => {}),
    followUp: vi.fn(async () => {}),
    options: {
      getString: (k) => (typeof opts[k] === 'string' ? opts[k] : null),
      getBoolean: (k) => (typeof opts[k] === 'boolean' ? opts[k] : null),
      getInteger: (k) => (typeof opts[k] === 'number' && k !== 'mtp_bits' ? opts[k] : null),
      getNumber: (k) => (k === 'mtp_bits' ? opts[k] : null),
      getRole: (k) => opts[k] ?? null,
      getUser: (k) => opts[k] ?? null,
      getSubcommand: () => opts._sub ?? null,
      getFocused: () => opts._focused ?? { name: 'bpw', value: '' },
    },
    ...extra,
  };
}

beforeEach(() => {
  vi.clearAllMocks();
  mock.getSettings.mockResolvedValue({
    paused: false,
    quanter_role_id: 'role-q',
    default_provider: 'auto',
    max_variants: 12,
    stale_pending_hours: 6,
    reminder_interval_hours: 12,
    kl_eval: true,
    kl_split: true,
  });
  mock.getHealth.mockResolvedValue({
    status: 'ok',
    version: '0.1.0',
    paused: false,
    active_runs: 1,
    providers: {
      colab: { available: true, unit: 'cu', balance: 120.5, rate_per_hour: 1.5, details: { eligible_accounts: 2, total_accounts: 2 } },
      runpod: { available: true, unit: 'usd', balance: 42.5, rate_per_hour: 0.79, details: {} },
    },
  });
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
    has_vision: false,
    default_vision_bits: null,
    default_head_bits: 6,
    subfolder: '',
    donor_repo: null,
  });
  mock.patchJobMetadata.mockResolvedValue({});
});

describe('thin /quant, approval, and cancel lifecycle', () => {
  it('forces quanter onto pending_approval when provider=auto falls back to RunPod and posts Cancel button', async () => {
    mock.quote.mockResolvedValue({
      eligible: true,
      provider_requested: 'auto',
      provider_selected: 'runpod',
      fallback_to_runpod: true,
      fallback_reason: 'No Colab accounts have quota',
      requires_runpod_spend_ack: true,
      gpu_name: 'RTX 4090',
      low_usd: 0.4,
      high_usd: 0.8,
      variants_to_run: ['4.0'],
      already_uploaded: [],
      conflicts: [],
    });
    mock.createJob.mockImplementation(async (body) => ({
      id: 'job-fb-11112222',
      kind: 'quant',
      status: 'pending_approval',
      model_id: body.model_id,
      requester_id: body.requester_id,
      requester_name: body.requester_name,
      provider_requested: body.provider,
      provider_selected: 'runpod',
      config: { variants: body.variants },
      quote: {
        provider_selected: 'runpod',
        fallback_to_runpod: true,
        fallback_reason: 'No Colab accounts have quota',
        requires_runpod_spend_ack: true,
      },
      metadata: body.metadata,
      created_at: 1_730_000_000,
    }));

    const interaction = makeInteraction(
      { url: 'Qwen/Qwen3-8B', bpw: '4.0', provider: 'auto' },
      { member: { roles: ['role-q'] } }
    );
    await handleQuant(interaction);

    // Quanter MUST NOT silently auto-start when RunPod fallback triggers.
    expect(mock.createJob.mock.calls[0][0].is_quanter).toBe(false);
    const posted = interaction.channel.send.mock.calls[0][0];
    const buttons = posted.components[0].toJSON().components;
    expect(buttons.map((b) => b.custom_id)).toEqual([
      'bq:approve:job-fb-11112222',
      'bq:deny:job-fb-11112222',
      'bq:cancel:job-fb-11112222',
    ]);
    expect(buttons[0].label).toBe('Approve (RunPod)');
    // Zero balances on public request card.
    expect(JSON.stringify(posted.embeds[0].toJSON())).not.toContain('42.5');
    expect(JSON.stringify(posted.embeds[0].toJSON())).not.toContain('120.5');
  });

  it('autocompletes /quant bpw presets and numbers', async () => {
    const respond = vi.fn();
    await autocompleteQuant({
      options: { getFocused: () => ({ name: 'bpw', value: 'lad' }) },
      respond,
    });
    expect(respond.mock.calls[0][0]).toEqual([
      expect.objectContaining({ value: 'ladder' }),
    ]);
  });

  it('approves with ack_runpod_spend=true and keeps Stop button on approved card', async () => {
    const pending = {
      id: 'job-ap-1',
      kind: 'quant',
      status: 'pending_approval',
      model_id: 'Qwen/Qwen3-8B',
      requester_id: 'u1',
      requester_name: 'alice',
      provider_requested: 'auto',
      provider_selected: 'runpod',
      config: { variants: ['4.0'] },
      quote: { provider_selected: 'runpod', requires_runpod_spend_ack: true },
      metadata: { channel_id: 'ch-1', card_message_id: 'msg-1' },
    };
    mock.getJob.mockResolvedValue(pending);
    mock.approveJob.mockResolvedValue({ ...pending, status: 'queued' });
    mock.subscribeJobEvents.mockReturnValue({ close: vi.fn(), done: Promise.resolve() });

    const btn = makeInteraction(
      {},
      {
        customId: 'bq:approve:job-ap-1',
        user: { id: 'admin-1', tag: 'admin#0001' },
        message: { edit: vi.fn(async () => {}) },
      }
    );
    await handleApproval(btn);

    expect(mock.approveJob).toHaveBeenCalledWith('job-ap-1', {
      approvedBy: 'admin-1',
      ackRunpodSpend: true,
    });
    const updateArg = btn.update.mock.calls[0][0];
    expect(updateArg.components[0].toJSON().components[0].custom_id).toBe('bq:stop:job-ap-1');
  });

  it('allows requester or admin to cancel pending request, and blocks strangers', async () => {
    const pending = {
      id: 'job-can-1',
      status: 'pending_approval',
      model_id: 'Qwen/Qwen3-8B',
      requester_id: 'u1',
      config: { variants: ['4.0'] },
      metadata: {},
    };
    mock.getJob.mockResolvedValue(pending);
    mock.cancelJob.mockResolvedValue({ ...pending, status: 'cancelled' });

    const stranger = makeInteraction({}, { customId: 'bq:cancel:job-can-1', user: { id: 'other', tag: 'x' } });
    await handleCancelButton(stranger);
    expect(mock.cancelJob).not.toHaveBeenCalled();
    expect(stranger.reply).toHaveBeenCalledWith(expect.objectContaining({ content: expect.stringMatching(/Only the requester/) }));

    const owner = makeInteraction({}, { customId: 'bq:cancel:job-can-1', user: { id: 'u1', tag: 'alice' } });
    await handleCancelButton(owner);
    expect(mock.cancelJob).toHaveBeenCalledWith('job-can-1', { cancelledBy: 'u1' });
    expect(owner.update).toHaveBeenCalledWith(expect.objectContaining({ components: [] }));
  });
});

describe('admin and public info commands privacy & UX', () => {
  it('hides balances and burn rates from public /health while showing them in admin /diag', async () => {
    const pubHealth = makeInteraction();
    mock.getHealth.mockResolvedValueOnce({
      status: 'ok',
      version: '0.1.0',
      paused: false,
      active_runs: 1,
      providers: {
        colab: { available: true, unit: 'cu', balance: null, rate_per_hour: null, details: {} },
        runpod: { available: true, unit: 'usd', balance: null, rate_per_hour: null, details: {} },
      },
    });
    mock.listJobs.mockResolvedValue({ jobs: [] });
    await handleHealth(pubHealth);
    const healthJson = JSON.stringify(pubHealth.editReply.mock.calls[0][0].embeds[0].toJSON());
    expect(mock.getHealth).toHaveBeenCalledWith({ admin: false });
    expect(healthJson).toContain('Colab available');
    expect(healthJson).toContain('RunPod available');
    expect(healthJson).not.toContain('$');
    expect(healthJson).not.toContain('/h');
    expect(healthJson).not.toContain('balance');

    const diagInteraction = makeInteraction({}, { user: { id: 'admin-1', tag: 'admin' } });
    await handleDiag(diagInteraction);
    const diagJson = JSON.stringify(diagInteraction.editReply.mock.calls[0][0].embeds[0].toJSON());
    expect(mock.getHealth).toHaveBeenCalledWith({ admin: true });
    expect(diagJson).toContain('$42.50');
    expect(diagJson).toContain('$0.79/h');
    expect(diagJson).toContain('120.5 CU');
  });

  it('supports /config show, /pause, /resume, /queue, and /history filters', async () => {
    const cfgShow = makeInteraction({ _sub: 'show' }, { user: { id: 'admin-1' } });
    await handleConfig(cfgShow);
    expect(cfgShow.editReply.mock.calls[0][0].embeds[0].toJSON().description).toContain('Default provider');

    const pause = makeInteraction({}, { user: { id: 'admin-1' } });
    await handlePause(pause);
    expect(mock.patchSettings).toHaveBeenCalledWith({ paused: true });

    const resume = makeInteraction({}, { user: { id: 'admin-1' } });
    await handleResume(resume);
    expect(mock.patchSettings).toHaveBeenCalledWith({ paused: false });

    mock.listJobs.mockResolvedValue({
      jobs: [
        {
          id: 'hist111122223333',
          kind: 'quant',
          model_id: 'Qwen/Qwen3-8B',
          status: 'completed',
          provider_selected: 'colab',
          config: { variants: ['4.0'] },
          completed_at: 1_730_000_500,
        },
        {
          id: 'hist999988887777',
          kind: 'quant',
          model_id: 'Meta/Llama-8B',
          status: 'completed',
          provider_selected: 'runpod',
          config: { variants: ['4.0'] },
          completed_at: 1_730_000_400,
        },
      ],
    });
    const hist = makeInteraction({ model: 'qwen', status: 'completed', user: { id: 'u1' } });
    await handleHistory(hist);
    const histDesc = hist.editReply.mock.calls[0][0].embeds[0].toJSON().description;
    expect(histDesc).toContain('Qwen/Qwen3-8B');
    expect(histDesc).not.toContain('Meta/Llama-8B');

    const q = makeInteraction();
    await handleQueueStatus(q);
    expect(q.editReply).toHaveBeenCalled();
  });
});

describe('attachJobStream SSE lifecycle', () => {
  it('streams bootstrapping, quantize, preempted, resuming, and posts final resultCard', async () => {
    const sentThreadMsgs = [];
    const progEdit = vi.fn(async () => {});
    const progDelete = vi.fn(async () => {});
    const reqCardEdit = vi.fn(async () => {});
    const thread = {
      id: 'th-sse-1',
      url: 'https://discord.com/channels/guild-1/th-sse-1',
      send: vi.fn(async (payload) => {
        sentThreadMsgs.push(payload);
        return { id: `m-${sentThreadMsgs.length}`, edit: progEdit, delete: progDelete };
      }),
    };
    const channel = {
      id: 'ch-1',
      threads: { create: vi.fn(async () => thread) },
      messages: { fetch: vi.fn(async () => ({ edit: reqCardEdit })) },
    };

    const job = {
      id: 'job-sse-11112222',
      kind: 'quant',
      status: 'queued',
      model_id: 'Qwen/Qwen3-8B',
      requester_id: 'u1',
      requester_name: 'alice',
      provider_selected: 'colab',
      config: { variants: ['4.0'] },
      quote: { provider_selected: 'colab', colab_tier: 'A100' },
      metadata: { channel_id: 'ch-1', card_message_id: 'req-1' },
      created_at: 1_730_000_000,
    };

    mock.subscribeJobEvents.mockImplementation((_id, { onEvent }) => ({
      close: vi.fn(),
      done: (async () => {
        await onEvent({ kind: 'lifecycle', stage: 'bootstrapping', payload: { msg: 'Installing uv venv' } });
        await onEvent({ kind: 'progress', stage: 'quantize', payload: { variant: '4.0', pct: 50, layer: 16, layers: 32 } });
        await onEvent({ kind: 'lifecycle', stage: 'preempted', payload: { msg: 'Runtime disconnected' } });
        await onEvent({ kind: 'lifecycle', stage: 'resuming', payload: { msg: 'Resuming on account-2' } });
        await onEvent({ kind: 'status', stage: 'done', payload: { status: 'completed' } });
      })(),
    }));

    mock.getJob.mockResolvedValue({
      ...job,
      status: 'completed',
      result: {
        status: 'complete',
        outputs: [
          { variant: '4.0', hf_repo_id: 'Honkware/Qwen3-8B-exl3-4.0bpw', _size_gb: 5.1, kl_div: 0.012 },
        ],
      },
      runs: [{ provider: 'colab', gpu_type: 'A100', actual_cost_usd: 0 }],
    });

    await attachJobStream({ client: {}, job, channel });

    expect(sentThreadMsgs).toHaveLength(2); // initial progress + final resultCard
    expect(sentThreadMsgs[0].components[0].toJSON().components[0].custom_id).toBe('bq:stop:job-sse-11112222');
    expect(sentThreadMsgs[1].content).toBe('<@u1>');
    expect(sentThreadMsgs[1].embeds[0].toJSON().title).toBe('Quantized Qwen3-8B');
    expect(sentThreadMsgs[1].components).toEqual([]);
    expect(progDelete).toHaveBeenCalledTimes(1);
    expect(reqCardEdit).toHaveBeenCalledTimes(1);
    expect(mock.patchJobMetadata).toHaveBeenCalledWith('job-sse-11112222', { result_message_id: 'm-2' });
  });

  it('preserves progress UI and Stop button when SSE exits while job is still running or unreachable', async () => {
    for (const getJobBehavior of ['running', 'reject']) {
      vi.clearAllMocks();
      mock.patchJobMetadata.mockResolvedValue({});
      const sentThreadMsgs = [];
      const progEdit = vi.fn(async () => {});
      const progDelete = vi.fn(async () => {});
      const reqCardEdit = vi.fn(async () => {});
      const thread = {
        id: 'th-sse-open',
        url: 'https://discord.com/channels/guild-1/th-sse-open',
        send: vi.fn(async (payload) => {
          sentThreadMsgs.push(payload);
          return { id: `m-${sentThreadMsgs.length}`, edit: progEdit, delete: progDelete };
        }),
      };
      const channel = {
        id: 'ch-1',
        threads: { create: vi.fn(async () => thread) },
        messages: { fetch: vi.fn(async () => ({ edit: reqCardEdit })) },
      };

      const job = {
        id: `job-open-${getJobBehavior}`,
        kind: 'quant',
        status: 'running',
        model_id: 'Qwen/Qwen3-8B',
        requester_id: 'u1',
        requester_name: 'alice',
        provider_selected: 'colab',
        config: { variants: ['4.0'] },
        quote: { provider_selected: 'colab', colab_tier: 'A100' },
        metadata: { channel_id: 'ch-1', card_message_id: 'req-open' },
        created_at: 1_730_000_000,
      };

      mock.subscribeJobEvents.mockImplementation((_id, { onError }) => ({
        close: vi.fn(),
        done: (async () => {
          onError?.(Object.assign(new Error('HTTP 401'), { status: 401 }));
        })(),
      }));

      if (getJobBehavior === 'running') {
        mock.getJob.mockResolvedValue({ ...job, status: 'running' });
      } else {
        mock.getJob.mockRejectedValue(new Error('network error'));
      }

      const returned = await attachJobStream({ client: {}, job, channel });

      expect(returned.status).toBe('running');
      expect(sentThreadMsgs).toHaveLength(1); // Only initial progress card; no false failure card.
      expect(progDelete).not.toHaveBeenCalled();
      expect(reqCardEdit).not.toHaveBeenCalled();
      expect(mock.patchJobMetadata).not.toHaveBeenCalledWith(
        job.id,
        expect.objectContaining({ result_message_id: expect.anything() })
      );
    }
  });

  it('caps retryButtons label at 80 characters for 12-variant partial failure', () => {
    const all12 = [
      '2.011', '2.511', '3.011', '3.511', '4.011', '4.511',
      '5.011', '5.511', '6.011', '6.511', '7.011', '7.511',
    ];
    const failed11 = all12.slice(0, 11);
    const row = retryButtons('job12345', failed11, all12);
    const label = row.toJSON().components[0].label;
    expect(label.length).toBeLessThanOrEqual(80);
    expect(label).toBe('Retry 11 failed');
  });

  it('renders Preempted stage and error reason on SSE kind=status interrupted event', async () => {
    mock.patchJobMetadata.mockResolvedValue({});
    const progEdits = [];
    const thread = {
      id: 'th-int',
      url: 'https://discord.com/channels/guild-1/th-int',
      send: vi.fn(async () => ({
        id: 'm-int',
        edit: vi.fn(async (payload) => progEdits.push(payload)),
        delete: vi.fn(async () => {}),
      })),
    };
    const channel = {
      id: 'ch-1',
      threads: { create: vi.fn(async () => thread) },
      messages: { fetch: vi.fn(async () => ({ edit: vi.fn(async () => {}) })) },
    };
    const job = {
      id: 'job-int-sse',
      kind: 'quant',
      status: 'running',
      model_id: 'Qwen/Qwen3-8B',
      requester_id: 'u1',
      requester_name: 'alice',
      provider_selected: 'colab',
      config: { variants: ['4.0'] },
      quote: { provider_selected: 'colab', colab_tier: 'A100' },
      metadata: { channel_id: 'ch-1', card_message_id: 'req-int' },
      created_at: 1_730_000_000,
    };

    mock.subscribeJobEvents.mockImplementation((_id, { onEvent }) => ({
      close: vi.fn(),
      done: (async () => {
        await onEvent({
          kind: 'status',
          stage: 'preempted',
          payload: {
            status: 'interrupted',
            error: 'Preempted and no eligible Colab accounts remain in pool',
          },
        });
      })(),
    }));
    mock.getJob.mockResolvedValue({ ...job, status: 'interrupted' });

    await attachJobStream({ client: {}, job, channel });

    expect(progEdits.length).toBeGreaterThanOrEqual(1);
    const lastEmbed = progEdits[progEdits.length - 1].embeds[0].toJSON();
    const rendered = JSON.stringify(lastEmbed);
    expect(rendered).toContain('Preempted');
    expect(rendered).toContain('no eligible Colab accounts');
  });

  it('syncs public approval card, button label, and metadata with authoritative job.quote RunPod fallback', async () => {
    mock.quote.mockResolvedValue({
      eligible: true,
      provider_requested: 'auto',
      provider_selected: 'colab',
      fallback_to_runpod: false,
      requires_runpod_spend_ack: false,
      colab_tier: 'A100',
      gpu_name: 'A100',
      low_hours: 1.0,
      high_hours: 2.0,
      low_usd: 0,
      high_usd: 0,
      variants_to_run: ['4.0'],
      already_uploaded: [],
    });
    const authoritativeRunpodQuote = {
      eligible: true,
      provider_requested: 'auto',
      provider_selected: 'runpod',
      fallback_to_runpod: true,
      fallback_reason: 'All Colab accounts exhausted',
      requires_runpod_spend_ack: true,
      gpu_name: 'RTX 4090',
      low_hours: 1.5,
      high_hours: 3.0,
      low_usd: 1.2,
      high_usd: 2.4,
      variants_to_run: ['4.0'],
      already_uploaded: [],
    };
    mock.createJob.mockResolvedValue({
      id: 'job-fallback-sync',
      kind: 'quant',
      status: 'pending_approval',
      model_id: 'Qwen/Qwen3-8B',
      requester_id: 'u1',
      requester_name: 'alice',
      provider_requested: 'auto',
      provider_selected: 'runpod',
      config: { variants: ['4.0'] },
      quote: authoritativeRunpodQuote,
      metadata: {
        channel_id: 'ch-1',
        card: { provider: 'Colab (A100)', estimate: 'Colab CU (~1.0-2.0h)' },
      },
    });
    mock.patchJobMetadata.mockResolvedValue({});

    const interaction = makeInteraction({ url: 'Qwen/Qwen3-8B', bpw: '4.0', provider: 'auto' });
    await handleQuant(interaction);

    expect(interaction.channel.send).toHaveBeenCalledTimes(1);
    const postedPayload = interaction.channel.send.mock.calls[0][0];
    const embedJson = postedPayload.embeds[0].toJSON();
    const fields = Object.fromEntries(embedJson.fields.map((f) => [f.name, f.value]));
    expect(fields.Provider).toContain('RunPod');
    expect(fields.Provider).toContain('RTX 4090');
    expect(fields.Estimate).toContain('$1.20');
    expect(fields.Estimate).toContain('$2.40');

    const approveBtn = postedPayload.components[0].toJSON().components[0];
    expect(approveBtn.label).toBe('Approve (RunPod)');

    expect(mock.patchJobMetadata).toHaveBeenCalledWith(
      'job-fallback-sync',
      expect.objectContaining({
        channel_id: 'ch-1',
        card_message_id: 'card-1',
        card: expect.objectContaining({
          provider: expect.stringContaining('RunPod'),
          estimate: expect.stringContaining('$1.20'),
        }),
      })
    );
  });
});
