import { describe, it, expect } from 'vitest';

process.env.BOT_TOKEN ??= 'test';
process.env.CLIENT_ID ??= 'test';
process.env.GUILD_ID ??= 'test';

const cards = await import('../src/utils/cards.js');
const { jobOutcome, jobSpend, whereNow, modelLine, optionsLine, quoteFacts } =
  await import('../src/commands/quant.js');

const job = {
  id: '5bbfec93-aaaa',
  model_id: 'org/Model-27B',
  requester_id: 'u1',
  provider_requested: 'auto',
  provider_selected: 'colab',
  config: { variants: ['4.0'] },
  quote: { provider_selected: 'colab', colab_tier: 'A100' },
  created_at: 1_730_000_000,
};
const field = (e, name) => e.toJSON().fields.find((f) => f.name === name)?.value;
const names = (e) => e.toJSON().fields.map((f) => f.name);
const ok = (v, extra = {}) => ({ variant: v, bpw: v, pushed: true, url: `https://huggingface.co/o/m-${v}`, ...extra });
const bad = (v, error) => ({ variant: v, bpw: v, pushed: false, url: null, error });
const spend = { cost: 0.86, pods: [{ gpu: 'NVIDIA GeForce RTX 4090', cloud: 'SECURE', cost: 0.86 }] };

describe('the result card', () => {
  it('says what failed in one line, red, with provider and cost', () => {
    const rpJob = { ...job, provider_selected: 'runpod', quote: { provider_selected: 'runpod', gpu_name: 'RTX 4090' } };
    const results = [bad('4.0', 'Out of system RAM at lm_head (49 GB pod)')];
    const e = cards.resultCard(rpJob, {
      results,
      outcome: jobOutcome(['4.0'], results),
      spend,
      startedAt: 0,
      endedAt: 58 * 60_000,
    });
    const j = e.toJSON();
    expect(j.title).toBe('Failed to quantize Model-27B');
    expect(j.color).toBe(cards.COLOR.failed);
    expect(names(e)).toEqual(['Error', 'Provider', 'GPU', 'Time', 'Cost']);
    expect(field(e, 'Error')).toBe('Out of system RAM at lm_head (49 GB pod)');
    expect(field(e, 'GPU')).toBe('RTX 4090');
    expect(field(e, 'Time')).toBe('58 minutes');
    expect(field(e, 'Cost')).toBe('$0.86');
  });

  it('puts size, KL and the repo on one line per bitrate', () => {
    const results = [ok('4.0', { sizeGb: 15.9, kl: 0.0315, sample: 'Rain on the roof.' })];
    const e = cards.resultCard(job, {
      results,
      outcome: jobOutcome(['4.0'], results),
      spend,
      collectionUrl: 'https://huggingface.co/collections/x',
    });
    expect(e.toJSON().title).toBe('Quantized Model-27B');
    expect(e.toJSON().url).toBe('https://huggingface.co/collections/x');
    expect(field(e, '4.0 bpw')).toBe('15.9 GB, KL 0.0315, [repo](https://huggingface.co/o/m-4.0)\n> Rain on the roof.');
  });

  it('marks a partial job amber and keeps the failed bitrate in its place', () => {
    const v = ['4.0', '5.0'];
    const results = [ok('4.0'), bad('5.0', 'cli exit 1')];
    const e = cards.resultCard({ ...job, config: { variants: v } }, { results, outcome: jobOutcome(v, results) });
    expect(e.toJSON().title).toBe('Partly quantized Model-27B');
    expect(e.toJSON().color).toBe(cards.COLOR.partial);
    expect(field(e, '5.0 bpw')).toBe('Failed: The controller exited with code 1');
  });

  it('never shows raw emoji across card types', () => {
    const results = [bad('4.0', 'Out of GPU memory at layer 41 of 64 (24 GB card)')];
    const samples = [
      cards.requestCard(job),
      cards.progressCard(job, { rows: [{ variant: '4.0', stage: 'Preempted', overall: 40 }], startedAt: 1000 }),
      cards.resultCard(job, { results, outcome: jobOutcome(['4.0'], results) }),
      cards.stoppedCard({ ...job, stopped_by: 'u1', stopped_at: 1_730_001_000 }),
    ];
    for (const e of samples) {
      expect(JSON.stringify(e.toJSON())).not.toMatch(/\p{Extended_Pictographic}/u);
    }
  });
});

describe('the request card', () => {
  const j = {
    ...job,
    metadata: {
      card: {
        model: '27.8B dense with vision, 55.6 GB',
        provider: 'Colab (A100)',
        gpu: 'A100',
        estimate: 'Colab CU (~1.0-1.6h)',
        balance: 8.66,
      },
    },
  };

  it('is purple while pending and NEVER exposes Balance or burn rates', () => {
    const e = cards.requestCard(j);
    expect(e.toJSON().color).toBe(cards.COLOR.request);
    expect(e.toJSON().title).toBe('Quantize Model-27B');
    expect(names(e)).toEqual(['Requested by', 'Bitrate', 'Provider', 'Model', 'GPU', 'Estimate']);
    expect(names(e)).not.toContain('Balance');
    expect(JSON.stringify(e.toJSON())).not.toContain('8.66');
    expect(field(e, 'Provider')).toBe('Colab (A100)');
  });

  it('highlights RunPod spend fallback visibly in amber while pending', () => {
    const fb = {
      ...job,
      provider_requested: 'auto',
      provider_selected: 'runpod',
      quote: {
        provider_selected: 'runpod',
        fallback_to_runpod: true,
        fallback_reason: 'Model exceeds Colab 80 GB VRAM cap',
        requires_runpod_spend_ack: true,
        gpu_name: 'RTX PRO 6000',
      },
      metadata: {
        card: {
          model: '70B dense, 140.0 GB',
          estimate: '$1.95 to $3.40',
        },
      },
    };
    const e = cards.requestCard(fb, { state: 'pending' });
    expect(e.toJSON().color).toBe(cards.COLOR.partial);
    expect(field(e, 'Provider')).toContain('RunPod');
    expect(field(e, 'RunPod spend fallback')).toContain('exceeds Colab 80 GB VRAM cap');
    expect(field(e, 'RunPod spend fallback')).toContain('Approving will spend RunPod balance');
  });

  it('handles approved, denied, and cancelled states', () => {
    const a = cards.requestCard(j, { state: 'approved', by: 'admin', at: 1_000 });
    expect(a.toJSON().color).toBe(cards.COLOR.done);
    expect(field(a, 'Approved by')).toBe('<@admin> <t:1:R>');
    const d = cards.requestCard(j, { state: 'denied', by: 'admin' });
    expect(d.toJSON().color).toBe(cards.COLOR.idle);
    expect(field(d, 'Denied by')).toBe('<@admin>');
    const c = cards.requestCard(j, { state: 'cancelled', by: 'u1', at: 2_000 });
    expect(c.toJSON().color).toBe(cards.COLOR.idle);
    expect(field(c, 'Cancelled by')).toBe('<@u1> <t:2:R>');
  });
});

describe('the progress card', () => {
  it('renders provider label, progress bars, and Bootstrapping/Preempted/Resuming states', () => {
    const rpJob = { ...job, provider_selected: 'runpod', quote: { provider_selected: 'runpod', gpu_name: 'RTX PRO 6000' } };
    const e = cards.progressCard(rpJob, {
      startedAt: 1_000,
      providerLabel: 'RunPod (RTX PRO 6000)',
      rows: [
        {
          variant: '4.0',
          gpu: 'NVIDIA RTX PRO 6000 Blackwell Server Edition',
          stage: 'Quantizing',
          overall: 43,
          layer: 28,
          layers: 64,
          etaAt: 24 * 60_000,
        },
        { variant: '5.0', stage: 'Bootstrapping', overall: 5 },
      ],
      spent: 1.42,
      estimate: '$1.90 to $3.40',
    });
    expect(e.toJSON().description).toContain('Provider: RunPod (RTX PRO 6000)');
    expect(field(e, '4.0 bpw on RTX PRO 6000')).toBe('`█████████░░░░░░░░░░░` 43%\nLayer 28 of 64, done <t:1440:R>');
    expect(field(e, '5.0 bpw')).toContain('Bootstrapping runtime');
    expect(field(e, 'Cost so far')).toBe('$1.42');

    expect(cards.rowStatus({ stage: 'Preempted' })).toContain('Preempted');
    expect(cards.rowStatus({ stage: 'Resuming' })).toContain('Resuming from checkpoint');
  });
});

describe('small pieces', () => {
  it('shortens card names and formats durations', () => {
    expect(cards.gpuName('NVIDIA RTX PRO 6000 Blackwell Server Edition')).toBe('RTX PRO 6000');
    expect(cards.gpuName('NVIDIA GeForce RTX 4090')).toBe('RTX 4090');
    expect(cards.duration(20)).toBe('under a minute');
    expect(cards.duration(60)).toBe('1 minute');
    expect(cards.duration(72 * 60)).toBe('1 hour 12 minutes');
  });

  it('says where a stopped job had got to', () => {
    expect(whereNow([{ stage: 'Quantizing', layer: 28, layers: 64 }])).toBe('at layer 28 of 64');
    expect(whereNow([{ stage: 'Downloading' }])).toBe('while downloading');
    expect(whereNow([{ stage: 'Preempted' }])).toBe('while awaiting Colab preemption resume');
  });

  it('builds the request facts for Colab and RunPod quotes', () => {
    expect(modelLine({ params_b: 27.8, has_vision: true, size_gb: 55.6 })).toBe('27.8B dense with vision, 55.6 GB');
    expect(modelLine({ is_moe: true, size_gb: 70.2 })).toBe('MoE, 70.2 GB');
    expect(optionsLine({ variants: ['4.0'] })).toBe(null);
    expect(optionsLine({ sc: true, sc_lite: true, donor_bpw: '6.0', head_bits: 6, min_vram: 48 })).toBe(
      'Self-calibration, trace only\nBuilds a 6.0 bpw donor first\nHead 6 bits\nAt least 48 GB of VRAM'
    );
    expect(
      quoteFacts({
        provider_selected: 'runpod',
        low_usd: 0.95,
        high_usd: 1.7,
        gpu_name: 'RTX PRO 6000',
      })
    ).toEqual({
      provider: 'RunPod (RTX PRO 6000)',
      gpu: 'RTX PRO 6000',
      estimate: '$0.95 to $1.70',
      fallbackReason: null,
    });
    expect(
      quoteFacts({
        provider_selected: 'colab',
        colab_tier: 'A100',
        low_hours: 1.0,
        high_hours: 1.5,
      })
    ).toEqual({
      provider: 'Colab (A100)',
      gpu: 'A100',
      estimate: 'Colab CU (~1.0-1.5h)',
      fallbackReason: null,
    });
  });

  it('computes spend from job runs as well as legacy podCost', () => {
    expect(
      jobSpend({
        runs: [{ gpu_type: 'NVIDIA RTX 4090', cloud_type: 'SECURE', actual_cost_usd: 1.25 }],
      }).cost
    ).toBe(1.25);
  });
});
