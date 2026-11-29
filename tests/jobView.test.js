import { describe, it, expect } from 'vitest';

process.env.BOT_TOKEN ??= 'test';
process.env.CLIENT_ID ??= 'test';
process.env.GUILD_ID ??= 'guild-1';

const { activeLines, historyLines, counts } = await import('../src/services/jobView.js');

const BASE = 1_730_000_000;
const JOBS = [
  {
    id: 'aaaa1111bbbb2222',
    kind: 'quant',
    model_id: 'o/A',
    config: { variants: ['4.0'] },
    status: 'running',
    provider_selected: 'colab',
    quote: { colab_tier: 'A100' },
    requester_id: '1',
    created_at: BASE + 100,
    started_at: BASE + 200,
    metadata: { thread_id: 't1' },
  },
  {
    id: 'bbbb1111cccc2222',
    kind: 'quant',
    model_id: 'o/B',
    config: { variants: ['3.6'], sc: true },
    status: 'pending_approval',
    provider_selected: 'runpod',
    quote: { fallback_to_runpod: true },
    requester_id: '2',
    created_at: BASE + 300,
    metadata: { channel_id: 'ch1', card_message_id: 'm1' },
  },
  {
    id: 'cccc1111dddd2222',
    kind: 'quant',
    model_id: 'o/C',
    config: { variants: ['4.0', '5.0'] },
    status: 'completed',
    provider_selected: 'runpod',
    requester_id: '1',
    completed_at: BASE + 500,
    runs: [{ actual_cost_usd: 0.92 }],
    metadata: { thread_id: 't3' },
  },
  {
    id: 'dddd1111eeee2222',
    kind: 'quant',
    model_id: 'o/D',
    config: { variants: ['3.0'], sc: true, sc_lite: true },
    status: 'failed',
    provider_selected: 'colab',
    requester_id: '3',
    failed_at: BASE + 600,
  },
  {
    id: 'eeee1111ffff2222',
    kind: 'quant',
    model_id: 'o/E',
    config: { variants: ['2.0'] },
    status: 'cancelled',
    provider_selected: 'colab',
    requester_id: '3',
    updated_at: BASE + 400,
  },
];

describe('what /queue shows', () => {
  it('lists running and waiting jobs with short IDs, provider tags, and clickable links', () => {
    const lines = activeLines(JOBS);
    expect(lines).toHaveLength(2);
    expect(lines[0]).toContain('`aaaa1111`');
    expect(lines[0]).toContain('`o/A` 4.0');
    expect(lines[0]).toContain('Colab (A100)');
    expect(lines[0]).toContain('[thread](https://discord.com/channels/guild-1/t1)');
    expect(lines[1]).toContain('`bbbb1111`');
    expect(lines[1]).toContain('`o/B` 3.6 · SC');
    expect(lines[1]).toContain('RunPod (fallback)');
    expect(lines[1]).toContain('[card](https://discord.com/channels/guild-1/ch1/m1)');
    expect(lines[1]).toContain('asked');
  });

  it('returns empty list when no jobs exist', () => {
    expect(activeLines([])).toEqual([]);
  });
});

describe('what /history shows', () => {
  it('orders finished jobs newest first including cancelled, cost, and links', () => {
    const lines = historyLines(JOBS);
    expect(lines.map((l) => l.match(/`(o\/\w)`/)[1])).toEqual(['o/D', 'o/C', 'o/E']);
    expect(lines[0]).toContain('SCT');
    expect(lines[1]).toContain('$0.92');
    expect(lines[1]).toContain('[thread](https://discord.com/channels/guild-1/t3)');
    expect(lines[2]).toContain('[cancelled]');
  });

  it('stops at the limit', () => {
    expect(historyLines(JOBS, 1)).toHaveLength(1);
  });
});

it('counts jobs by status', () => {
  expect(counts(JOBS)).toMatchObject({ running: 1, completed: 1, failed: 1, cancelled: 1 });
});
