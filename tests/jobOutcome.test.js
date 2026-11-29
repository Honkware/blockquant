import { describe, it, expect } from 'vitest';

process.env.BOT_TOKEN ??= 'test';
process.env.CLIENT_ID ??= 'test';
process.env.GUILD_ID ??= 'test';

const { jobOutcome, jobSpend, normalizeOutputs } = await import('../src/commands/quant.js');

const ok = (v, url) => ({ variant: v, bpw: v, pushed: true, url, error: null });
const bad = (v, error) => ({ variant: v, bpw: v, pushed: false, url: null, error });

describe('judging a finished job', () => {
  it('fails a self-calibrated job whose only success was its own donor', () => {
    const o = jobOutcome(['3.6'], [
      ok('4.0', 'https://huggingface.co/Honkware/Swift-Qwen3.8-27b-exl3-4.0bpw'),
      bad('3.6', 'pod exited without a result file and nothing reached HF'),
    ]);
    expect(o.status).toBe('failed');
    expect(o.allDone).toBe(false);
    expect(o.failed).toEqual(['3.6']);
    expect(o.reason).toMatch(/pod exited/);
  });

  it('still reports the donor that did land', () => {
    const o = jobOutcome(['3.6'], [ok('4.0', 'u/donor'), bad('3.6', 'x')]);
    expect(o.extras).toEqual(['u/donor']);
  });

  it('is done when everything asked for landed (including API hf_repo_id outputs)', () => {
    const norm = normalizeOutputs([
      { variant: '3.6', hf_repo_id: 'Honkware/Model-exl3-SC-3.6bpw', _size_gb: 14.2, kl_div: 0.025 },
    ]);
    const o = jobOutcome(['3.6'], norm);
    expect(o.status).toBe('completed');
    expect(o.allDone).toBe(true);
    expect(o.failed).toEqual([]);
    expect(norm[0].sizeGb).toBe(14.2);
    expect(norm[0].kl).toBe(0.025);
  });

  it('calls a mixed multi-bitrate job completed but names what failed', () => {
    const o = jobOutcome(['3.0', '4.0'], [ok('3.0', 'u/3'), bad('4.0', 'oom')]);
    expect(o.status).toBe('completed');
    expect(o.allDone).toBe(false);
    expect(o.failed).toEqual(['4.0']);
  });

  it('fails a plain job where nothing landed', () => {
    const o = jobOutcome(['4.0'], [bad('4.0', 'no GPU')]);
    expect(o.status).toBe('failed');
  });

  it('matches variants whatever form the bitrate arrived in', () => {
    const o = jobOutcome(['5.0'], [{ bpw: '5.0', pushed: true, url: 'u' }]);
    expect(o.allDone).toBe(true);
  });

  it('does not count a failed donor as an extra', () => {
    const o = jobOutcome(['3.6'], [bad('4.0', 'x'), bad('3.6', 'y')]);
    expect(o.extras).toEqual([]);
  });
});

describe('a donor at the same bitrate as its target', () => {
  it('does not let the donor stand in for a failed SC variant', () => {
    const o = jobOutcome(['4.0'], [{ ...ok('4.0', 'u/donor'), donor: true }, bad('4.0', 'oom')]);
    expect(o.status).toBe('failed');
    expect(o.failed).toEqual(['4.0']);
    expect(o.extras).toEqual(['u/donor']);
  });

  it('is done when the SC variant landed', () => {
    const o = jobOutcome(['4.0'], [{ ...ok('4.0', 'u/donor'), donor: true }, ok('4.0', 'u/sc')]);
    expect(o.allDone).toBe(true);
    expect(o.extras).toEqual(['u/donor']);
  });
});

describe('a drafter quantized beside the model', () => {
  it('is published extra, and never stands in for the model', () => {
    const drafter = { variant: 'drafter', bpw: 'drafter 4.0', pushed: true, url: 'u/drafter', drafter: true };
    const o = jobOutcome(['4.0'], [bad('4.0', 'oom'), drafter]);
    expect(o.status).toBe('failed');
    expect(o.extras).toEqual(['u/drafter']);
    expect(jobOutcome(['4.0'], [ok('4.0', 'u/q'), drafter]).allDone).toBe(true);
  });
});

describe('what a job cost', () => {
  it('sums API run records or legacy podCost records', () => {
    const s = jobSpend({
      runs: [
        { gpu_type: 'A100', cloud_type: 'SECURE', actual_cost_usd: 3.25 },
        { gpu_type: 'A100', cloud_type: 'SECURE', actual_cost_usd: 1.5 },
      ],
    });
    expect(s.cost).toBeCloseTo(4.75, 6);
    expect(s.cards).toBe('A100 (secure)');
  });

  it('says nothing when no cost was recorded', () => {
    expect(jobSpend([{}, { variant: '4.0' }])).toBe(null);
    expect(jobSpend({ runs: [] })).toBe(null);
    expect(jobSpend({ id: 'no-runs' })).toBe(null);
  });
});
