import { describe, it, expect } from 'vitest';

process.env.BOT_TOKEN ??= 'test';
process.env.CLIENT_ID ??= 'test';
process.env.GUILD_ID ??= 'test';

const { expandBpw, BPW_PRESETS } = await import('../src/commands/quant.js');

describe('bpw presets', () => {
  it('expands a preset in place and keeps typed numbers', () => {
    expect(expandBpw('low')).toEqual(BPW_PRESETS.low);
    expect(expandBpw('low, 6.0')).toEqual([...BPW_PRESETS.low, '6.0']);
    expect(expandBpw('3.6')).toEqual(['3.6']);
  });

  it('is case-insensitive and drops repeats', () => {
    expect(expandBpw('LOW,low,3.0')).toEqual(BPW_PRESETS.low);
  });

  it('leaves a typo for the caller to refuse rather than dropping it', () => {
    expect(expandBpw('4.0,lwo')).toEqual(['4.0', 'lwo']);
  });
});
