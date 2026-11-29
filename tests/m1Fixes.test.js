import { describe, it, expect } from 'vitest';

process.env.BOT_TOKEN ??= 'test';
process.env.CLIENT_ID ??= 'test';
process.env.GUILD_ID ??= 'test';

const { MAX_SVG_BYTES, renderSvgToPng } = await import('../src/utils/svg.js');
const { redactText, redactObject } = await import('../src/logger.js');
const { sanitizeErrorText } = await import('../src/errors/taxonomy.js');
const { commands } = await import('../src/commands/definitions.js');

describe('SVG size cap', () => {
  it('rejects SVGs larger than MAX_SVG_BYTES', () => {
    const huge = `<svg xmlns="http://www.w3.org/2000/svg">${'a'.repeat(MAX_SVG_BYTES)}</svg>`;
    expect(() => renderSvgToPng(huge)).toThrow(/512 KB/);
  });
});

describe('secret redaction', () => {
  it('redacts provider tokens, bearer headers, and key=value pairs without offset corruption', () => {
    const hf = 'hf_AbCdEfGhIjKlMnOpQrStUvWxYz1234';
    const rpa = 'rpa_1234567890abcdef123456';
    const ghp = 'ghp_1234567890abcdefghijklmnop';
    const sk = 'sk-proj1234567890abcdef';
    const sample = `Authorization: Bearer ${rpa} token=${hf} api_key=${sk} gh=${ghp}`;

    for (const fn of [redactText, sanitizeErrorText]) {
      const clean = fn(sample);
      expect(clean).not.toContain(hf);
      expect(clean).not.toContain(rpa);
      expect(clean).not.toContain(ghp);
      expect(clean).not.toContain(sk);
      expect(clean).toContain('[REDACTED]');
      expect(clean).not.toMatch(/\d+=\[REDACTED\]/);
    }
  });

  it('handles circular object references without throwing', () => {
    const obj = { ok: 'value', apiKey: 'rpa_secret1234567890abcd' };
    obj.self = obj;
    const redacted = redactObject(obj);
    expect(redacted.apiKey).toBe('[REDACTED]');
    expect(redacted.self).toBe('[Circular]');
  });
});

describe('slash command definitions', () => {
  it('retires /cache, avoids em dashes, and enforces admin permissions on admin commands', () => {
    const json = commands.map((c) => c.toJSON());
    const byName = Object.fromEntries(json.map((c) => [c.name, c]));
    expect(byName.cache).toBeUndefined();
    expect(JSON.stringify(json)).not.toContain('\u2014');
    for (const adminCmd of ['config', 'pause', 'resume', 'diag']) {
      expect(byName[adminCmd].default_member_permissions).toBe('8');
    }
  });
});

describe('safe Discord description truncation', () => {
  it('caps catbench gallery list at 3900 chars without splitting backticks', async () => {
    const { formatGalleryList } = await import('../src/commands/catbench.js');
    const names = Array.from(
      { length: 200 },
      (_, i) => `\`Super-Long-CatBench-Model-Name-${String(i).padStart(3, '0')}-Instruct-FP8-256B\``
    );
    const out = formatGalleryList(names, 3900);
    expect(out.length).toBeLessThanOrEqual(3900);
    expect((out.match(/`/g) || []).length % 2).toBe(0);
    expect(out).toMatch(/\.\.\.and \d+ more$/);
  });

  it('caps info joinLinesCapped at 3900 chars including trailer', async () => {
    const { joinLinesCapped } = await import('../src/commands/info.js');
    const lines = Array.from(
      { length: 200 },
      (_, i) => `\`Honkware/M-${String(i).padStart(3, '0')}-${'a'.repeat(41)}\` · 4.0 bpw · started <t:1795901465:R>`
    );
    const out = joinLinesCapped(lines, 3900);
    expect(out.length).toBeLessThanOrEqual(3900);
    expect((out.match(/`/g) || []).length % 2).toBe(0);
    expect(out).toMatch(/\n\.\.\.and \d+ more$/);
  });

  it('caps quants formatCapped at 3900 chars including trailer without splitting links', async () => {
    const { formatCapped } = await import('../src/commands/quants.js');
    const items = Array.from({ length: 200 }, (_, i) => ({
      id: `Honkware/M-${String(i).padStart(3, '0')}-xxxxxxxxxxxxxxxx`,
      bpw: 4,
      kind: 'SC',
    }));
    const out = formatCapped(items, 3900);
    expect(out.length).toBeLessThanOrEqual(3900);
    expect((out.match(/`/g) || []).length % 2).toBe(0);
    expect(out).toMatch(/\n\.\.\.and \d+ more$/);
  });

  it('accounts for separators after leading empty entries without exceeding maxChars', async () => {
    const { joinLinesCapped } = await import('../src/commands/info.js');
    const { formatGalleryList } = await import('../src/commands/catbench.js');

    const singleEmpty = joinLinesCapped(['', 'a'.repeat(3886), 'b'.repeat(20)], 3900);
    expect(singleEmpty.length).toBeLessThanOrEqual(3900);
    expect(singleEmpty).toMatch(/\.\.\.and 2 more$/);

    const manyEmpty = joinLinesCapped([...Array(20).fill(''), 'a'.repeat(3880), 'b'.repeat(20)], 3900);
    expect(manyEmpty.length).toBeLessThanOrEqual(3900);
    expect(manyEmpty).toMatch(/\.\.\.and 2 more$/);

    const galleryEmpty = formatGalleryList(['', '`' + 'a'.repeat(3882) + '`', '`b`'.repeat(10)], 3900);
    expect(galleryEmpty.length).toBeLessThanOrEqual(3900);
    expect((galleryEmpty.match(/`/g) || []).length % 2).toBe(0);
    expect(galleryEmpty).toMatch(/\.\.\.and 2 more$/);
  });
});
