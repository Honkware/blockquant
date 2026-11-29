import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { describe, it, expect, vi, afterAll } from 'vitest';

process.env.BOT_TOKEN ??= 'test';
process.env.CLIENT_ID ??= 'test';
process.env.GUILD_ID ??= 'test';
process.env.HF_TOKEN ??= 'test';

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
      // Ensures the old callback-offset bug (turning match offset into key=) never returns.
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
  it('retires /cache and avoids em dashes in choice labels', () => {
    const names = commands.map((c) => c.toJSON().name);
    expect(names).not.toContain('cache');
    const serialized = JSON.stringify(commands.map((c) => c.toJSON()));
    expect(serialized).not.toContain('\u2014');
  });
});

describe('multi-variant SC progress tracking in attachToCli', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'bq-sc-prog-'));

  afterAll(() => {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  });

  it('tracks quant percentage and overall progress independently per bpw', async () => {
    vi.resetModules();
    let finish;
    vi.doMock('../src/services/detached.js', () => ({
      spawnDetached: vi.fn(),
      wait: (_handle, { onTick } = {}) =>
        new Promise((resolve) => {
          finish = () => {
            onTick?.();
            resolve({ code: 0, signal: null });
          };
        }),
    }));
    const { attachToCli } = await import('../src/services/runpodCli.js');

    const logPath = path.join(tmpDir, 'sc.log');
    fs.writeFileSync(
      logPath,
      [
        '[quantize] 3.0 bpw starting',
        '[progress] quantize 3.0 50% (layer 16/32)',
        '[progress] quantize 3.0 100% (layer 32/32)',
        '[upload] 3.0 bpw done -> https://huggingface.co/o/M-exl3-SC-3.0bpw-H6',
        '[quantize] 4.0 bpw starting',
        '[progress] quantize 4.0 25% (layer 8/32)',
        '[progress] quantize 4.0 75% (layer 24/32)',
        '[upload] 4.0 bpw done -> https://huggingface.co/o/M-exl3-SC-4.0bpw-H6',
      ].join('\n') + '\n'
    );

    const events = [];
    const p = attachToCli(
      { id: 'sc-1', pid: process.pid, logPath },
      { variants: ['3.0', '4.0'], sc: true, onProgress: (e) => events.push(e) }
    );
    finish();
    const res = await p;
    expect(res.map((r) => r.pushed)).toEqual([true, true]);

    const fourEvents = events.filter((e) => e.currentBPW === '4.0' && e.stage === 'Quantizing');
    expect(fourEvents.some((e) => e.message.startsWith('25%') && e.overall < 90)).toBe(true);
    expect(fourEvents.some((e) => e.message.startsWith('75%') && e.overall > 70)).toBe(true);
  });
});

describe('recoverJobs donor handle isolation', () => {
  it('keys donor controllers under __donor__ instead of colliding with variant bpw', async () => {
    vi.resetModules();
    const resumed = [];
    vi.doMock('../src/services/db.js', () => ({
      JOB_STATUS: { queued: 'queued', running: 'running', interrupted: 'interrupted', failed: 'failed' },
      listRecoverableJobs: async () => [
        { id: 'job-sc', modelId: 'o/M', variants: ['6.0'], threadId: 't1', progressMessageId: 'm1' },
      ],
      patchJob: async () => {},
    }));
    vi.doMock('../src/services/detached.js', () => ({
      list: () => [
        {
          id: 'ctrl-donor',
          kind: 'quant',
          pid: 9999,
          running: true,
          logPath: '/tmp/donor.log',
          meta: { jobId: 'job-sc', modelId: 'o/M', variants: ['6.0'], donor: true },
        },
      ],
      drop: vi.fn(),
    }));

    const { recoverJobs } = await import('../src/services/recover.js');
    await recoverJobs({
      client: {},
      resume: async (payload) => {
        resumed.push(payload);
      },
    });
    expect(resumed).toHaveLength(1);
    expect(resumed[0].resumeFrom.has('__donor__')).toBe(true);
    expect(resumed[0].resumeFrom.has('6.0')).toBe(false);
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
