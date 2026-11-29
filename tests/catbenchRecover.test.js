import { describe, it, expect, vi } from 'vitest';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';

process.env.BOT_TOKEN ??= 'test';
process.env.CLIENT_ID ??= 'test';
process.env.GUILD_ID ??= 'test';

const { parseRecoverArgs, recoverCatbenchFile } = await import('../scripts/catbench-recover.mjs');
const { benchName, gradeRun } = await import('../src/services/catbench.js');

const SAMPLE_SVG =
  '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">' +
  '<rect width="200" height="200" fill="#f0f4ff"/>' +
  '<circle cx="100" cy="110" r="55" fill="#f59e0b" stroke="#1f2937" stroke-width="4"/>' +
  '<polygon points="55,70 72,28 92,62" fill="#f59e0b" stroke="#1f2937" stroke-width="4"/>' +
  '<polygon points="145,70 128,28 108,62" fill="#f59e0b" stroke="#1f2937" stroke-width="4"/>' +
  '<circle cx="82" cy="100" r="7" fill="#111827"/>' +
  '<circle cx="118" cy="100" r="7" fill="#111827"/>' +
  '<path d="M 88 124 Q 100 136 112 124" fill="none" stroke="#111827" stroke-width="4"/>' +
  '</svg>';

function makeResultFile(dir, extra = {}) {
  const file = path.join(dir, 'catbench-qwen-1700000000.json');
  const payload = {
    model_id: 'Qwen/Qwen3-8B',
    status: 'complete',
    svg: SAMPLE_SVG,
    python_source: 'import matplotlib.pyplot as plt\nplt.plot([0, 1])',
    python_png_b64: Buffer.alloc(2048, 0x42).toString('base64'),
    loader: 'transformers',
    engine: '4.57.0',
    format: 'bf16',
    upstream_render_ok: true,
    ...extra,
  };
  writeFileSync(file, JSON.stringify(payload), 'utf8');
  return file;
}

function makeStubLog() {
  return {
    out: [],
    err: [],
    log(msg) {
      this.out.push(String(msg));
    },
    error(msg) {
      this.err.push(String(msg));
    },
  };
}

describe('scripts/catbench-recover.mjs', () => {
  it('parses file, --latest, --dry-run, and --job-id forms cleanly', () => {
    expect(parseRecoverArgs(['result.json', '--job-id', 'cb-123'])).toEqual({
      dryRun: false,
      latest: false,
      jobId: 'cb-123',
      file: 'result.json',
      error: null,
    });
    expect(parseRecoverArgs(['--latest', '--job-id=cb-456', '--dry-run'])).toEqual({
      dryRun: true,
      latest: true,
      jobId: 'cb-456',
      file: null,
      error: null,
    });
    expect(parseRecoverArgs(['result.json', '--job-id']).error).toMatch(/missing value/);
    expect(parseRecoverArgs(['result.json', '--unknown']).error).toMatch(/unknown option/);
  });

  it('requires jobId on non-dry-run and passes jobId to gallery.saveRun when provided', async () => {
    const dir = mkdtempSync(path.join(tmpdir(), 'bq-cb-recover-'));
    try {
      const noJobFile = makeResultFile(dir);
      const saveRun = vi.fn(async () => ({ key: 'qwen3-8b', uploaded: false }));
      const galleryMod = { benchName, gradeRun, saveRun };

      // Dry-run succeeds without --job-id and does not call saveRun.
      const dryLog = makeStubLog();
      const dryRes = await recoverCatbenchFile(noJobFile, { dryRun: true, galleryMod, log: dryLog });
      expect(dryRes.exitCode).toBe(0);
      expect(dryRes.dryRun).toBe(true);
      expect(saveRun).not.toHaveBeenCalled();

      // Non-dry-run without --job-id or result.job_id fails cleanly with usage error (exit 2).
      const missingLog = makeStubLog();
      const missingRes = await recoverCatbenchFile(noJobFile, { dryRun: false, galleryMod, log: missingLog });
      expect(missingRes.exitCode).toBe(2);
      expect(missingLog.err.join('\n')).toContain('--job-id');
      expect(saveRun).not.toHaveBeenCalled();

      // Explicit --job-id forwards jobId into gallery.saveRun.
      const okLog = makeStubLog();
      const okRes = await recoverCatbenchFile(noJobFile, {
        dryRun: false,
        jobId: 'cb-explicit-99',
        galleryMod,
        log: okLog,
      });
      expect(okRes.exitCode).toBe(0);
      expect(saveRun).toHaveBeenCalledTimes(1);
      expect(saveRun.mock.calls[0][0]).toBe('Qwen/Qwen3-8B');
      expect(saveRun.mock.calls[0][1].jobId).toBe('cb-explicit-99');
      expect(Buffer.isBuffer(saveRun.mock.calls[0][1].svgPng)).toBe(true);

      // Falls back to result.job_id when --job-id is omitted.
      saveRun.mockClear();
      const withJsonJobFile = makeResultFile(dir, { job_id: 'cb-from-json-77' });
      const jsonJobRes = await recoverCatbenchFile(withJsonJobFile, {
        dryRun: false,
        galleryMod,
        log: makeStubLog(),
      });
      expect(jsonJobRes.exitCode).toBe(0);
      expect(saveRun).toHaveBeenCalledTimes(1);
      expect(saveRun.mock.calls[0][1].jobId).toBe('cb-from-json-77');
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
