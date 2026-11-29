import { describe, it, expect } from 'vitest';

process.env.BOT_TOKEN ??= 'test';
process.env.CLIENT_ID ??= 'test';
process.env.GUILD_ID ??= 'test';

const { MAX_SVG_BYTES, renderSvgToPng, sanitizeSvg } = await import('../src/utils/svg.js');
const { applyRedactionRules } = await import('../src/utils/redact.js');
const { redactText, redactObject } = await import('../src/logger.js');
const { sanitizeErrorText } = await import('../src/errors/taxonomy.js');
const { commands } = await import('../src/commands/definitions.js');
const embeds = await import('../src/utils/embeds.js');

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

  it('truncates oversized embed titles (256) and descriptions (4096) without throwing', () => {
    const longTitle = 'No EXL3 quants of org/' + 'm'.repeat(300);
    const longDesc = 'No running job matches `' + 'a'.repeat(4300) + '`.';
    const e1 = embeds.info(longTitle, 'Nothing yet.');
    const e2 = embeds.error('Nothing to stop', longDesc);
    expect(e1.toJSON().title.length).toBeLessThanOrEqual(256);
    expect(e1.toJSON().title.endsWith('...')).toBe(true);
    expect(e2.toJSON().description.length).toBeLessThanOrEqual(4096);
    expect(e2.toJSON().description.endsWith('...')).toBe(true);
  });
});

describe('SVG XSS sanitization hardening', () => {
  it('strips nested tags, self-closing scripts, slash handlers, unquoted hrefs, and data:image/svg+xml', () => {
    const payloads = [
      '<svg><scr<script></script>ipt>alert(1)</script></svg>',
      '<svg><foreign<foreignObject></foreignObject>Object><body onload=alert(1)></body></foreignObject></svg>',
      '<svg><script xlink:href="https://evil.example/x.js"/></svg>',
      '<svg/onload=alert(1)><circle r="10"/></svg>',
      '<svg><a href=javascript:alert(1)><rect width="10" height="10"/></a></svg>',
      '<svg><a/href="javascript:alert(1)"><rect width="10" height="10"/></a></svg>',
      '<svg><image href="data:image/svg+xml,<svg onload=alert(1)>"/></svg>',
      '<svg><image href="data:image/svg+xml;base64,PHN2ZyBvbmxvYWQ9YWxlcnQoMSk+"/></svg>',
    ];

    for (const raw of payloads) {
      const clean = sanitizeSvg(raw);
      expect(clean.toLowerCase()).not.toContain('<script');
      expect(clean.toLowerCase()).not.toContain('<foreignobject');
      expect(clean.toLowerCase()).not.toMatch(/[\s/]on[a-z]+\s*=/);
      expect(clean.toLowerCase()).not.toContain('javascript:');
      expect(clean.toLowerCase()).not.toContain('data:image/svg+xml');
    }

    // Preserves safe fragment and raster data URLs.
    const safe =
      '<svg><defs><linearGradient id="g"/></defs><rect fill="url(#g)"/><use href="#g"/><image href="data:image/png;base64,AAAA"/></svg>';
    expect(sanitizeSvg(safe)).toContain('href="#g"');
    expect(sanitizeSvg(safe)).toContain('data:image/png;base64,AAAA');
  });

  it('blocks quote-adjacent handlers/hrefs, SMIL tags, embedded HTML tags, and deep nesting', () => {
    const buildNested = (openPre, openPost, inner, depth) =>
      `${openPre.repeat(depth)}${inner}${openPost.repeat(depth)}`;

    const nestedScript11 = `<svg>${buildNested('<scr', 'ipt>', '<script></script>', 11)}alert(1)</script></svg>`;
    const nestedFo11 = `<svg>${buildNested('<foreign', 'Object>', '<foreignObject></foreignObject>', 11)}<body>hi</body></foreignObject></svg>`;
    const nestedScript70 = `<svg>${buildNested('<scr', 'ipt>', '<script></script>', 70)}alert(1)</script></svg>`;
    const nestedFo70 = `<svg>${buildNested('<foreign', 'Object>', '<foreignObject></foreignObject>', 70)}<body>hi</body></foreignObject></svg>`;

    const payloads = [
      '<svg id="x"onload="alert(1)"><circle r="10"/></svg>',
      "<svg id='x'onload='alert(1)'><circle r='10'/></svg>",
      '<svg><a id="x"href="javascript:alert(1)"><rect width="10" height="10"/></a></svg>',
      '<svg><a href="#ok"xlink:href="javascript:alert(1)"><rect width="10" height="10"/></a></svg>',
      '<svg><a href="#safe"><animate attributeName="href" to="javascript:alert(1)"/><rect/></a></svg>',
      '<svg><a href="#safe"><set attributeName="xlink:href" to="javascript:alert(1)"/><rect/></a></svg>',
      '<svg><animateTransform attributeName="transform"/><animateMotion path="M0,0"/></svg>',
      '<svg><iframe src="javascript:alert(1)"></iframe></svg>',
      '<svg><embed src="javascript:alert(1)"/></svg>',
      '<svg><object data="javascript:alert(1)"></object></svg>',
      '<svg><a href="\t\u0001javascript:alert(1)"><rect/></a></svg>',
      nestedScript11,
      nestedFo11,
    ];

    for (const raw of payloads) {
      const clean = sanitizeSvg(raw).toLowerCase();
      expect(clean).not.toContain('<script');
      expect(clean).not.toContain('<foreignobject');
      expect(clean).not.toContain('<iframe');
      expect(clean).not.toContain('<embed');
      expect(clean).not.toContain('<object');
      expect(clean).not.toContain('<animate');
      expect(clean).not.toContain('<set');
      expect(clean).not.toMatch(/[\s/"']on[a-z]+\s*=/);
      expect(clean).not.toContain('javascript:');
    }

    // Quote-adjacent safe href stays intact while the adjacent xlink:href is stripped.
    const mixedHref = sanitizeSvg('<svg><a href="#ok"xlink:href="javascript:alert(1)"><rect/></a></svg>');
    expect(mixedHref).toContain('href="#ok"');
    expect(mixedHref).not.toContain('javascript:');

    // Pathological nesting exceeding max fixed-point passes fails closed to empty string.
    expect(sanitizeSvg(nestedScript70)).toBe('');
    expect(sanitizeSvg(nestedFo70)).toBe('');
  });
});

describe('extended secret redaction and Error preservation', () => {
  it('redacts prefixed BLOCKQUANT_*/BOT_*/RUNPOD_*/refresh_token assignments and quoted Bearer headers', () => {
    const cases = [
      ['BLOCKQUANT_API_TOKEN=supersecret_api_987654', 'supersecret_api_987654'],
      ['BLOCKQUANT_ADMIN_TOKEN=supersecret_admin_123456', 'supersecret_admin_123456'],
      ['BLOCKQUANT_SECRET_KEY=ZmFrZWZlcm5ldGtleWZvcnRlc3Rpbmc9PQ==', 'ZmFrZWZlcm5ldGtleWZvcnRlc3Rpbmc9PQ=='],
      ['BOT_TOKEN=discord_bot_secret_val', 'discord_bot_secret_val'],
      ['RUNPOD_API_KEY=rp_short_secret_123', 'rp_short_secret_123'],
      ['refresh_token=1//0gFakeRefreshTokenValue', '1//0gFakeRefreshTokenValue'],
      ['Authorization: "Bearer super_secret_bearer_token_999"', 'super_secret_bearer_token_999'],
    ];

    for (const [input, leaked] of cases) {
      for (const fn of [applyRedactionRules, redactText, sanitizeErrorText]) {
        const clean = fn(input);
        expect(clean).not.toContain(leaked);
        expect(clean).toContain('[REDACTED]');
      }
    }
  });

  it('redacts JSON-formatted secret and authorization fields without leaking plaintext', () => {
    const cases = [
      ['{"refresh_token":"1//0gFakeRefreshTokenValue","ok":true}', '1//0gFakeRefreshTokenValue'],
      ['{"api_key":"secret_api_key_value_999","ok":true}', 'secret_api_key_value_999'],
      ['{"BLOCKQUANT_API_TOKEN":"supersecret_api_987654"}', 'supersecret_api_987654'],
      ['{"password":"hunter2_super_secret"}', 'hunter2_super_secret'],
      ['{"authorization":"Basic dXNlcjpwYXNz"}', 'dXNlcjpwYXNz'],
      ['{"authorization":"raw_header_secret_999"}', 'raw_header_secret_999'],
    ];

    for (const [input, leaked] of cases) {
      for (const fn of [applyRedactionRules, redactText, sanitizeErrorText]) {
        const clean = fn(input);
        expect(clean).not.toContain(leaked);
        expect(clean).toContain('[REDACTED]');
        expect(clean.endsWith('}')).toBe(true);
      }
    }
  });

  it('preserves redacted Error properties and chained or circular cause in redactObject', () => {
    const rootCause = Object.assign(new Error('Upstream token=secret_inner_val_123'), {
      code: 'E_UPSTREAM',
    });
    const err = Object.assign(new Error('Failed with hf_1234567890abcdefghij1234', { cause: rootCause }), {
      code: 'E_CONN',
      status: 502,
    });
    const out = redactObject({ err });
    expect(out.err.name).toBe('Error');
    expect(out.err.message).toBe('Failed with [REDACTED]');
    expect(out.err.code).toBe('E_CONN');
    expect(out.err.status).toBe(502);
    expect(out.err.cause).toBeDefined();
    expect(out.err.cause.code).toBe('E_UPSTREAM');
    expect(out.err.cause.message).not.toContain('secret_inner_val_123');
    expect(out.err.cause.message).toContain('[REDACTED]');

    const cyclic = new Error('Cycle with password=cycle_secret_val');
    cyclic.cause = cyclic;
    const cyclicOut = redactObject({ err: cyclic });
    expect(cyclicOut.err.message).not.toContain('cycle_secret_val');
    expect(cyclicOut.err.cause).toBe('[Circular]');
  });
});

describe('production Dockerfile and logger read-only resilience', () => {
  it('creates and chowns /app/logs for USER node before switching user', async () => {
    const { readFileSync } = await import('fs');
    const path = await import('path');
    const dockerfile = readFileSync(path.resolve(process.cwd(), 'Dockerfile'), 'utf8');
    const mkdirIdx = dockerfile.indexOf('mkdir -p /app/logs');
    const chownIdx = dockerfile.indexOf('chown -R node:node /app');
    const userIdx = dockerfile.indexOf('USER node');
    expect(mkdirIdx).toBeGreaterThan(-1);
    expect(chownIdx).toBeGreaterThan(-1);
    expect(userIdx).toBeGreaterThan(-1);
    expect(mkdirIdx).toBeLessThan(userIdx);
    expect(chownIdx).toBeLessThan(userIdx);
  });

  it('degrades gracefully to console-only logging when BQ_LOG_DIR is unwritable', async () => {
    const { mkdtempSync, chmodSync, rmSync } = await import('fs');
    const { tmpdir } = await import('os');
    const path = await import('path');
    const { execFileSync } = await import('child_process');

    const roParent = mkdtempSync(path.join(tmpdir(), 'bq-ro-logs-'));
    chmodSync(roParent, 0o555);
    try {
      const unwritableLogs = path.join(roParent, 'logs');
      const out = execFileSync(
        process.execPath,
        [
          '--input-type=module',
          '-e',
          "const m = await import('./src/logger.js'); m.getLogger('test').info('ok'); console.log('LOGGER_OK');",
        ],
        {
          cwd: process.cwd(),
          env: {
            ...process.env,
            BQ_LOG_DIR: unwritableLogs,
            BOT_TOKEN: 'test',
            CLIENT_ID: 'test',
            GUILD_ID: 'test',
          },
          encoding: 'utf8',
        }
      );
      expect(out).toContain('LOGGER_OK');
    } finally {
      chmodSync(roParent, 0o755);
      rmSync(roParent, { recursive: true, force: true });
    }
  });
});
