import { describe, it, expect, vi } from 'vitest';

process.env.BOT_TOKEN ??= 'test';
process.env.CLIENT_ID ??= 'test';
process.env.GUILD_ID ??= 'test';

const {
  createControlPlaneClient,
  ControlPlaneError,
  closeAllStreams,
  activeStreamCount,
} = await import('../src/services/controlPlane.js');

function sseStream(chunks) {
  const enc = new TextEncoder();
  let idx = 0;
  return new ReadableStream({
    pull(controller) {
      if (idx < chunks.length) {
        controller.enqueue(enc.encode(chunks[idx++]));
      } else {
        controller.close();
      }
    },
  });
}

describe('controlPlane HTTP client', () => {
  it('sends API token on standard routes and admin token on admin routes', async () => {
    const calls = [];
    const fetchMock = vi.fn(async (url, init) => {
      calls.push({ url, init });
      return {
        ok: true,
        status: 200,
        statusText: 'OK',
        text: async () => JSON.stringify({ status: 'ok' }),
      };
    });

    const cp = createControlPlaneClient({
      baseUrl: 'http://api.local:8000/',
      apiToken: 'tok-api',
      adminToken: 'tok-admin',
      fetch: fetchMock,
    });

    await cp.getSettings();
    await cp.patchSettings({ paused: true });
    await cp.approveJob('j1', { approvedBy: 'adm', ackRunpodSpend: true });
    await cp.getHealth({ admin: false });
    await cp.getHealth({ admin: true });

    expect(calls[0].url).toBe('http://api.local:8000/api/v1/settings');
    expect(calls[0].init.headers.Authorization).toBe('Bearer tok-api');
    expect(calls[0].init.signal).toBeInstanceOf(AbortSignal);

    expect(calls[1].init.method).toBe('PATCH');
    expect(calls[1].init.headers.Authorization).toBe('Bearer tok-admin');

    expect(calls[2].url).toBe('http://api.local:8000/api/v1/jobs/j1/approve');
    expect(calls[2].init.headers.Authorization).toBe('Bearer tok-admin');
    expect(JSON.parse(calls[2].init.body)).toEqual({
      approved_by: 'adm',
      ack_runpod_spend: true,
    });

    expect(calls[3].init.headers.Authorization).toBe('Bearer tok-api');
    expect(calls[4].init.headers.Authorization).toBe('Bearer tok-admin');
  });

  it('maps HTTP 401/403/404/409/422/503 responses to structured ControlPlaneError', async () => {
    for (const [status, expectedCode] of [
      [401, 'AUTH_INVALID'],
      [403, 'AUTH_INVALID'],
      [404, 'MODEL_NOT_FOUND'],
      [409, 'QUANT_START_FAILED'],
      [422, 'QUANT_START_FAILED'],
      [503, 'QUANT_START_FAILED'],
    ]) {
      const cp = createControlPlaneClient({
        baseUrl: 'http://api.local:8000',
        apiToken: 'tok',
        fetch: async () => ({
          ok: false,
          status,
          statusText: 'Err',
          text: async () => JSON.stringify({ detail: `err-${status}` }),
        }),
      });
      await expect(cp.getJob('j1')).rejects.toMatchObject({
        name: 'ControlPlaneError',
        status,
        detail: `err-${status}`,
        code: expectedCode,
      });
    }
    expect(new ControlPlaneError(409, 'busy')).toBeInstanceOf(Error);
  });

  it('does not fall back to admin token on non-admin getHealth when API token is unset', async () => {
    const calls = [];
    const fetchMock = vi.fn(async (url, init) => {
      calls.push({ url, init });
      return {
        ok: true,
        status: 200,
        statusText: 'OK',
        text: async () => JSON.stringify({ status: 'ok' }),
      };
    });

    const cp = createControlPlaneClient({
      baseUrl: 'http://api.local:8000',
      apiToken: '',
      adminToken: 'secret-admin-only',
      fetch: fetchMock,
    });

    await cp.getHealth({ admin: false });
    await cp.getHealth({ admin: true });

    expect(calls[0].init.headers.Authorization).toBeUndefined();
    expect(calls[1].init.headers.Authorization).toBe('Bearer secret-admin-only');
  });
});

describe('controlPlane SSE subscriber', () => {
  it('parses split chunks, ignores : ping comments, reconnects with Last-Event-ID, and closes on terminal status', async () => {
    const seenHeaders = [];
    let attempt = 0;

    const fetchMock = vi.fn(async (_url, init) => {
      seenHeaders.push({ ...init.headers });
      attempt += 1;
      if (attempt === 1) {
        return {
          ok: true,
          status: 200,
          body: sseStream([
            ': ping\n\n',
            'id: 1\nevent: progress\ndata: {"id":1,"kind":"progress","stage":"quan',
            'tize","payload":{"variant":"4.0","pct":50}}\n\n',
          ]),
        };
      }
      return {
        ok: true,
        status: 200,
        body: sseStream([
          'id: 2\nevent: status\ndata: {"id":2,"kind":"status","stage":"done",\n',
          'data: "payload":{"status":"completed"}}\n\n',
        ]),
      };
    });

    const cp = createControlPlaneClient({
      baseUrl: 'http://api.local:8000',
      apiToken: 'tok-api',
      fetch: fetchMock,
    });

    const events = [];
    const sub = cp.subscribeJobEvents('job-sse-1', {
      reconnectBaseMs: 5,
      reconnectMaxMs: 10,
      onEvent: (ev) => events.push(ev),
    });
    await sub.done;

    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(seenHeaders[0]['Last-Event-ID']).toBeUndefined();
    expect(seenHeaders[1]['Last-Event-ID']).toBe('1');
    expect(events).toHaveLength(2);
    expect(events[0]).toMatchObject({ id: 1, kind: 'progress', stage: 'quantize' });
    expect(events[1]).toMatchObject({ id: 2, kind: 'status', payload: { status: 'completed' } });
    expect(activeStreamCount()).toBe(0);
  });

  it('aborts active SSE streams on closeAllStreams()', async () => {
    const fetchMock = vi.fn(
      (_url, init) =>
        new Promise((_resolve, reject) => {
          init.signal.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')));
        })
    );

    const cp = createControlPlaneClient({
      baseUrl: 'http://api.local:8000',
      apiToken: 'tok-api',
      fetch: fetchMock,
    });

    const sub = cp.subscribeJobEvents('job-open', { reconnectBaseMs: 5 });
    expect(activeStreamCount()).toBe(1);
    closeAllStreams();
    await sub.done;
    expect(activeStreamCount()).toBe(0);
  });

  it('discards incomplete trailing SSE frames at EOF and replays from the last complete event ID', async () => {
    const seenHeaders = [];
    let attempt = 0;

    const fetchMock = vi.fn(async (_url, init) => {
      seenHeaders.push({ ...init.headers });
      attempt += 1;
      if (attempt === 1) {
        return {
          ok: true,
          status: 200,
          body: sseStream([
            'id: 1\nevent: progress\ndata: {"id":1,"kind":"progress","stage":"download","payload":{"pct":25}}\n\n',
            'id: 2\nevent: progress\ndata: {"id":2,"kind":"progress","stage":"quant',
          ]),
        };
      }
      return {
        ok: true,
        status: 200,
        body: sseStream([
          'id: 2\nevent: progress\ndata: {"id":2,"kind":"progress","stage":"quantize","payload":{"pct":50}}\n\n',
          'id: 3\nevent: status\ndata: {"id":3,"kind":"status","stage":"done","payload":{"status":"completed"}}\n\n',
        ]),
      };
    });

    const cp = createControlPlaneClient({
      baseUrl: 'http://api.local:8000',
      apiToken: 'tok-api',
      fetch: fetchMock,
    });

    const events = [];
    const sub = cp.subscribeJobEvents('job-eof-1', {
      reconnectBaseMs: 5,
      reconnectMaxMs: 10,
      onEvent: (ev) => events.push(ev),
    });
    await sub.done;

    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(seenHeaders[0]['Last-Event-ID']).toBeUndefined();
    expect(seenHeaders[1]['Last-Event-ID']).toBe('1');
    expect(events).toHaveLength(3);
    expect(events.every((e) => e.raw === undefined)).toBe(true);
    expect(events.map((e) => e.id)).toEqual([1, 2, 3]);
    expect(events[1]).toMatchObject({ id: 2, stage: 'quantize' });
    expect(events[2]).toMatchObject({ id: 3, payload: { status: 'completed' } });
    expect(activeStreamCount()).toBe(0);
  });
});
