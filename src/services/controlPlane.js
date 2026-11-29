import config from '../config.js';
import { AppError } from '../errors/taxonomy.js';
import { getLogger } from '../logger.js';
import { STOPPABLE_STATUS_QUERY } from '../utils/jobStatus.js';

const log = getLogger('control-plane');

export const TERMINAL_STATUSES = Object.freeze([
  'completed',
  'failed',
  'stopped',
  'rejected',
  'cancelled',
]);

export const JOB_STATUS = Object.freeze({
  pending_approval: 'pending_approval',
  queued: 'queued',
  running: 'running',
  interrupted: 'interrupted',
  completed: 'completed',
  failed: 'failed',
  rejected: 'rejected',
  cancelled: 'cancelled',
  stopped: 'stopped',
});

export { STOPPABLE_STATUS_QUERY };

export class ControlPlaneError extends AppError {
  constructor(status, detail, { code, retryable = false, cause } = {}) {
    const mappedCode = code || mapStatusToCode(status);
    const msg = detail ? `Control plane HTTP ${status}: ${detail}` : `Control plane HTTP ${status}`;
    super(mappedCode, msg, {
      cause,
      retryable,
      publicMessage: detail || null,
    });
    this.name = 'ControlPlaneError';
    this.status = status;
    this.detail = detail || '';
  }
}

function mapStatusToCode(status) {
  if (status === 401 || status === 403) return 'AUTH_INVALID';
  if (status === 404) return 'MODEL_NOT_FOUND';
  if (status === 408 || status === 504) return 'TIMEOUT';
  if (status === 409 || status === 422 || status === 503) return 'QUANT_START_FAILED';
  return 'INTERNAL';
}

function buildQuery(params = {}) {
  const qs = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v === undefined || v === null || v === '') continue;
    qs.set(k, String(v));
  }
  const str = qs.toString();
  return str ? `?${str}` : '';
}

function combineSignals(timeoutMs, callerSignal) {
  const signals = [];
  if (timeoutMs > 0) signals.push(AbortSignal.timeout(timeoutMs));
  if (callerSignal) signals.push(callerSignal);
  if (!signals.length) return undefined;
  return signals.length === 1 ? signals[0] : AbortSignal.any(signals);
}

function parseErrorDetail(body, fallback) {
  if (body && typeof body === 'object') {
    if (typeof body.detail === 'string') return body.detail;
    if (Array.isArray(body.detail)) {
      return body.detail.map((d) => d?.msg || JSON.stringify(d)).join('; ');
    }
    if (typeof body.error === 'string') return body.error;
  }
  if (typeof body === 'string' && body.trim()) return body.trim().slice(0, 300);
  return fallback;
}

const activeStreams = new Set();

export function closeAllStreams() {
  for (const stream of [...activeStreams]) {
    try {
      stream.close();
    } catch {
      /* already closed */
    }
  }
  activeStreams.clear();
}

export function activeStreamCount() {
  return activeStreams.size;
}

/**
 * Create a thin HTTP + SSE client targeting the FastAPI control plane.
 */
export function createControlPlaneClient(opts = {}) {
  const fetchImpl = opts.fetch || globalThis.fetch;
  const getBaseUrl = () => (opts.baseUrl ?? config.BLOCKQUANT_API_URL).replace(/\/+$/, '');
  const getApiToken = () => opts.apiToken ?? config.BLOCKQUANT_API_TOKEN;
  const getAdminToken = () => opts.adminToken ?? config.BLOCKQUANT_ADMIN_TOKEN;
  const getTimeoutMs = () => opts.timeoutMs ?? config.BLOCKQUANT_API_TIMEOUT_MS ?? 30_000;

  function authHeaders({ admin = false, optional = false } = {}) {
    const token = admin ? getAdminToken() : optional ? getApiToken() : (getApiToken() || getAdminToken());
    if (!token) {
      if (optional) return {};
      throw new AppError(
        'AUTH_INVALID',
        admin
          ? 'Missing BLOCKQUANT_ADMIN_TOKEN for admin control plane request'
          : 'Missing BLOCKQUANT_API_TOKEN for control plane request',
        { publicMessage: 'Control plane API token is not configured on the bot.' }
      );
    }
    return { Authorization: `Bearer ${token}` };
  }

  async function request(method, path, { body, admin = false, optionalAuth = false, timeoutMs, signal } = {}) {
    const url = `${getBaseUrl()}${path}`;
    const headers = {
      Accept: 'application/json',
      ...authHeaders({ admin, optional: optionalAuth }),
    };
    const init = {
      method,
      headers,
      signal: combineSignals(timeoutMs ?? getTimeoutMs(), signal),
    };
    if (body !== undefined) {
      headers['Content-Type'] = 'application/json';
      init.body = JSON.stringify(body);
    }

    let resp;
    try {
      resp = await fetchImpl(url, init);
    } catch (err) {
      if (err?.name === 'TimeoutError' || err?.name === 'AbortError') {
        throw new AppError('TIMEOUT', `Control plane request timed out (${method} ${path})`, {
          cause: err,
          retryable: true,
        });
      }
      throw new AppError('INTERNAL', `Control plane unreachable (${method} ${path}): ${err.message}`, {
        cause: err,
        retryable: true,
        publicMessage: 'Could not reach the BlockQuant control plane API.',
      });
    }

    const text = await resp.text();
    let parsed = null;
    if (text) {
      try {
        parsed = JSON.parse(text);
      } catch {
        parsed = text;
      }
    }

    if (!resp.ok) {
      const detail = parseErrorDetail(parsed, resp.statusText || `HTTP ${resp.status}`);
      throw new ControlPlaneError(resp.status, detail, {
        retryable: resp.status >= 500 || resp.status === 429,
      });
    }
    return parsed;
  }

  function subscribeJobEvents(
    jobId,
    {
      path = `/api/v1/jobs/${encodeURIComponent(jobId)}/events`,
      afterId = 0,
      signal,
      onEvent,
      onError,
      onClose,
      reconnectBaseMs = 1500,
      reconnectMaxMs = 30_000,
    } = {}
  ) {
    const ac = new AbortController();
    let closed = false;
    let lastEventId = Number(afterId) || 0;
    let attempt = 0;

    const close = () => {
      if (closed) return;
      closed = true;
      ac.abort();
      activeStreams.delete(handle);
    };

    const onExternalAbort = () => close();
    if (signal) {
      if (signal.aborted) {
        closed = true;
      } else {
        signal.addEventListener('abort', onExternalAbort, { once: true });
      }
    }

    const sleepBackoff = (ms) =>
      new Promise((resolve) => {
        if (closed) return resolve();
        const t = setTimeout(resolve, ms);
        const abortNow = () => {
          clearTimeout(t);
          resolve();
        };
        ac.signal.addEventListener('abort', abortNow, { once: true });
      });

    const run = async () => {
      try {
        while (!closed) {
          let terminalSeen = false;
          const headers = {
            Accept: 'text/event-stream',
            ...authHeaders({ admin: false }),
          };
          if (lastEventId > 0) {
            headers['Last-Event-ID'] = String(lastEventId);
          }

          let resp;
          try {
            resp = await fetchImpl(`${getBaseUrl()}${path}`, {
              method: 'GET',
              headers,
              signal: ac.signal,
            });
          } catch (err) {
            if (closed || ac.signal.aborted) break;
            onError?.(err);
            const delay = Math.min(reconnectMaxMs, reconnectBaseMs * 2 ** attempt);
            attempt += 1;
            await sleepBackoff(delay);
            continue;
          }

          if (!resp.ok) {
            const text = await resp.text().catch(() => '');
            let parsed = text;
            try {
              parsed = JSON.parse(text);
            } catch {
              /* plain text */
            }
            const err = new ControlPlaneError(resp.status, parseErrorDetail(parsed, resp.statusText));
            onError?.(err);
            if ([401, 403, 404].includes(resp.status)) break;
            const delay = Math.min(reconnectMaxMs, reconnectBaseMs * 2 ** attempt);
            attempt += 1;
            await sleepBackoff(delay);
            continue;
          }

          attempt = 0;
          const body = resp.body;
          if (!body || typeof body.getReader !== 'function') {
            break;
          }

          const reader = body.getReader();
          const decoder = new TextDecoder();
          let buf = '';

          const dispatchFrame = async (rawFrame) => {
            if (!rawFrame.trim()) return;
            let id = null;
            let eventType = 'message';
            const dataLines = [];
            for (const line of rawFrame.split(/\r?\n/)) {
              if (!line || line.startsWith(':')) continue;
              const idx = line.indexOf(':');
              const field = idx === -1 ? line : line.slice(0, idx);
              let value = idx === -1 ? '' : line.slice(idx + 1);
              if (value.startsWith(' ')) value = value.slice(1);
              if (field === 'id') id = value;
              else if (field === 'event') eventType = value;
              else if (field === 'data') dataLines.push(value);
            }
            if (!dataLines.length) return;
            const rawData = dataLines.join('\n');
            let data;
            try {
              data = JSON.parse(rawData);
            } catch {
              data = { raw: rawData };
            }
            const numId = id != null ? Number(id) : Number(data?.id);
            if (Number.isFinite(numId) && numId > lastEventId) {
              lastEventId = numId;
            }
            const ev =
              data && typeof data === 'object'
                ? { ...data, event: eventType, id: Number.isFinite(numId) ? numId : data.id }
                : { event: eventType, data };
            await onEvent?.(ev);
            const statusVal = ev?.payload?.status ?? ev?.status;
            if (
              (ev.kind === 'status' || eventType === 'status') &&
              TERMINAL_STATUSES.includes(statusVal)
            ) {
              terminalSeen = true;
            }
          };

          try {
            while (!closed) {
              const { value, done } = await reader.read();
              if (done) break;
              buf += decoder.decode(value, { stream: true });
              const frames = buf.split(/\r?\n\r?\n/);
              buf = frames.pop() ?? '';
              for (const frame of frames) {
                await dispatchFrame(frame);
                if (terminalSeen || closed) break;
              }
              if (terminalSeen || closed) break;
            }
          } catch (err) {
            if (!closed && !ac.signal.aborted) {
              onError?.(err);
            }
          } finally {
            reader.cancel().catch(() => {});
          }

          if (terminalSeen || closed) break;
          const delay = Math.min(reconnectMaxMs, reconnectBaseMs * 2 ** attempt);
          attempt += 1;
          await sleepBackoff(delay);
        }
      } finally {
        if (signal) signal.removeEventListener('abort', onExternalAbort);
        activeStreams.delete(handle);
        closed = true;
        try {
          onClose?.({ lastEventId });
        } catch (err) {
          log.debug(`SSE onClose callback failed: ${err.message}`);
        }
      }
    };

    const handle = { close, done: null };
    if (!closed) activeStreams.add(handle);
    handle.done = run();
    return handle;
  }

  return {
    getHealth: ({ admin = false } = {}) =>
      request('GET', '/api/v1/health', { admin, optionalAuth: !admin }),
    getSettings: () => request('GET', '/api/v1/settings'),
    patchSettings: (patch) => request('PATCH', '/api/v1/settings', { body: patch, admin: true }),
    preflight: (body) => request('POST', '/api/v1/preflight', { body }),
    quote: (body) => request('POST', '/api/v1/quote', { body }),
    createJob: (body) => request('POST', '/api/v1/jobs', { body }),
    listJobs: (params = {}) => request('GET', `/api/v1/jobs${buildQuery(params)}`),
    getJob: (jobId) => request('GET', `/api/v1/jobs/${encodeURIComponent(jobId)}`),
    patchJobMetadata: (jobId, patch) =>
      request('PATCH', `/api/v1/jobs/${encodeURIComponent(jobId)}/metadata`, { body: patch }),
    approveJob: (jobId, { approvedBy = '', ackRunpodSpend = false } = {}) =>
      request('POST', `/api/v1/jobs/${encodeURIComponent(jobId)}/approve`, {
        body: { approved_by: approvedBy, ack_runpod_spend: !!ackRunpodSpend },
        admin: true,
      }),
    denyJob: (jobId, { rejectedBy = '', reason = '' } = {}) =>
      request('POST', `/api/v1/jobs/${encodeURIComponent(jobId)}/deny`, {
        body: { rejected_by: rejectedBy, reason },
        admin: true,
      }),
    cancelJob: (jobId, { cancelledBy = '', reason = '' } = {}) =>
      request('POST', `/api/v1/jobs/${encodeURIComponent(jobId)}/cancel`, {
        body: { cancelled_by: cancelledBy, reason },
      }),
    stopJob: (jobId, { stoppedBy = '', reason = '' } = {}) =>
      request('POST', `/api/v1/jobs/${encodeURIComponent(jobId)}/stop`, {
        body: { stopped_by: stoppedBy, reason },
      }),
    retryJob: (jobId, { requesterId = '', requesterName = '' } = {}) =>
      request('POST', `/api/v1/jobs/${encodeURIComponent(jobId)}/retry`, {
        body: { requester_id: requesterId, requester_name: requesterName },
      }),
    listColabAccounts: () => request('GET', '/api/v1/colab/accounts', { admin: true }),
    preflightCatbench: (body) => request('POST', '/api/v1/catbench/preflight', { body }),
    createCatbenchJob: (body) => request('POST', '/api/v1/catbench', { body }),
    getCatbenchJob: (jobId) => request('GET', `/api/v1/catbench/${encodeURIComponent(jobId)}`),
    stopCatbenchJob: (jobId, { stoppedBy = '', reason = '' } = {}) =>
      request('POST', `/api/v1/catbench/${encodeURIComponent(jobId)}/stop`, {
        body: { stopped_by: stoppedBy, reason },
      }),
    storeCatbenchResult: (jobId, body) =>
      request('POST', `/api/v1/catbench/${encodeURIComponent(jobId)}/store`, { body }),
    subscribeJobEvents,
    streamCatbenchEvents: (jobId, streamOpts = {}) =>
      subscribeJobEvents(jobId, {
        ...streamOpts,
        path: `/api/v1/catbench/${encodeURIComponent(jobId)}/events`,
      }),
  };
}

const defaultClient = createControlPlaneClient();

export const getHealth = (opts) => defaultClient.getHealth(opts);
export const getSettings = () => defaultClient.getSettings();
export const patchSettings = (patch) => defaultClient.patchSettings(patch);
export const preflight = (body) => defaultClient.preflight(body);
export const quote = (body) => defaultClient.quote(body);
export const createJob = (body) => defaultClient.createJob(body);
export const listJobs = (params) => defaultClient.listJobs(params);
export const getJob = (jobId) => defaultClient.getJob(jobId);
export const patchJobMetadata = (jobId, patch) => defaultClient.patchJobMetadata(jobId, patch);
export const approveJob = (jobId, opts) => defaultClient.approveJob(jobId, opts);
export const denyJob = (jobId, opts) => defaultClient.denyJob(jobId, opts);
export const cancelJob = (jobId, opts) => defaultClient.cancelJob(jobId, opts);
export const stopJob = (jobId, opts) => defaultClient.stopJob(jobId, opts);
export const retryJob = (jobId, opts) => defaultClient.retryJob(jobId, opts);
export const listColabAccounts = () => defaultClient.listColabAccounts();
export const preflightCatbench = (body) => defaultClient.preflightCatbench(body);
export const createCatbenchJob = (body) => defaultClient.createCatbenchJob(body);
export const getCatbenchJob = (jobId) => defaultClient.getCatbenchJob(jobId);
export const stopCatbenchJob = (jobId, opts) => defaultClient.stopCatbenchJob(jobId, opts);
export const storeCatbenchResult = (jobId, body) => defaultClient.storeCatbenchResult(jobId, body);
export const subscribeJobEvents = (jobId, opts) => defaultClient.subscribeJobEvents(jobId, opts);
export const streamCatbenchEvents = (jobId, opts) => defaultClient.streamCatbenchEvents(jobId, opts);

export default defaultClient;
