import { spawn } from 'child_process';
import path from 'path';
import config from '../config.js';
import { getLogger } from '../logger.js';
import { AppError, toAppError } from '../errors/taxonomy.js';

const log = getLogger('huggingface');

// Helpers

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function resolvePythonLaunch(args) {
  if (config.PYTHON_BIN) {
    return { cmd: config.PYTHON_BIN, cmdArgs: args };
  }
  const isWindows = process.platform === 'win32';
  if (isWindows) return { cmd: 'py', cmdArgs: ['-3', ...args] };
  return { cmd: 'python3', cmdArgs: args };
}

function retryDelay(attempt) {
  const exp = Math.min(config.HF_RETRY_MAX_DELAY_MS, config.HF_RETRY_BASE_DELAY_MS * 2 ** attempt);
  const jitter = Math.floor((exp * config.HF_RETRY_JITTER_PCT) / 100);
  return exp + Math.floor(Math.random() * (jitter + 1));
}

function isRetryable(message) {
  return /(timed out|timeout|temporarily unavailable|ECONNRESET|ENOTFOUND|HTTP 5\d\d|429)/i.test(
    message
  );
}

/** Prefer script JSON errors on stdout; stderr often only has HF UserWarning noise. */
function formatPythonExitError(code, stdout, stderr) {
  const out = String(stdout ?? '');
  const err = String(stderr ?? '');
  const lines = out.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  for (let i = lines.length - 1; i >= 0; i--) {
    try {
      const o = JSON.parse(lines[i]);
      if (o && typeof o.error === 'string' && o.error.length) {
        return `Python exited ${code}: ${o.error}`;
      }
    } catch {
      /* not JSON */
    }
  }
  const stderrTail = err.trim().slice(-1200);
  const stdoutTail = out.trim().slice(-1200);
  const stderrLooksLikeOnlyHfWarnings =
    /UserWarning|HF_HUB_DISABLE_EXPERIMENTAL|experimental/i.test(stderrTail) &&
    !/Traceback|Error:|Exception/i.test(stderrTail);
  if (stderrLooksLikeOnlyHfWarnings && stdoutTail) {
    return `Python exited ${code}: ${stdoutTail}`;
  }
  const detail = stderrTail || stdoutTail || 'No error output from Python process';
  return `Python exited ${code}: ${detail}`;
}

async function runPythonOnce(args, { onStdout, onStderr, timeoutMs, env = {} } = {}) {
  return new Promise((resolve, reject) => {
    let stdout = '';
    let stderr = '';
    const { cmd, cmdArgs } = resolvePythonLaunch(args);

    const proc = spawn(cmd, cmdArgs, {
      env: { ...process.env, ...env },
    });
    let timeout;
    if (timeoutMs > 0) {
      timeout = setTimeout(() => {
        proc.kill('SIGTERM');
        setTimeout(() => proc.kill('SIGKILL'), config.PROCESS_KILL_GRACE_MS);
      }, timeoutMs);
    }

    proc.stdout.on('data', (chunk) => {
      const text = chunk.toString();
      stdout += text;
      onStdout?.(text);
    });
    proc.stderr.on('data', (chunk) => {
      const text = chunk.toString();
      stderr += text;
      onStderr?.(text);
    });
    proc.on('error', (err) => {
      if (timeout) clearTimeout(timeout);
      reject(err);
    });
    proc.on('close', (code) => {
      if (timeout) clearTimeout(timeout);
      if (code === 0) return resolve(stdout);
      reject(new Error(formatPythonExitError(code, stdout, stderr)));
    });
  });
}

async function runPython(args, options = {}) {
  const attempts = Math.max(1, options.attempts ?? 1);
  let lastError;

  for (let attempt = 0; attempt < attempts; attempt++) {
    try {
      return await runPythonOnce(args, options);
    } catch (err) {
      lastError = err;
      const retryable = options.retryable !== false && isRetryable(err.message ?? '');
      if (!retryable || attempt === attempts - 1) break;
      const waitMs = retryDelay(attempt);
      log.warn(`Retrying Python step after error (${attempt + 1}/${attempts})`, {
        error: err.message,
        waitMs,
      });
      await sleep(waitMs);
    }
  }
  throw lastError;
}

// ── Pre-flight Checks ───────────────────────────────────────────────────────

/**
 * Validate the HF token has write access and (optionally) check a model exists.
 * Returns { username, modelExists, modelId }.
 */
export async function preflight(modelUrl) {
  const scriptPath = path.join(config.ROOT_DIR, 'scripts', 'preflight.py');
  const args = [scriptPath];

  if (modelUrl) {
    const modelId = parseModelId(modelUrl);
    args.push('--model', modelId);
  }

  const raw = await runPython(args, {
    timeoutMs: config.HF_PREFLIGHT_TIMEOUT_MS,
    attempts: 1,
    retryable: false,
    env: { HF_TOKEN: config.HF_TOKEN, HF_HUB_ENABLE_HF_TRANSFER: '1' },
  });
  try {
    const result = JSON.parse(raw.trim().split('\n').pop());
    if (result.archSupported === false) {
      throw new AppError('ARCH_UNSUPPORTED', result.error || 'Unsupported architecture', {
        publicMessage: result.error,
      });
    }
    if (result.accessDenied) {
      throw new AppError('ACCESS_DENIED', result.error || 'No access to model', {
        publicMessage: result.error,
      });
    }
    if (result.error) throw new AppError('AUTH_INVALID', result.error);
    return result;
  } catch (err) {
    if (err instanceof AppError) throw err;
    throw toAppError(new Error(`Preflight check failed: ${raw.slice(-300)}`), 'AUTH_INVALID');
  }
}

/**
 * An existing quant of `modelName` at >= `minBpw`, to generate a calibration
 * trace from, or null when there is none.
 *
 * Highest bitrate first: the trace is the model talking to itself, so the least
 * damaged quant available is the one to sample from. Only plain quants are
 * considered -- an SC quant was itself built from a trace, and calibrating on
 * that compounds whatever the first one got wrong.
 */
export async function findDonorQuant(modelName, minBpw) {
  const scriptPath = path.join(config.ROOT_DIR, 'scripts', 'find_donor.py');
  const raw = await runPython(
    [scriptPath, '--base', modelName, '--min-bpw', String(minBpw), '--org', config.HF_ORG || ''],
    {
      timeoutMs: config.HF_PREFLIGHT_TIMEOUT_MS,
      attempts: 1,
      retryable: false,
      env: { HF_TOKEN: config.HF_TOKEN },
    }
  );
  const line = raw.trim().split('\n').filter(Boolean).pop() ?? '{}';
  const result = JSON.parse(line);
  if (result.error) throw new AppError('HF_UPLOAD_FAILED', result.error);
  return result.donor || null;
}

export async function inspectUploadRepo(repoName, expected = {}) {
  const scriptPath = path.join(config.ROOT_DIR, 'scripts', 'check_repo.py');
  const owner = config.HF_ORG || '';
  const args = [
    scriptPath,
    repoName,
    '--org',
    owner,
    '--source_model',
    expected.sourceModel ?? '',
    '--bpw',
    expected.bpw != null ? String(expected.bpw) : '',
    '--quant_options_json',
    JSON.stringify(expected.quantOptions ?? {}),
  ];
  if (expected.hasVision) args.push('--has-vision');
  if (expected.revision) {
    args.push('--revision', String(expected.revision));
  }

  const raw = await runPython(args, {
    timeoutMs: config.HF_PREFLIGHT_TIMEOUT_MS,
    attempts: 1,
    retryable: false,
    env: { HF_TOKEN: config.HF_TOKEN },
  });
  const lines = raw.trim().split('\n').filter(Boolean);
  const last = lines[lines.length - 1] ?? '{}';
  try {
    const result = JSON.parse(last);
    if (result.error) throw new AppError('HF_UPLOAD_FAILED', result.error);
    return result;
  } catch (err) {
    if (err instanceof AppError) throw err;
    throw toAppError(new Error(`Repo inspection failed: ${raw.slice(-500)}`), 'HF_UPLOAD_FAILED');
  }
}

// ── Utilities ───────────────────────────────────────────────────────────────

/** Extract "org/model" from various URL formats. */
/**
 * `{ modelId, revision }` for an input that may name a branch.
 *
 * A HuggingFace URL points at a branch as `/tree/<rev>` or `/blob/<rev>/...`,
 * and pasting one is how anybody actually refers to a repo that keeps one
 * quant per branch. `org/model@rev` is accepted too, since that is how the
 * hub's own tooling spells it. Revision is '' when none was named.
 */
export function parseModelRef(input) {
  const raw = String(input).trim();
  const at = /^([\w.-]+\/[\w.-]+)@(.+)$/.exec(raw);
  if (at) return { modelId: at[1], revision: at[2].trim() };

  let revision = '';
  try {
    const parts = new URL(raw).pathname.split('/').filter(Boolean);
    const i = parts.findIndex((p) => p === 'tree' || p === 'blob');
    if (i > 1 && parts[i + 1]) revision = decodeURIComponent(parts[i + 1]);
  } catch {
    /* not a URL */
  }
  return { modelId: parseModelId(raw), revision };
}

export function parseModelId(input) {
  // Already in org/model format
  if (/^[\w.-]+\/[\w.-]+$/.test(input)) return input;

  try {
    const url = new URL(input);
    const parts = url.pathname.split('/').filter(Boolean);
    if (parts.length >= 2) return `${parts[0]}/${parts[1]}`;
  } catch {
    /* not a URL */
  }

  throw new Error(`Cannot parse model ID from: ${input}`);
}
