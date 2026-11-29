import winston from 'winston';
import path from 'path';
import { mkdirSync } from 'fs';
import config from './config.js';

const logsDir = path.join(config.ROOT_DIR, 'logs');
mkdirSync(logsDir, { recursive: true });

const fmt = winston.format;
const redactionRules = [
  [/\bhf_[A-Za-z0-9]{20,}/g, '[REDACTED]'],
  [/\brpa_[A-Za-z0-9_-]{16,}/g, '[REDACTED]'],
  [/\b(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})/g, '[REDACTED]'],
  [/\bsk-[A-Za-z0-9_-]{16,}/g, '[REDACTED]'],
  [/[MN][A-Za-z\d_-]{20,}\.[A-Za-z\d_-]{6,}\.[A-Za-z\d_-]{20,}/g, '[REDACTED]'],
  [/\b(authorization)\s*[:=]\s*(?:Bearer\s+)?[^\s,]+/gi, '$1=[REDACTED]'],
  [/\bBearer\s+[A-Za-z0-9._~+/-]+=*/gi, 'Bearer [REDACTED]'],
  [/\b(token|password|secret|api[_-]?key)\s*[:=]\s*[^\s,]+/gi, '$1=[REDACTED]'],
];

export function redactText(value) {
  if (!config.LOG_REDACTION_ENABLED || typeof value !== 'string') return value;
  let out = value;
  for (const [pattern, replacement] of redactionRules) {
    out = out.replace(pattern, replacement);
  }
  return out;
}

export function redactObject(input, seen = new WeakSet()) {
  if (input == null) return input;
  if (typeof input === 'string') return redactText(input);
  if (typeof input !== 'object') return input;
  if (seen.has(input)) return '[Circular]';
  seen.add(input);

  if (Array.isArray(input)) return input.map((v) => redactObject(v, seen));

  const out = {};
  for (const [k, v] of Object.entries(input)) {
    if (/(token|authorization|password|secret|api[_-]?key)/i.test(k)) {
      out[k] = '[REDACTED]';
      continue;
    }
    out[k] = redactObject(v, seen);
  }
  return out;
}

const redactFormat = fmt((info) => {
  for (const [k, v] of Object.entries(info)) {
    if (/(token|authorization|password|secret|api[_-]?key)/i.test(k)) {
      info[k] = '[REDACTED]';
      continue;
    }
    if (typeof v === 'string') {
      info[k] = redactText(v);
    } else if (v && typeof v === 'object') {
      info[k] = redactObject(v);
    }
  }
  if (!config.LOG_INCLUDE_STACKS) {
    delete info.stack;
  } else if (typeof info.stack === 'string') {
    info.stack = redactText(info.stack);
  }
  return info;
});

const consoleFormat = fmt.printf(({ timestamp, level, module, message, stack, ...rest }) => {
  const tag = module ? `[${module}]` : '';
  const metaKeys = Object.keys(rest);
  let metaStr = '';
  if (metaKeys.length > 0) {
    try {
      metaStr = ` ${JSON.stringify(redactObject(rest))}`;
    } catch {
      metaStr = ' [unserializable metadata]';
    }
  }
  const stackStr = config.LOG_INCLUDE_STACKS && stack ? `\n${redactText(String(stack))}` : '';
  return `${timestamp} ${level} ${tag} ${redactText(String(message ?? ''))}${metaStr}${stackStr}`;
});

const logger = winston.createLogger({
  level: config.LOG_LEVEL,
  format: fmt.combine(
    fmt.timestamp({ format: 'HH:mm:ss' }),
    fmt.errors({ stack: true }),
    redactFormat(),
    fmt.json()
  ),
  transports: [
    new winston.transports.File({ filename: path.join(logsDir, 'error.log'), level: 'error' }),
    new winston.transports.File({ filename: path.join(logsDir, 'combined.log') }),
    new winston.transports.Console({
      format: fmt.combine(fmt.colorize(), fmt.timestamp({ format: 'HH:mm:ss' }), consoleFormat),
    }),
  ],
});

/** Create a child logger tagged with a module name. */
export function getLogger(moduleName) {
  return logger.child({ module: moduleName });
}

export default logger;
