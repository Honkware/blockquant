import winston from 'winston';
import path from 'path';
import { accessSync, constants as fsConstants, mkdirSync } from 'fs';
import config from './config.js';
import { applyRedactionRules } from './utils/redact.js';

const logsDir = process.env.BQ_LOG_DIR
  ? path.resolve(process.env.BQ_LOG_DIR)
  : path.join(config.ROOT_DIR, 'logs');

const fmt = winston.format;

export function redactText(value) {
  if (!config.LOG_REDACTION_ENABLED || typeof value !== 'string') return value;
  return applyRedactionRules(value);
}

export function redactObject(input, seen = new WeakSet()) {
  if (input == null) return input;
  if (typeof input === 'string') return redactText(input);
  if (typeof input !== 'object') return input;
  if (seen.has(input)) return '[Circular]';
  seen.add(input);

  if (input instanceof Error) {
    const errOut = {
      name: input.name,
      message: redactText(String(input.message ?? '')),
    };
    if (input.code != null) errOut.code = input.code;
    if (input.status != null) errOut.status = input.status;
    if (input.cause !== undefined) {
      errOut.cause = redactObject(input.cause, seen);
    }
    if (config.LOG_INCLUDE_STACKS && input.stack) {
      errOut.stack = redactText(String(input.stack));
    }
    return errOut;
  }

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

const transports = [
  new winston.transports.Console({
    format: fmt.combine(fmt.colorize(), fmt.timestamp({ format: 'HH:mm:ss' }), consoleFormat),
  }),
];

try {
  mkdirSync(logsDir, { recursive: true });
  accessSync(logsDir, fsConstants.W_OK);
  transports.unshift(
    new winston.transports.File({ filename: path.join(logsDir, 'error.log'), level: 'error' }),
    new winston.transports.File({ filename: path.join(logsDir, 'combined.log') })
  );
} catch {
  // Degrade cleanly to console-only logging if the log directory is read-only.
}

const logger = winston.createLogger({
  level: config.LOG_LEVEL,
  format: fmt.combine(
    fmt.timestamp({ format: 'HH:mm:ss' }),
    fmt.errors({ stack: true }),
    redactFormat(),
    fmt.json()
  ),
  transports,
});

/** Create a child logger tagged with a module name. */
export function getLogger(moduleName) {
  return logger.child({ module: moduleName });
}

export default logger;
