import dotenv from 'dotenv';
import path from 'path';
import { fileURLToPath } from 'url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, '..');
const envFilePath = path.join(root, '.env');

// Always load repo .env (not cwd) so settings match regardless of working directory.
dotenv.config({ path: envFilePath });

function intEnv(key, fallback) {
  const raw = process.env[key];
  if (!raw) return fallback;
  const n = parseInt(raw, 10);
  return Number.isFinite(n) ? n : fallback;
}

function boolEnv(key, fallback) {
  const raw = process.env[key];
  if (raw == null || raw === '') return fallback;
  return ['1', 'true', 'yes', 'on'].includes(raw.toLowerCase());
}

const CODEBOOKS = Object.freeze(['auto', 'mcg', 'mul1', '3inst']);

function required(key) {
  const val = process.env[key];
  if (!val) {
    console.error(`[FATAL] Missing required env var: ${key}`);
    console.error('Copy .env.example to .env and fill in the values.');
    process.exit(1);
  }
  return val;
}

const apiUrl = (process.env.BLOCKQUANT_API_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '');

const config = Object.freeze({
  // Discord
  BOT_TOKEN: required('BOT_TOKEN'),
  CLIENT_ID: required('CLIENT_ID'),
  GUILD_ID: required('GUILD_ID'),

  // FastAPI control plane
  BLOCKQUANT_API_URL: apiUrl,
  BLOCKQUANT_API_TOKEN: process.env.BLOCKQUANT_API_TOKEN || '',
  BLOCKQUANT_ADMIN_TOKEN: process.env.BLOCKQUANT_ADMIN_TOKEN || '',
  BLOCKQUANT_API_TIMEOUT_MS: intEnv('BLOCKQUANT_API_TIMEOUT_MS', 30_000),

  // HuggingFace (optional on the thin bot; used for public /quants ledger lookups)
  HF_TOKEN: process.env.HF_TOKEN || '',
  HF_ORG: process.env.HF_ORG || '',
  LEDGER_ORGS: (process.env.BLOCKQUANT_LEDGER_ORGS || process.env.HF_ORG || '')
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean),

  // Access
  ADMIN_IDS: (process.env.ADMIN_IDS || '')
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean),

  // CatBench (/catbench)
  CATBENCH_MAX_GB: intEnv('CATBENCH_MAX_GB', 64),
  CATBENCH_COOLDOWN_MS: intEnv('CATBENCH_COOLDOWN_MS', 30 * 60 * 1000),
  CATBENCH_DATASET: process.env.CATBENCH_DATASET || '',

  // Contributing runs back to Katehuuh's gallery
  GITHUB_TOKEN: process.env.GITHUB_TOKEN || '',
  CATBENCH_UPSTREAM: process.env.CATBENCH_UPSTREAM || 'Katehuuh/Katehuuh.github.io',
  CATBENCH_FORK: process.env.CATBENCH_FORK || '',
  CATBENCH_BRANCH: process.env.CATBENCH_BRANCH || 'catbench',
  CATBENCH_ASSET_DIR: process.env.CATBENCH_ASSET_DIR || 'demos/CatBench/assets',

  ROOT_DIR: root,

  // Runtime and logging
  LOG_LEVEL: process.env.NODE_ENV === 'production' ? 'info' : 'debug',
  SHUTDOWN_TIMEOUT_MS: intEnv('SHUTDOWN_TIMEOUT_MS', 60_000),
  LOG_REDACTION_ENABLED: boolEnv('LOG_REDACTION_ENABLED', true),
  LOG_INCLUDE_STACKS: boolEnv('LOG_INCLUDE_STACKS', process.env.NODE_ENV !== 'production'),
  PUBLIC_ERROR_REDACTION_ENABLED: boolEnv('PUBLIC_ERROR_REDACTION_ENABLED', true),

  // Quantization presets
  BPW_OPTIONS: [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 8.0],
  HEAD_BITS: process.env.HEAD_BITS ? intEnv('HEAD_BITS', 6) : null,
  CODEBOOK: CODEBOOKS.includes((process.env.CODEBOOK || '').trim().toLowerCase())
    ? process.env.CODEBOOK.trim().toLowerCase()
    : 'auto',
});

export default config;
