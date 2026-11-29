#!/usr/bin/env node
/**
 * Store a CatBench run from a controller result file.
 *
 * A controller outlives the bot -- it is reparented to init so a restart
 * cannot orphan its pod -- which means a run can finish with nobody listening.
 * The kittens are in the result JSON either way; what is missing is the half
 * of /catbench that happens after runCatbench resolves. This is that half:
 * rasterize the SVG, grade both halves, and put the run in the store.
 *
 * It deliberately does not post to Discord. Once the run is stored, asking for
 * the same model serves it from cache instantly, with the same embeds a live
 * run would have produced -- so the delivery path stays in one place.
 *
 *   node scripts/catbench-recover.mjs backend/logs/catbench-<model>-<ts>.json --job-id <id>
 *   node scripts/catbench-recover.mjs --latest --job-id <id>
 *   node scripts/catbench-recover.mjs --latest --dry-run
 */
import { readFileSync, readdirSync, statSync } from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import config from '../src/config.js';
import * as gallery from '../src/services/catbench.js';
import { sanitizeSvg, renderSvgToPng } from '../src/utils/svg.js';

const LOG_DIR = path.join(config.ROOT_DIR, 'backend', 'logs');
const USAGE =
  'usage: catbench-recover.mjs <result.json> | --latest [--job-id <id>] [--dry-run]';

function newestResult(logDir = LOG_DIR) {
  const files = readdirSync(logDir)
    .filter((n) => /^catbench-.+-\d+\.json$/.test(n))
    .map((n) => path.join(logDir, n))
    .sort((a, b) => statSync(b).mtimeMs - statSync(a).mtimeMs);
  if (!files.length) throw new Error(`no catbench result files in ${logDir}`);
  return files[0];
}

export function parseRecoverArgs(argv = []) {
  let dryRun = false;
  let latest = false;
  let jobId = '';
  let file = null;
  let error = null;

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '--dry-run') {
      dryRun = true;
    } else if (arg === '--latest') {
      latest = true;
    } else if (arg === '--job-id') {
      const next = argv[i + 1];
      if (!next || next.startsWith('--')) {
        error = 'missing value for --job-id';
        break;
      }
      jobId = next.trim();
      i += 1;
    } else if (arg.startsWith('--job-id=')) {
      jobId = arg.slice('--job-id='.length).trim();
      if (!jobId) {
        error = 'missing value for --job-id';
        break;
      }
    } else if (arg.startsWith('--')) {
      error = `unknown option: ${arg}`;
      break;
    } else if (!file) {
      file = arg;
    }
  }

  return { dryRun, latest, jobId, file, error };
}

export async function recoverCatbenchFile(
  file,
  { dryRun = false, jobId = '', galleryMod = gallery, log = console } = {}
) {
  const result = JSON.parse(readFileSync(file, 'utf8'));
  const modelId = result.model_id;
  const revision = result.revision || '';
  const name = galleryMod.benchName(modelId, revision);
  const effectiveJobId = String(jobId || result.job_id || '').trim();

  log.log(`${path.basename(file)}\n  model    ${modelId}${revision ? `@${revision}` : ''}`);
  log.log(`  status   ${result.status}${result.error ? ` (${result.error})` : ''}`);

  // Exactly what the command does with a live result: resvg on sanitized markup,
  // and the matplotlib PNG the pod already rendered in its sandbox.
  let svgPng = null;
  if (result.svg) {
    try {
      svgPng = renderSvgToPng(sanitizeSvg(result.svg), 640);
    } catch (e) {
      log.log(`  svg      would not rasterize: ${e.message}`);
    }
  }
  const pythonPng = result.python_png_b64
    ? Buffer.from(result.python_png_b64, 'base64')
    : null;

  const grade = galleryMod.gradeRun(result, { svgPng, pythonPng });
  log.log(`  svg      ${svgPng ? `${svgPng.length} B` : 'none'}`);
  log.log(`  python   ${pythonPng ? `${pythonPng.length} B` : 'none'}`);
  log.log(`  upstream ${result.upstream_render_ok === undefined
    ? 'not checked' : result.upstream_render_ok ? 'renders' : 'would fail'}`);
  log.log(`  storable ${grade.ok ? 'yes' : `no -- ${grade.why}`}`);

  if (!grade.ok) return { ok: false, exitCode: 1, grade };
  if (dryRun) {
    log.log('\ndry run, nothing written');
    return { ok: true, exitCode: 0, dryRun: true, grade };
  }
  if (!effectiveJobId) {
    log.error(
      'error: --job-id <id> (or job_id in the result JSON) is required to store via the control plane'
    );
    log.error(USAGE);
    return { ok: false, exitCode: 2, grade };
  }

  const rec = await galleryMod.saveRun(modelId, {
    jobId: effectiveJobId,
    svgPng,
    pythonPng,
    svgSource: result.svg,
    pythonSource: result.python_source,
    loader: result.loader,
    engine: result.engine,
    format: result.format,
    prompts: result.prompts,
    revision,
    displayName: name,
    upstreamRenderOk: result.upstream_render_ok,
  });
  log.log(`\nstored as \`${rec.key}\`${rec.uploaded ? ' and pushed' : ' locally only'}`);
  log.log(`ask for it with:  /catbench model:${modelId}` +
    `${revision ? ` revision:${revision}` : ''}`);
  return { ok: true, exitCode: 0, record: rec, grade };
}

async function main() {
  const parsed = parseRecoverArgs(process.argv.slice(2));
  if (parsed.error) {
    console.error(`error: ${parsed.error}`);
    console.error(USAGE);
    process.exit(2);
  }
  const file = parsed.latest ? newestResult() : parsed.file;
  if (!file) {
    console.error(USAGE);
    process.exit(2);
  }
  const outcome = await recoverCatbenchFile(file, {
    dryRun: parsed.dryRun,
    jobId: parsed.jobId,
  });
  if (outcome.exitCode !== 0) process.exit(outcome.exitCode);
}

const isEntrypoint =
  Boolean(process.argv[1]) && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href;
if (isEntrypoint) {
  await main();
}
