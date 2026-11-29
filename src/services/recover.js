import * as controlPlane from './controlPlane.js';
import { getLogger } from '../logger.js';
import { STOPPABLE_STATUS_QUERY } from '../utils/jobStatus.js';

const log = getLogger('recover');

/**
 * Re-attach SSE progress streams for active quant jobs after a bot restart.
 * The control plane owns job state and execution; the bot only reconnects to
 * Discord threads that already exist.
 */
export async function recoverJobs({ client, resume }) {
  let jobs = [];
  try {
    const resp = await controlPlane.listJobs({
      status: STOPPABLE_STATUS_QUERY,
      kind: 'quant',
      limit: 100,
    });
    jobs = resp?.jobs ?? [];
  } catch (err) {
    log.warn(`Could not query active jobs on startup: ${err.message}`);
    return 0;
  }

  let attached = 0;
  for (const job of jobs) {
    if (job.kind && job.kind !== 'quant') continue;
    const meta = job.metadata || {};
    const threadId = meta.thread_id ?? job.threadId;
    const progressMessageId = meta.progress_message_id ?? job.progressMessageId;
    if (!threadId || !progressMessageId) {
      log.info(`Skipping recovery for ${job.id} (${job.model_id ?? job.modelId}): missing Discord thread metadata`);
      continue;
    }
    attached += 1;
    log.info(`Re-attaching SSE stream for job ${job.id} (${job.model_id ?? job.modelId})`);
    Promise.resolve(resume({ client, job, recovering: true })).catch((err) => {
      log.error(`SSE recovery failed for ${job.id}: ${err.message}`);
    });
  }
  return attached;
}
