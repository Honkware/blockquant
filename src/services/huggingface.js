/**
 * Pure Hugging Face model reference and URL parsers.
 * All Hub API inspection and preflight runs on the FastAPI control plane.
 */

/**
 * Parse a model reference or HF URL into { modelId, revision }.
 * Accepts org/model, org/model@rev, or https://huggingface.co/org/model/tree/<rev>.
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

/** Extract "org/model" from an ID or Hugging Face URL. */
export function parseModelId(input) {
  const raw = String(input).trim();
  if (/^[\w.-]+\/[\w.-]+$/.test(raw)) return raw;

  try {
    const url = new URL(raw);
    const parts = url.pathname.split('/').filter(Boolean);
    if (parts.length >= 2) return `${parts[0]}/${parts[1]}`;
  } catch {
    /* not a URL */
  }

  throw new Error(`Cannot parse model ID from: ${input}`);
}
