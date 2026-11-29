import { Resvg } from '@resvg/resvg-js';

const SVG_RE = /<svg[\s\S]*?<\/svg>/i;
const THINK_RE = /<(think|thinking|reasoning)>[\s\S]*?<\/\1>/gi;
const OPEN_THINK_RE = /<(think|thinking|reasoning)>[\s\S]*$/i;

/**
 * The answer, with any reasoning block removed.
 *
 * A reasoning model replies with <think>...</think> and then the answer, so
 * everything downstream wants what comes after. Two things go wrong without it.
 * The preview quotes the model's monologue instead of its reply, which is what
 * shipped in the MiniCPM5 embed. And extractSvg takes the FIRST complete <svg>
 * in the text, so a model that sketches a draft while thinking gets the draft
 * rendered instead of the drawing it settled on.
 *
 * An unterminated block means the model never finished reasoning inside the
 * token budget, so there is no answer. Returning '' says that; returning the
 * text would claim the monologue was the reply.
 */
export function answerOf(text) {
  if (!text) return '';
  return String(text).replace(THINK_RE, '').replace(OPEN_THINK_RE, '').trim();
}

/** Pull the first complete <svg>...</svg> out of a model reply, or null. */
export function extractSvg(text) {
  if (!text) return null;
  const m = SVG_RE.exec(text);
  return m ? m[0] : null;
}

const DANGEROUS_TAGS =
  'script|foreignObject|iframe|embed|object|animate|set|animateTransform|animateMotion';
const DANGEROUS_PAIR_RE = new RegExp(`<(${DANGEROUS_TAGS})\\b[\\s\\S]*?<\\/\\1\\s*>`, 'gi');
const DANGEROUS_TAG_RE = new RegExp(`<\\/?(?:${DANGEROUS_TAGS})\\b[^>]*\\/?>`, 'gi');
const MAX_SANITIZE_PASSES = 64;

function trimLeadingControl(str) {
  let i = 0;
  while (i < str.length && str.charCodeAt(i) <= 0x20) i += 1;
  return str.slice(i).trim();
}

/**
 * Strip the active parts of an SVG: <script>, event handlers, <foreignObject>
 * (arbitrary HTML), embedded active elements, SMIL animation tags, and any
 * href that isn't an in-document fragment or an inline raster data: image.
 * Resvg ignores all of this already (it has no script engine and no network),
 * but a model reply is untrusted input and the SVG may also be handed to
 * something less careful later, so strip it at the door and fail closed if
 * pathological nesting does not converge.
 */
export function sanitizeSvg(svg) {
  let out = String(svg ?? '');
  let converged = false;
  for (let i = 0; i < MAX_SANITIZE_PASSES; i += 1) {
    const prev = out;
    out = out
      .replace(DANGEROUS_PAIR_RE, '')
      .replace(DANGEROUS_TAG_RE, '')
      .replace(/(?:(?<=[\s"'])|\/)on[a-z]+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)/gi, ' ')
      .replace(
        /(?:(?<=[\s"'])|\/)(?:xlink:)?href\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))/gi,
        (full, dq, sq, uq) => {
          const v = trimLeadingControl(dq ?? sq ?? uq ?? '');
          return /^(#|data:image\/(?:png|jpe?g|gif|webp);)/i.test(v) ? full : ' ';
        }
      );
    if (out === prev) {
      converged = true;
      break;
    }
  }
  return converged ? out : '';
}

export const MAX_SVG_BYTES = 512 * 1024;

/**
 * Render an SVG string to a PNG buffer. Resvg is a static renderer (it does
 * not execute scripts or fetch remote resources), so it is safe on untrusted
 * model output. Throws on oversized or malformed SVG; callers catch and skip.
 */
export function renderSvgToPng(svg, width = 512) {
  const input = String(svg ?? '');
  if (Buffer.byteLength(input, 'utf8') > MAX_SVG_BYTES) {
    throw new Error('SVG exceeds 512 KB limit');
  }
  const resvg = new Resvg(input, {
    fitTo: { mode: 'width', value: width },
    background: 'white',
  });
  return Buffer.from(resvg.render().asPng());
}
