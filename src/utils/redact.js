// Shared secret-redaction rules used by both structured logs and public error text.
export const REDACTION_RULES = [
  [/\bhf_[A-Za-z0-9]{20,}/g, '[REDACTED]'],
  [/\brpa_[A-Za-z0-9_-]{16,}/g, '[REDACTED]'],
  [/\b(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})/g, '[REDACTED]'],
  [/\bsk-[A-Za-z0-9_-]{16,}/g, '[REDACTED]'],
  [/[MN][A-Za-z\d_-]{20,}\.[A-Za-z\d_-]{6,}\.[A-Za-z\d_-]{20,}/g, '[REDACTED]'],
  [/\bBearer\s+[A-Za-z0-9._~+/-]+=*/gi, 'Bearer [REDACTED]'],
  [/\b(authorization)(["']?)\s*[:=]\s*["']?(?:(?:Bearer|Basic)\s+)?[^\s,"'}\]]+["']?/gi, '$1$2=[REDACTED]'],
  [
    /([A-Za-z0-9_-]*(?:token|password|secret|api[_-]?key|secret[_-]?key))(["']?)\s*[:=]\s*["']?[^\s,"'}\]]+["']?/gi,
    '$1$2=[REDACTED]',
  ],
];

export function applyRedactionRules(text) {
  let out = String(text ?? '');
  for (const [pattern, replacement] of REDACTION_RULES) {
    out = out.replace(pattern, replacement);
  }
  return out;
}
