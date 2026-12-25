// @ts-check
// LY-01 (D-050, D-191, D-194): browser-safe live analysis client helper for editor/demo.
// Zero external dependencies and zero `node:` imports so server.js buildImportMap() serves it cleanly.

const VALID_LAYERS = new Set(['provisional', 'confirmed']);
// I8: banned quality/coherence/score vocabulary (matches analysis/signals.py BANNED_WORDS).
const FORBIDDEN_I8_RE = /quality|score|coherence|correct/i;

/**
 * Compute SHA-256 hex digest of UTF-8 text, matching `service.contract.node_hash`.
 * Works in browsers (`crypto.subtle` on loopback secure contexts) and Node 20+ (`globalThis.crypto.subtle`).
 * @param {string} text
 * @returns {Promise<string>}
 */
export async function computeNodeHash(text) {
  if (typeof text !== 'string') throw new TypeError('text must be a string');
  const bytes = new TextEncoder().encode(text);
  const subtle = globalThis.crypto?.subtle;
  if (subtle && typeof subtle.digest === 'function') {
    const digest = await subtle.digest('SHA-256', bytes);
    const view = new Uint8Array(digest);
    let hex = '';
    for (let i = 0; i < view.length; i += 1) {
      hex += view[i].toString(16).padStart(2, '0');
    }
    return hex;
  }
  throw new Error('crypto.subtle.digest is unavailable for computeNodeHash');
}

/**
 * Walk ProseMirror block nodes with non-empty `id` attrs, track current heading `section_id`
 * (or `'doc'` fallback), skip whitespace-only blocks, and return batch items with content hashes.
 * @param {import('prosemirror-model').Node} doc
 * @returns {Promise<Array<{ node_id: string, text: string, content_hash: string, level: 'paragraph', section_id: string }>>}
 */
export async function extractBatchItems(doc) {
  if (!doc || typeof doc.descendants !== 'function') return [];
  /** @type {Array<{ node_id: string, text: string, section_id: string }>} */
  const raw = [];
  /** @type {Set<string>} */
  const seen = new Set();
  let currentSectionId = 'doc';

  doc.descendants((node) => {
    const id = typeof node.attrs?.id === 'string' ? node.attrs.id.trim() : '';
    if (node.type?.name === 'heading' && id) {
      currentSectionId = id;
    }
    if (node.isTextblock) {
      if (id && !seen.has(id)) {
        const text = typeof node.textContent === 'string' ? node.textContent : '';
        if (text.trim().length > 0) {
          seen.add(id);
          raw.push({ node_id: id, text, section_id: currentSectionId });
        }
      }
      return false;
    }
    return true;
  });

  const out = [];
  for (const item of raw) {
    const content_hash = await computeNodeHash(item.text);
    out.push({
      node_id: item.node_id,
      text: item.text,
      content_hash,
      level: /** @type {const} */ ('paragraph'),
      section_id: item.section_id,
    });
  }
  return out;
}

/**
 * Recursively strip any object key matching forbidden I8 aggregate score words.
 * @param {unknown} val
 * @returns {unknown}
 */
function stripForbiddenKeys(val) {
  if (val === null || typeof val !== 'object') return val;
  if (Array.isArray(val)) return val.map(stripForbiddenKeys);
  /** @type {Record<string, unknown>} */
  const clean = {};
  for (const [k, v] of Object.entries(val)) {
    if (FORBIDDEN_I8_RE.test(k)) continue;
    clean[k] = stripForbiddenKeys(v);
  }
  return clean;
}

/**
 * Flatten `/v1/batch` response items into validated Signal dicts.
 * Validates required I4 fields (`confidence` finite `[0, 1]`, non-empty `method_ref`,
 * `layer` in `{"provisional", "confirmed"}`) and enforces I8 (strips/rejects forbidden
 * aggregate quality/coherence/score keys).
 * @param {unknown} batchResponse
 * @returns {Array<{ node_id: string, level: string, kind: string, value: unknown, confidence: number, method_ref: string, layer: 'provisional' | 'confirmed', computed_at?: string }>}
 */
export function normalizeAnalysisSignals(batchResponse) {
  if (!batchResponse || typeof batchResponse !== 'object') return [];
  /** @type {Array<{ fallbackNodeId?: string, signals: unknown[] }>} */
  const groups = [];

  if (Array.isArray(batchResponse)) {
    for (const entry of batchResponse) {
      if (entry && typeof entry === 'object' && Array.isArray(/** @type {any} */ (entry).signals)) {
        const e = /** @type {any} */ (entry);
        groups.push({ fallbackNodeId: typeof e.node_id === 'string' ? e.node_id : undefined, signals: e.signals });
      }
    }
  } else {
    const obj = /** @type {any} */ (batchResponse);
    if (Array.isArray(obj.results)) {
      for (const entry of obj.results) {
        if (!entry || typeof entry !== 'object') continue;
        const inner = entry.result && typeof entry.result === 'object' ? entry.result : entry;
        if (Array.isArray(inner.signals)) {
          const fallbackNodeId = typeof inner.node_id === 'string'
            ? inner.node_id
            : (typeof entry.id === 'string' ? entry.id : undefined);
          groups.push({ fallbackNodeId, signals: inner.signals });
        }
      }
    } else if (Array.isArray(obj.signals)) {
      groups.push({ fallbackNodeId: typeof obj.node_id === 'string' ? obj.node_id : undefined, signals: obj.signals });
    }
  }

  /** @type {Array<{ node_id: string, level: string, kind: string, value: unknown, confidence: number, method_ref: string, layer: 'provisional' | 'confirmed', computed_at?: string }>} */
  const normalized = [];
  for (const group of groups) {
    for (const raw of group.signals) {
      if (!raw || typeof raw !== 'object' || Array.isArray(raw)) continue;
      const s = /** @type {Record<string, unknown>} */ (raw);
      const nodeId = typeof s.node_id === 'string' && s.node_id.trim()
        ? s.node_id.trim()
        : (group.fallbackNodeId ?? '');
      if (!nodeId) continue;
      if (typeof s.kind !== 'string' || !s.kind.trim()) continue;
      if (FORBIDDEN_I8_RE.test(s.kind)) continue;
      if (typeof s.confidence !== 'number' || !Number.isFinite(s.confidence) || s.confidence < 0 || s.confidence > 1) {
        continue;
      }
      if (typeof s.method_ref !== 'string' || !s.method_ref.trim()) continue;
      if (typeof s.layer !== 'string' || !VALID_LAYERS.has(s.layer)) continue;

      const level = typeof s.level === 'string' && s.level.trim() ? s.level.trim() : 'paragraph';
      /** @type {{ node_id: string, level: string, kind: string, value: unknown, confidence: number, method_ref: string, layer: 'provisional' | 'confirmed', computed_at?: string }} */
      const clean = {
        node_id: nodeId,
        level,
        kind: s.kind.trim(),
        value: stripForbiddenKeys(s.value),
        confidence: s.confidence,
        method_ref: s.method_ref.trim(),
        layer: /** @type {'provisional' | 'confirmed'} */ (s.layer),
      };
      if (typeof s.computed_at === 'string' && s.computed_at.trim()) {
        clean.computed_at = s.computed_at.trim();
      }
      normalized.push(clean);
    }
  }
  return normalized;
}

/**
 * Debounced, race-safe, error-isolated live analysis client (LY-01, LY-05).
 * @param {{
 *   fetchImpl?: typeof fetch,
 *   onSignals?: (signals: ReturnType<typeof normalizeAnalysisSignals>, meta: { items: number }) => void,
 *   onError?: (err: Error) => void,
 *   debounceMs?: number,
 *   endpoint?: string,
 * }} [opts]
 */
export function createLiveAnalysisClient(opts = {}) {
  const fetchImpl = opts.fetchImpl ?? globalThis.fetch;
  const onSignals = opts.onSignals;
  const onError = opts.onError;
  const debounceMs = typeof opts.debounceMs === 'number' && opts.debounceMs >= 0 ? opts.debounceMs : 150;
  const endpoint = opts.endpoint ?? '/api/analysis/batch';

  let seq = 0;
  /** @type {ReturnType<typeof setTimeout> | null} */
  let timer = null;

  function clearTimer() {
    if (timer !== null) {
      clearTimeout(timer);
      timer = null;
    }
  }

  /**
   * Immediately analyze `doc` (cancels pending debounce timer and supersedes earlier in-flight requests).
   * Never throws; errors route to `onError`.
   * @param {import('prosemirror-model').Node} doc
   */
  async function analyzeNow(doc) {
    clearTimer();
    const mySeq = ++seq;
    try {
      const items = await extractBatchItems(doc);
      if (mySeq !== seq) return null;
      if (items.length === 0) {
        onSignals?.([], { items: 0 });
        return [];
      }
      const res = await fetchImpl(endpoint, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(items),
      });
      if (mySeq !== seq) return null;
      if (!res.ok) {
        let detail = `HTTP ${res.status}`;
        try {
          const errJson = await res.json();
          if (errJson && typeof errJson.error === 'string') detail = `${detail}: ${errJson.error}`;
        } catch { /* non-JSON error body */ }
        throw new Error(`live analysis failed (${detail})`);
      }
      const payload = await res.json();
      if (mySeq !== seq) return null;
      const signals = normalizeAnalysisSignals(payload);
      if (mySeq !== seq) return null;
      onSignals?.(signals, { items: items.length });
      return signals;
    } catch (err) {
      if (mySeq === seq) {
        onError?.(err instanceof Error ? err : new Error(String(err)));
      }
      return null;
    }
  }

  /**
   * Schedule debounced analysis for `doc`.
   * @param {import('prosemirror-model').Node} doc
   */
  function schedule(doc) {
    clearTimer();
    timer = setTimeout(() => {
      timer = null;
      void analyzeNow(doc);
    }, debounceMs);
    /** @type {any} */ (timer)?.unref?.();
  }

  /** Cancel any pending timer and invalidate any in-flight response. */
  function cancel() {
    clearTimer();
    seq += 1;
  }

  return { schedule, analyzeNow, cancel };
}
