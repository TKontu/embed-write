// @ts-check
// LY-01 (D-050, D-191, D-194, D-217): browser-safe live analysis client helper for editor/demo.
// Zero external dependencies and zero `node:` imports so server.js buildImportMap() serves it cleanly.
// Shared UX policy (I9 loopback guard, D-208 palette/marks, D-197/I8 guards, D-216 confidence tiers
// and paragraph guiding notes) is imported directly from ../src/ux-core.js.

import {
  assertLoopbackUrl,
  DEFAULT_BACKEND_URL,
  DEFAULT_ROLE_HIGH_CONFIDENCE,
  FORBIDDEN_D197_RE,
  FORBIDDEN_I8_RE,
  formatConfidenceTier,
  formatPercent,
  getLegendSpec,
  getMarkSpec,
  getRoleSpec,
  GUIDING_NOTE_PRIORITY,
  LEGEND_CONFIDENCE_KEY,
  LEGEND_SPEC,
  LoopbackGuardError,
  makePairKey,
  MARK_SPECS,
  ROLE_SPECS,
  sanitizeObjectiveText,
  selectParagraphGuidingNote,
  stripSentenceSuffix,
} from '../src/ux-core.js';
import { splitCompletedSentences } from '../src/writing-mode.js';

export {
  assertLoopbackUrl,
  DEFAULT_BACKEND_URL,
  DEFAULT_ROLE_HIGH_CONFIDENCE,
  formatConfidenceTier,
  formatPercent,
  getLegendSpec,
  getMarkSpec,
  getRoleSpec,
  GUIDING_NOTE_PRIORITY,
  LEGEND_CONFIDENCE_KEY,
  LEGEND_SPEC,
  LoopbackGuardError,
  makePairKey,
  MARK_SPECS,
  ROLE_SPECS,
  selectParagraphGuidingNote,
  stripSentenceSuffix,
};

const VALID_LAYERS = new Set(['provisional', 'confirmed']);
const VALID_OVERLAYS = new Set(['moves', 'register', 'support', 'redundancy', 'topic']);
const VALID_GRANULARITIES = new Set(['document', 'section', 'paragraph', 'sentence']);
const VALID_FITS = new Set(['out-of-place', 'off-register', 'unsupported']);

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
 * (or `'doc'` fallback) and `section_heading` (or `''` before any heading), skip whitespace-only
 * blocks, and return batch items with content hashes.
 * When `opts.granularity === 'sentence'`, splits each non-heading textblock into completed
 * sentences via `splitCompletedSentences` (matching `buildLiveSentenceOverlays`) and emits one
 * `level: 'sentence'` item per non-empty sentence with `node_id: "${blockId}::s${sIdx}"`.
 * Headings remain `level: 'paragraph'` with `node_id: id`.
 * @param {import('prosemirror-model').Node} doc
 * @param {{ granularity?: string }} [opts]
 * @returns {Promise<Array<{ node_id: string, text: string, content_hash: string, level: 'paragraph' | 'sentence', section_id: string, section_heading: string }>>}
 */
export async function extractBatchItems(doc, opts = {}) {
  if (!doc || typeof doc.descendants !== 'function') return [];
  const sentenceMode = opts?.granularity === 'sentence';
  /** @type {Array<{ node_id: string, text: string, level: 'paragraph' | 'sentence', section_id: string, section_heading: string }>} */
  const raw = [];
  /** @type {Set<string>} */
  const seen = new Set();
  let currentSectionId = 'doc';
  let currentSectionHeading = '';

  doc.descendants((node) => {
    const id = typeof node.attrs?.id === 'string' ? node.attrs.id.trim() : '';
    const isHeading = node.type?.name === 'heading';
    if (isHeading) {
      if (id) currentSectionId = id;
      currentSectionHeading = typeof node.textContent === 'string' ? node.textContent.trim() : '';
    }
    if (node.isTextblock) {
      if (id && !seen.has(id)) {
        const text = typeof node.textContent === 'string' ? node.textContent : '';
        if (text.trim().length > 0) {
          seen.add(id);
          if (sentenceMode && !isHeading) {
            const { completed, incomplete } = splitCompletedSentences(text);
            const sentences = completed.length > 0
              ? completed
              : (incomplete && incomplete.text && incomplete.text.trim() ? [incomplete] : []);
            for (let sIdx = 0; sIdx < sentences.length; sIdx += 1) {
              const sent = sentences[sIdx];
              if (!sent || !sent.text || !sent.text.trim()) continue;
              raw.push({
                node_id: `${id}::s${sIdx}`,
                text: sent.text,
                level: 'sentence',
                section_id: currentSectionId,
                section_heading: currentSectionHeading,
              });
            }
          } else {
            raw.push({
              node_id: id,
              text,
              level: 'paragraph',
              section_id: currentSectionId,
              section_heading: currentSectionHeading,
            });
          }
        }
      }
      return false;
    }
    return true;
  });

  const hashes = await Promise.all(raw.map((item) => computeNodeHash(item.text)));
  return raw.map((item, idx) => ({
    node_id: item.node_id,
    text: item.text,
    content_hash: hashes[idx],
    level: item.level,
    section_id: item.section_id,
    section_heading: item.section_heading,
  }));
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
      if (FORBIDDEN_I8_RE.test(s.kind) || FORBIDDEN_D197_RE.test(s.kind)) continue;
      if (typeof s.confidence !== 'number' || !Number.isFinite(s.confidence) || s.confidence < 0 || s.confidence > 1) {
        continue;
      }
      if (typeof s.method_ref !== 'string' || !s.method_ref.trim()) continue;
      if (typeof s.layer !== 'string' || !VALID_LAYERS.has(s.layer)) continue;

      const kind = s.kind.trim();
      const cleanValue = stripForbiddenKeys(s.value);
      if (kind === 'mark') {
        if (!cleanValue || typeof cleanValue !== 'object' || Array.isArray(cleanValue)) continue;
        const markVal = /** @type {Record<string, unknown>} */ (cleanValue);
        if (markVal.present === false) continue;
        const cleanMark = sanitizeObjectiveText(markVal.mark);
        if (!cleanMark) continue;
        markVal.mark = cleanMark;
      }

      const level = typeof s.level === 'string' && s.level.trim() ? s.level.trim() : 'paragraph';
      /** @type {{ node_id: string, level: string, kind: string, subkind?: string, value: unknown, confidence: number, method_ref: string, layer: 'provisional' | 'confirmed', overlay?: string, fit?: string, computed_at?: string }} */
      const clean = {
        node_id: nodeId,
        level,
        kind,
        value: cleanValue,
        confidence: s.confidence,
        method_ref: s.method_ref.trim(),
        layer: /** @type {'provisional' | 'confirmed'} */ (s.layer),
      };
      if (typeof s.subkind === 'string') {
        const cleanSubkind = sanitizeObjectiveText(s.subkind);
        if (cleanSubkind) clean.subkind = cleanSubkind;
      }
      if (typeof s.overlay === 'string' && VALID_OVERLAYS.has(s.overlay.trim())) {
        clean.overlay = s.overlay.trim();
      }
      if (typeof s.fit === 'string' && VALID_FITS.has(s.fit.trim())) {
        clean.fit = s.fit.trim();
      }
      if (typeof s.computed_at === 'string' && s.computed_at.trim()) {
        clean.computed_at = s.computed_at.trim();
      }
      normalized.push(clean);
    }
  }
  return normalized;
}

/**
 * Debounced, race-safe, error-isolated live analysis client (LY-01, LY-04, LY-05).
 * @param {{
 *   fetchImpl?: typeof fetch,
 *   onSignals?: (signals: ReturnType<typeof normalizeAnalysisSignals>, meta: { items: number }) => void,
 *   onError?: (err: Error) => void,
 *   debounceMs?: number,
 *   endpoint?: string,
 *   confirmPollIntervalMs?: number,
 *   confirmPollMaxAttempts?: number,
 *   getGranularity?: () => string,
 * }} [opts]
 */
export function createLiveAnalysisClient(opts = {}) {
  const fetchImpl = opts.fetchImpl ?? globalThis.fetch;
  const onSignals = opts.onSignals;
  const onError = opts.onError;
  const debounceMs = typeof opts.debounceMs === 'number' && opts.debounceMs >= 0 ? opts.debounceMs : 150;
  const endpoint = opts.endpoint ?? '/api/analysis/batch';
  const getGranularity = typeof opts.getGranularity === 'function' ? opts.getGranularity : () => 'paragraph';
  const confirmPollIntervalMs = typeof opts.confirmPollIntervalMs === 'number'
    && Number.isFinite(opts.confirmPollIntervalMs)
    && opts.confirmPollIntervalMs > 0
    ? opts.confirmPollIntervalMs
    : 0;
  const confirmPollMaxAttempts = typeof opts.confirmPollMaxAttempts === 'number'
    && Number.isFinite(opts.confirmPollMaxAttempts)
    && opts.confirmPollMaxAttempts >= 0
    ? Math.floor(opts.confirmPollMaxAttempts)
    : 8;

  let seq = 0;
  /** @type {Set<string>} */
  let knownSectionIds = new Set();
  /** @type {ReturnType<typeof setTimeout> | null} */
  let timer = null;
  /** @type {ReturnType<typeof setTimeout> | null} */
  let confirmTimer = null;

  function clearTimer() {
    if (timer !== null) {
      clearTimeout(timer);
      timer = null;
    }
  }

  function clearConfirmTimer() {
    if (confirmTimer !== null) {
      clearTimeout(confirmTimer);
      confirmTimer = null;
    }
  }

  /**
   * @param {string} body
   * @param {number} mySeq
   * @param {AbortSignal} [signal]
   */
  async function postBatch(body, mySeq, signal) {
    if (signal?.aborted) return null;
    const res = await fetchImpl(endpoint, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body,
      ...(signal ? { signal } : {}),
    });
    if (mySeq !== seq || signal?.aborted) return null;
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const errJson = await res.json();
        if (errJson && typeof errJson.error === 'string') detail = `${detail}: ${errJson.error}`;
      } catch { /* non-JSON error body */ }
      throw new Error(`live analysis failed (${detail})`);
    }
    const payload = await res.json();
    if (mySeq !== seq || signal?.aborted) return null;
    const signals = normalizeAnalysisSignals(payload);
    if (mySeq !== seq || signal?.aborted) return null;
    return signals;
  }

  /**
   * Schedule one bounded follow-up confirmation poll for an unchanged document revision (`mySeq`).
   * @param {number} mySeq
   * @param {string} body
   * @param {number} itemCount
   * @param {number} attempt
   * @param {AbortSignal} [signal]
   */
  function scheduleConfirmPoll(mySeq, body, itemCount, attempt, signal) {
    clearConfirmTimer();
    if (mySeq !== seq || signal?.aborted || confirmPollIntervalMs <= 0 || attempt > confirmPollMaxAttempts) return;
    confirmTimer = setTimeout(() => {
      confirmTimer = null;
      void runConfirmPoll(mySeq, body, itemCount, attempt, signal);
    }, confirmPollIntervalMs);
    /** @type {any} */ (confirmTimer)?.unref?.();
  }

  /**
   * Execute one confirmation poll; stops on confirmation, empty signals, max attempts, supersession, or error.
   * @param {number} mySeq
   * @param {string} body
   * @param {number} itemCount
   * @param {number} attempt
   * @param {AbortSignal} [signal]
   */
  async function runConfirmPoll(mySeq, body, itemCount, attempt, signal) {
    if (mySeq !== seq || signal?.aborted) return;
    try {
      const signals = await postBatch(body, mySeq, signal);
      if (signals === null || mySeq !== seq || signal?.aborted) return;
      onSignals?.(signals, { items: itemCount });
      if (mySeq !== seq || signal?.aborted) return;
      if (attempt < confirmPollMaxAttempts && signals.some((s) => s.layer === 'provisional')) {
        scheduleConfirmPoll(mySeq, body, itemCount, attempt + 1, signal);
      }
    } catch (err) {
      if (signal?.aborted || (err && /** @type {any} */ (err).name === 'AbortError')) return;
      if (mySeq === seq) {
        onError?.(err instanceof Error ? err : new Error(String(err)));
      }
    }
  }

  /**
   * Immediately analyze `doc` (cancels pending debounce/poll timers and supersedes earlier in-flight requests).
   * Never throws; errors route to `onError` (intentional AbortError / aborted signal is ignored cleanly).
   * @param {import('prosemirror-model').Node} doc
   * @param {{ signal?: AbortSignal }} [analyzeOpts]
   */
  async function analyzeNow(doc, analyzeOpts = {}) {
    clearTimer();
    clearConfirmTimer();
    const mySeq = ++seq;
    const signal = analyzeOpts?.signal;
    if (signal?.aborted) return null;
    try {
      const items = await extractBatchItems(doc, { granularity: getGranularity() });
      if (mySeq !== seq || signal?.aborted) return null;
      /** @type {Set<string>} */
      const currentSectionIds = new Set();
      for (const item of items) {
        const sid = typeof item.section_id === 'string' ? item.section_id.trim() : '';
        if (sid) currentSectionIds.add(sid);
      }
      const deletedSections = [...knownSectionIds].filter((id) => !currentSectionIds.has(id));
      if (items.length === 0 && deletedSections.length === 0) {
        onSignals?.([], { items: 0 });
        return [];
      }
      if (items.length === 0) {
        const emptyDeleteBody = JSON.stringify({ items: [], deleted_sections: deletedSections });
        const signals = await postBatch(emptyDeleteBody, mySeq, signal);
        if (signals === null || mySeq !== seq || signal?.aborted) return null;
        knownSectionIds = new Set();
        onSignals?.([], { items: 0 });
        return [];
      }
      const pollBody = JSON.stringify(items);
      const initialBody = deletedSections.length > 0
        ? JSON.stringify({ items, deleted_sections: deletedSections })
        : pollBody;
      const signals = await postBatch(initialBody, mySeq, signal);
      if (signals === null || mySeq !== seq || signal?.aborted) return null;
      knownSectionIds = currentSectionIds;
      onSignals?.(signals, { items: items.length });
      if (
        mySeq === seq
        && !signal?.aborted
        && confirmPollIntervalMs > 0
        && confirmPollMaxAttempts > 0
        && signals.some((s) => s.layer === 'provisional')
      ) {
        scheduleConfirmPoll(mySeq, pollBody, items.length, 1, signal);
      }
      return signals;
    } catch (err) {
      if (signal?.aborted || (err && /** @type {any} */ (err).name === 'AbortError')) {
        return null;
      }
      if (mySeq === seq) {
        onError?.(err instanceof Error ? err : new Error(String(err)));
      }
      return null;
    }
  }

  /**
   * Schedule debounced analysis for `doc` (clears pending timers and supersedes any in-flight poll/request).
   * @param {import('prosemirror-model').Node} doc
   */
  function schedule(doc) {
    clearTimer();
    clearConfirmTimer();
    seq += 1;
    timer = setTimeout(() => {
      timer = null;
      void analyzeNow(doc);
    }, debounceMs);
    /** @type {any} */ (timer)?.unref?.();
  }

  /** Cancel any pending timers, invalidate any in-flight response, and reset tracked sections. */
  function cancel() {
    clearTimer();
    clearConfirmTimer();
    seq += 1;
    knownSectionIds = new Set();
  }

  return { schedule, analyzeNow, cancel };
}

/**
 * Extract a sanitized display string from a mention value: accepts either a plain string or a
 * structured Python `QuantityMention.to_payload()` / `DateMention.to_payload()` object.
 * @param {unknown} raw
 * @returns {string}
 */
function extractMentionText(raw) {
  if (typeof raw === 'string') return sanitizeObjectiveText(raw);
  if (raw && typeof raw === 'object' && !Array.isArray(raw)) {
    const obj = /** @type {Record<string, unknown>} */ (raw);
    if (typeof obj.text === 'string' && obj.text.trim()) {
      return sanitizeObjectiveText(obj.text);
    }
    if (typeof obj.canonical === 'string' && obj.canonical.trim()) {
      return sanitizeObjectiveText(obj.canonical);
    }
    if (typeof obj.value === 'number' && Number.isFinite(obj.value)) {
      const unit = typeof obj.unit === 'string' && obj.unit.trim() ? sanitizeObjectiveText(obj.unit) : '';
      return sanitizeObjectiveText(unit ? `${obj.value} ${unit}` : String(obj.value));
    }
  }
  return '';
}

/**
 * Return the default objective observation token for a known signal kind.
 * @param {string} kind
 * @param {string} [fallback]
 * @returns {string}
 */
function defaultObservationForKind(kind, fallback = 'paired_passage') {
  if (kind === 'redundancy') return 'repeated_passage';
  if (kind === 'contextual_density') return 'low_concrete_density';
  if (kind === 'contextual_restatement') return 'contextual_restatement';
  if (kind === 'section_pacing') return 'section_pacing_envelope';
  if (kind === 'source_coverage') return 'unaddressed_source_item';
  if (kind === 'mark') return 'mark_observation';
  return fallback;
}

/**
 * Sanitize an observation identifier to enforce I8 and D-197 (strictly objective, non-directive).
 * @param {unknown} rawObservation
 * @param {string} kind
 * @param {string} [fallback]
 * @returns {string}
 */
function sanitizeObservation(rawObservation, kind, fallback = 'paired_passage') {
  const clean = sanitizeObjectiveText(rawObservation);
  if (clean) return clean;
  return defaultObservationForKind(kind, fallback);
}

/**
 * Convert a sanitized observation token into a strictly descriptive human label (I8, D-197).
 * @param {string} observation
 * @param {string} [fallbackLabel]
 * @returns {string}
 */
function formatObservationLabel(observation, fallbackLabel = 'Paired passage') {
  if (observation === 'repeated_passage') return 'Repeated passage';
  if (observation === 'paired_passage') return 'Paired passage';
  if (observation === 'low_concrete_density' || observation === 'low_contextual_density') return 'Low concrete density';
  if (observation === 'contextual_restatement') return 'Contextual restatement';
  if (observation === 'section_pacing_envelope') return 'Section pacing';
  if (observation === 'unaddressed_source_item') return 'Unaddressed source item';
  if (observation === 'partial_source_coverage') return 'Partial source coverage';
  if (observation === 'addressed_source_item') return 'Addressed source item';
  if (observation === 'mark_observation') return 'Mark observation';
  if (observation === 'descriptive_observation') return 'Descriptive observation';
  const words = observation
    .replace(/[_-]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  if (!words || FORBIDDEN_I8_RE.test(words) || FORBIDDEN_D197_RE.test(words)) {
    return fallbackLabel;
  }
  return words.charAt(0).toUpperCase() + words.slice(1);
}

/**
 * Format sanitized shared_anchors metadata (array of tokens or positive count) for paired observations.
 * @param {unknown} rawAnchors
 * @returns {string}
 */
function formatSharedAnchors(rawAnchors) {
  if (Array.isArray(rawAnchors)) {
    /** @type {string[]} */
    const clean = [];
    const seen = new Set();
    for (const entry of rawAnchors) {
      const tok = sanitizeObjectiveText(entry);
      if (tok && !seen.has(tok)) {
        seen.add(tok);
        clean.push(tok);
      }
    }
    if (clean.length === 0) return '';
    const head = clean.slice(0, 2).join(', ');
    return clean.length > 2 ? `anchors: ${head} (+${clean.length - 2})` : `anchors: ${head}`;
  }
  if (typeof rawAnchors === 'number' && Number.isFinite(rawAnchors) && rawAnchors > 0) {
    const n = Math.round(rawAnchors);
    return `${n} shared anchor${n === 1 ? '' : 's'}`;
  }
  return '';
}

/**
 * Build a lookup table of block texts, heading titles, and document order from a ProseMirror doc.
 * @param {import('prosemirror-model').Node | null | undefined} doc
 */
function indexDocBlocks(doc) {
  /** @type {Map<string, { text: string, sectionId: string, sectionTitle: string, order: number }>} */
  const blocks = new Map();
  /** @type {Map<string, string>} */
  const headings = new Map();
  if (!doc || typeof doc.descendants !== 'function') return { blocks, headings };

  let currentSectionId = 'doc';
  let currentSectionTitle = 'Document';
  let order = 0;

  doc.descendants((node) => {
    const id = typeof node.attrs?.id === 'string' ? node.attrs.id.trim() : '';
    const text = typeof node.textContent === 'string' ? node.textContent.trim() : '';
    if (node.type?.name === 'heading') {
      if (id) {
        currentSectionId = id;
        if (text) headings.set(id, text);
      }
      if (text) currentSectionTitle = text;
    }
    if (node.isTextblock) {
      if (id && !blocks.has(id)) {
        blocks.set(id, {
          text,
          sectionId: currentSectionId,
          sectionTitle: currentSectionTitle,
          order,
        });
        order += 1;
      }
      return false;
    }
    return true;
  });

  return { blocks, headings };
}

/**
 * Validate a `[start, end]` or `{ start, end }` character span against `maxLen`.
 * @param {unknown} raw
 * @param {number} maxLen
 * @returns {[number, number] | null}
 */
function normalizeSpan(raw, maxLen) {
  let start;
  let end;
  if (Array.isArray(raw) && raw.length === 2) {
    [start, end] = raw;
  } else if (raw && typeof raw === 'object' && !Array.isArray(raw)) {
    const obj = /** @type {Record<string, unknown>} */ (raw);
    start = obj.start;
    end = obj.end;
  } else {
    return null;
  }
  if (typeof start !== 'number' || typeof end !== 'number' || !Number.isInteger(start) || !Number.isInteger(end)) {
    return null;
  }
  if (start < 0 || end <= start) return null;
  if (maxLen > 0 && end > maxLen) return null;
  return [start, end];
}

/**
 * Resolve a segment from an `stw.signal/v2` `PairedAnchor` object or legacy fields.
 * @param {string} nodeId
 * @param {unknown} payloadText
 * @param {unknown} payloadSection
 * @param {Map<string, { text: string, sectionId: string, sectionTitle: string, order: number }>} blocks
 * @param {Map<string, string>} headings
 * @param {{ contextText?: unknown, sentenceText?: unknown, sectionHeading?: unknown, highlightSpan?: unknown, mentionSpan?: unknown }} [anchor]
 */
function resolveSegment(nodeId, payloadText, payloadSection, blocks, headings, anchor = {}) {
  const docBlock = blocks.get(nodeId) ?? blocks.get(stripSentenceSuffix(nodeId));
  const sentenceFromAnchor = typeof anchor.sentenceText === 'string' ? anchor.sentenceText.trim() : '';
  const textFromPayload = typeof payloadText === 'string' ? payloadText.trim() : '';
  const contextFromAnchor = typeof anchor.contextText === 'string' ? anchor.contextText.trim() : '';
  const sentenceText = sentenceFromAnchor || textFromPayload;
  const contextText = contextFromAnchor || docBlock?.text || sentenceText || '';
  const text = sentenceText || contextText;

  const sectionFromPayload = typeof payloadSection === 'string' ? payloadSection.trim() : '';
  const sectionHeading = typeof anchor.sectionHeading === 'string' ? anchor.sectionHeading.trim() : '';
  const sectionId = sectionFromPayload || docBlock?.sectionId || '';
  const sectionLabel =
    sectionHeading
    || (sectionId && headings.get(sectionId))
    || (docBlock && (!sectionFromPayload || sectionFromPayload === docBlock.sectionId) ? docBlock.sectionTitle : '')
    || sectionId
    || 'Document';

  const highlightSpan = normalizeSpan(anchor.highlightSpan, contextText.length);
  const mentionSpan = normalizeSpan(anchor.mentionSpan, contextText.length);

  return {
    nodeId,
    sectionId,
    sectionLabel,
    text,
    contextText,
    sentenceText,
    highlightSpan,
    mentionSpan,
  };
}

/**
 * D-198 / D-199 / D-197 / D-194 / I8: Extract unique, deterministically ordered paired observations
 * from normalized live signals (supporting both `stw.signal/v2` `value.pair.{anchor_a, anchor_b}`
 * and legacy `self_text`/`other_text`/`other_node_id` payloads) so both paired segments can be
 * rendered side-by-side with full surrounding paragraph context.
 * @param {Array<{ node_id: string, level: string, kind: string, subkind?: string, value: unknown, confidence: number, method_ref: string, layer: 'provisional' | 'confirmed' }>} signals
 * @param {import('prosemirror-model').Node | null} [doc]
 */
export function buildPairedObservations(signals, doc = null) {
  if (!Array.isArray(signals) || signals.length === 0) return [];
  const { blocks, headings } = indexDocBlocks(doc);

  /**
   * @type {Map<string, {
   *   id: string,
   *   kind: string,
   *   observation: string,
   *   label: string,
   *   meta: string,
   *   similarity: number | null,
   *   confidence: number,
   *   methodRef: string,
   *   layer: 'provisional' | 'confirmed',
   *   segmentA: ReturnType<typeof resolveSegment>,
   *   segmentB: ReturnType<typeof resolveSegment>,
   *   sortOrder: [number, number, string, string, string, string],
   * }>}
   */
  const byPairKey = new Map();

  for (const sig of signals) {
    if (!sig || typeof sig !== 'object') continue;
    if (!sig.value || typeof sig.value !== 'object' || Array.isArray(sig.value)) continue;
    const val = /** @type {Record<string, unknown>} */ (sig.value);
    const evidence = val.evidence && typeof val.evidence === 'object' && !Array.isArray(val.evidence)
      ? /** @type {Record<string, unknown>} */ (val.evidence)
      : null;

    const kind = typeof sig.kind === 'string' ? sig.kind.trim() : '';
    if (!kind || FORBIDDEN_I8_RE.test(kind) || FORBIDDEN_D197_RE.test(kind)) continue;

    /** @type {ReturnType<typeof resolveSegment>} */
    let leftSeg;
    /** @type {ReturnType<typeof resolveSegment>} */
    let rightSeg;
    let leftId = '';
    let rightId = '';

    const pairObj = val.pair && typeof val.pair === 'object' && !Array.isArray(val.pair)
      ? /** @type {Record<string, unknown>} */ (val.pair)
      : null;
    const anchorA = pairObj?.anchor_a && typeof pairObj.anchor_a === 'object' && !Array.isArray(pairObj.anchor_a)
      ? /** @type {Record<string, unknown>} */ (pairObj.anchor_a)
      : null;
    const anchorB = pairObj?.anchor_b && typeof pairObj.anchor_b === 'object' && !Array.isArray(pairObj.anchor_b)
      ? /** @type {Record<string, unknown>} */ (pairObj.anchor_b)
      : null;

    if (anchorA && anchorB) {
      leftId = typeof anchorA.node_id === 'string' ? anchorA.node_id.trim() : '';
      rightId = typeof anchorB.node_id === 'string' ? anchorB.node_id.trim() : '';
      if (!leftId || !rightId || leftId === rightId) continue;
      leftSeg = resolveSegment(leftId, anchorA.sentence_text ?? anchorA.text, anchorA.section_id, blocks, headings, {
        contextText: anchorA.context_text,
        sentenceText: anchorA.sentence_text,
        sectionHeading: anchorA.section_heading,
        highlightSpan: anchorA.highlight_span,
        mentionSpan: anchorA.mention_span,
      });
      rightSeg = resolveSegment(rightId, anchorB.sentence_text ?? anchorB.text, anchorB.section_id, blocks, headings, {
        contextText: anchorB.context_text,
        sentenceText: anchorB.sentence_text,
        sectionHeading: anchorB.section_heading,
        highlightSpan: anchorB.highlight_span,
        mentionSpan: anchorB.mention_span,
      });
    } else {
      const rawOther = typeof val.other_node_id === 'string' && val.other_node_id.trim()
        ? val.other_node_id.trim()
        : (typeof val.paired_node_id === 'string' && val.paired_node_id.trim() ? val.paired_node_id.trim() : '');
      const selfId = typeof sig.node_id === 'string' ? sig.node_id.trim() : '';
      if (!selfId || !rawOther || selfId === rawOther) continue;
      leftId = selfId;
      rightId = rawOther;
      leftSeg = resolveSegment(selfId, val.self_text, val.section_a, blocks, headings);
      rightSeg = resolveSegment(rawOther, val.other_text, val.section_b, blocks, headings);
    }

    const leftOrder = blocks.get(leftId)?.order ?? blocks.get(stripSentenceSuffix(leftId))?.order ?? Number.POSITIVE_INFINITY;
    const rightOrder = blocks.get(rightId)?.order ?? blocks.get(stripSentenceSuffix(rightId))?.order ?? Number.POSITIVE_INFINITY;
    const swap = rightOrder < leftOrder || (rightOrder === leftOrder && rightId < leftId);
    const segmentA = swap ? rightSeg : leftSeg;
    const segmentB = swap ? leftSeg : rightSeg;

    const observation = sanitizeObservation(val.observation ?? sig.subkind, kind, 'paired_passage');
    const pairKey = `${segmentA.nodeId}\0${segmentB.nodeId}\0${kind}\0${observation}`;
    const existing = byPairKey.get(pairKey);
    if (existing) {
      if (!existing.segmentA.text && segmentA.text) existing.segmentA.text = segmentA.text;
      if (!existing.segmentB.text && segmentB.text) existing.segmentB.text = segmentB.text;
      if (!existing.segmentA.contextText && segmentA.contextText) existing.segmentA.contextText = segmentA.contextText;
      if (!existing.segmentB.contextText && segmentB.contextText) existing.segmentB.contextText = segmentB.contextText;
      if (!existing.segmentA.highlightSpan && segmentA.highlightSpan) existing.segmentA.highlightSpan = segmentA.highlightSpan;
      if (!existing.segmentB.highlightSpan && segmentB.highlightSpan) existing.segmentB.highlightSpan = segmentB.highlightSpan;
      if (!existing.segmentA.mentionSpan && segmentA.mentionSpan) existing.segmentA.mentionSpan = segmentA.mentionSpan;
      if (!existing.segmentB.mentionSpan && segmentB.mentionSpan) existing.segmentB.mentionSpan = segmentB.mentionSpan;
      if (!existing.segmentA.sectionId && segmentA.sectionId) {
        existing.segmentA.sectionId = segmentA.sectionId;
        existing.segmentA.sectionLabel = segmentA.sectionLabel;
      }
      if (!existing.segmentB.sectionId && segmentB.sectionId) {
        existing.segmentB.sectionId = segmentB.sectionId;
        existing.segmentB.sectionLabel = segmentB.sectionLabel;
      }
      continue;
    }

    const label = formatObservationLabel(observation, 'Paired passage');
    const rawSim = val.similarity ?? evidence?.similarity;
    const similarity = typeof rawSim === 'number' && Number.isFinite(rawSim)
      ? rawSim
      : null;
    const metaParts = [label];
    if (similarity !== null) {
      metaParts.push(`cosine ${similarity.toFixed(2)}`);
    }
    const rawMentionA = swap ? (val.mention_b ?? evidence?.mention_b) : (val.mention_a ?? evidence?.mention_a);
    const rawMentionB = swap ? (val.mention_a ?? evidence?.mention_a) : (val.mention_b ?? evidence?.mention_b);
    const mentionA = extractMentionText(rawMentionA);
    const mentionB = extractMentionText(rawMentionB);
    if (mentionA && mentionB) {
      metaParts.push(`${mentionA} vs ${mentionB}`);
    }
    const rawContradiction = val.contradiction_prob ?? evidence?.contradiction_prob;
    if (
      typeof rawContradiction === 'number'
      && Number.isFinite(rawContradiction)
      && rawContradiction >= 0
      && rawContradiction <= 1
    ) {
      metaParts.push(`p=${rawContradiction.toFixed(2)}`);
    }
    const anchorSummary = formatSharedAnchors(val.shared_anchors ?? evidence?.shared_anchors);
    if (anchorSummary) {
      metaParts.push(anchorSummary);
    }
    const meta = metaParts.join(' · ');

    byPairKey.set(pairKey, {
      id: kind === 'redundancy'
        ? `${segmentA.nodeId}<->${segmentB.nodeId}:${kind}`
        : `${segmentA.nodeId}<->${segmentB.nodeId}:${kind}:${observation}`,
      kind,
      observation,
      label,
      meta,
      similarity,
      confidence: sig.confidence,
      methodRef: sig.method_ref,
      layer: sig.layer,
      segmentA,
      segmentB,
      sortOrder: [
        Math.min(leftOrder, rightOrder),
        Math.max(leftOrder, rightOrder),
        segmentA.nodeId,
        segmentB.nodeId,
        kind,
        observation,
      ],
    });
  }

  return [...byPairKey.values()]
    .sort((x, y) => (
      x.sortOrder[0] - y.sortOrder[0]
      || x.sortOrder[1] - y.sortOrder[1]
      || x.sortOrder[2].localeCompare(y.sortOrder[2])
      || x.sortOrder[3].localeCompare(y.sortOrder[3])
      || x.sortOrder[4].localeCompare(y.sortOrder[4])
      || x.sortOrder[5].localeCompare(y.sortOrder[5])
    ))
    .map(({ sortOrder: _sortOrder, ...entry }) => entry);
}

/**
 * Format a finite numeric pacing metric/bound concisely (integers exact, floats to 3 sig figs).
 * @param {unknown} raw
 * @returns {string}
 */
function formatPacingNumber(raw) {
  if (typeof raw !== 'number' || !Number.isFinite(raw)) return '';
  if (Number.isInteger(raw)) return String(raw);
  return String(Number(raw.toPrecision(3)));
}

/**
 * Build a concise, strictly objective, non-directive `meta` string for `section_pacing` observations.
 * @param {string} label
 * @param {Record<string, unknown>} val
 * @param {string} metric
 * @param {string} direction
 * @returns {string}
 */
function formatSectionPacingMeta(label, val, metric, direction) {
  const parts = [label];
  const dirPhrase = direction
    ? sanitizeObjectiveText(direction.replace(/[_-]+/g, ' ').replace(/\s+/g, ' '))
    : '';
  const metricDir = [metric, dirPhrase].filter(Boolean).join(' ');

  const obsStr = formatPacingNumber(val.observed);
  const lowStr = formatPacingNumber(val.low_bound);
  const highStr = formatPacingNumber(val.high_bound);
  const nDocs = typeof val.n_docs === 'number' && Number.isFinite(val.n_docs) && val.n_docs > 0
    ? Math.round(val.n_docs)
    : null;

  /** @type {string[]} */
  const details = [];
  if (obsStr && lowStr && highStr) {
    details.push(`observed ${obsStr} vs ${lowStr}–${highStr}`);
  } else if (obsStr) {
    details.push(`observed ${obsStr}`);
  } else if (lowStr && highStr) {
    details.push(`envelope ${lowStr}–${highStr}`);
  }
  if (nDocs !== null) {
    details.push(`n=${nDocs} doc${nDocs === 1 ? '' : 's'}`);
  }

  if (metricDir && details.length > 0) {
    parts.push(`${metricDir} (${details.join(', ')})`);
  } else if (metricDir) {
    parts.push(metricDir);
  } else if (details.length > 0) {
    parts.push(details.join(', '));
  }

  return parts.join(' · ');
}

/**
 * Build a concise, strictly objective, non-directive `meta` string for `source_coverage` observations.
 * @param {string} label
 * @param {Record<string, unknown>} val
 * @returns {string}
 */
function formatSourceCoverageMeta(label, val) {
  const evidence = val.evidence && typeof val.evidence === 'object' && !Array.isArray(val.evidence)
    ? /** @type {Record<string, unknown>} */ (val.evidence)
    : null;
  const parts = [label];
  const factId = sanitizeObjectiveText(val.fact_id ?? evidence?.fact_id);
  const sourceId = sanitizeObjectiveText(val.source_id ?? evidence?.source_id);
  const heading = sanitizeObjectiveText(val.heading ?? evidence?.heading);
  const rawBestSim = val.best_similarity ?? evidence?.best_similarity;
  const bestSim = typeof rawBestSim === 'number' && Number.isFinite(rawBestSim)
    ? rawBestSim
    : null;
  const bestMatchUnitId = sanitizeObjectiveText(val.best_match_unit_id ?? evidence?.best_match_unit_id);
  const rawBestEntail = val.best_entailment ?? evidence?.best_entailment;
  const bestEntail = typeof rawBestEntail === 'number' && Number.isFinite(rawBestEntail)
    ? rawBestEntail
    : null;

  if (factId) parts.push(factId);
  if (sourceId) parts.push(`source ${sourceId}`);
  if (heading) parts.push(heading);
  if (bestSim !== null) {
    parts.push(
      bestMatchUnitId
        ? `best sim ${bestSim.toFixed(2)} (${bestMatchUnitId})`
        : `best sim ${bestSim.toFixed(2)}`,
    );
  } else if (bestMatchUnitId) {
    parts.push(`nearest ${bestMatchUnitId}`);
  }
  if (bestEntail !== null) {
    parts.push(`entailment ${bestEntail.toFixed(2)}`);
  }
  return parts.join(' · ');
}

/**
 * Build a concise, strictly objective, non-directive `meta` string for `mark` observations
 * (G-04 / DS-03 / D-194 / D-197 / I8).
 * @param {string} label
 * @param {Record<string, unknown>} val
 * @param {number} confidence
 * @returns {string}
 */
function formatMarkMeta(label, val, confidence) {
  const parts = [`Mark: ${label}`];
  const prob = typeof val.prob === 'number' && Number.isFinite(val.prob) && val.prob >= 0 && val.prob <= 1
    ? val.prob
    : (typeof confidence === 'number' && Number.isFinite(confidence) && confidence >= 0 && confidence <= 1
      ? confidence
      : null);
  const threshold = typeof val.threshold === 'number' && Number.isFinite(val.threshold) && val.threshold > 0 && val.threshold < 1
    ? val.threshold
    : null;
  if (prob !== null && threshold !== null) {
    parts.push(`p=${prob.toFixed(2)} (threshold ${threshold.toFixed(2)})`);
  } else if (prob !== null) {
    parts.push(`p=${prob.toFixed(2)}`);
  } else if (threshold !== null) {
    parts.push(`threshold ${threshold.toFixed(2)}`);
  }
  const modelKind = sanitizeObjectiveText(val.model_kind);
  const activeSource = sanitizeObjectiveText(val.active_source);
  if (modelKind && activeSource) {
    parts.push(`${modelKind}/${activeSource}`);
  } else if (modelKind) {
    parts.push(modelKind);
  } else if (activeSource) {
    parts.push(activeSource);
  }
  return parts.join(' · ');
}

/**
 * D-192 P1/P3 / G-04 DS-03 marks / D-197 / I8: Extract unpaired, strictly objective descriptive
 * observations (e.g., `contextual_density`, `contextual_restatement`, `section_pacing`,
 * `source_coverage`, `mark`, or any non-paired signal with an objective `value.observation`),
 * deterministically ordered by document block order.
 * @param {Array<{ node_id: string, level: string, kind: string, value: unknown, confidence: number, method_ref: string, layer: 'provisional' | 'confirmed' }>} signals
 * @param {import('prosemirror-model').Node | null} [doc]
 */
export function buildDescriptiveObservations(signals, doc = null) {
  if (!Array.isArray(signals) || signals.length === 0) return [];
  const { blocks, headings } = indexDocBlocks(doc);

  /**
   * @type {Map<string, {
   *   id: string,
   *   nodeId: string,
   *   kind: string,
   *   observation: string,
   *   label: string,
   *   meta: string,
   *   reasons: string[],
   *   confidence: number,
   *   methodRef: string,
   *   layer: 'provisional' | 'confirmed',
   *   sectionId: string,
   *   sectionLabel: string,
   *   text: string,
   *   sortOrder: [number, string, string, string, string, string, string, string],
   * }>}
   */
  const byKey = new Map();

  for (const sig of signals) {
    if (!sig || typeof sig !== 'object') continue;
    if (!sig.value || typeof sig.value !== 'object' || Array.isArray(sig.value)) continue;
    const val = /** @type {Record<string, unknown>} */ (sig.value);

    // Skip paired signals (handled by buildPairedObservations).
    const pairObj = val.pair && typeof val.pair === 'object' && !Array.isArray(val.pair)
      ? /** @type {Record<string, unknown>} */ (val.pair)
      : null;
    if (
      (typeof val.other_node_id === 'string' && val.other_node_id.trim())
      || (typeof val.paired_node_id === 'string' && val.paired_node_id.trim())
      || (pairObj && pairObj.anchor_a && pairObj.anchor_b)
    ) {
      continue;
    }

    const nodeId = typeof sig.node_id === 'string' ? sig.node_id.trim() : '';
    const kind = typeof sig.kind === 'string' ? sig.kind.trim() : '';
    if (!nodeId || !kind) continue;
    if (FORBIDDEN_I8_RE.test(kind) || FORBIDDEN_D197_RE.test(kind)) continue;

    const isKnownDescriptiveKind =
      kind === 'contextual_density'
      || kind === 'contextual_restatement'
      || kind === 'section_pacing'
      || kind === 'source_coverage'
      || kind === 'mark';
    const hasRawObservation = typeof val.observation === 'string' && val.observation.trim().length > 0;
    if (!isKnownDescriptiveKind && !hasRawObservation) continue;

    let markName = '';
    if (kind === 'mark') {
      if (val.present === false) continue;
      markName = sanitizeObjectiveText(val.mark);
      if (!markName) continue;
    }

    const observation = kind === 'mark'
      ? (sanitizeObjectiveText(val.observation) || markName)
      : sanitizeObservation(val.observation, kind, 'descriptive_observation');
    const metric = sanitizeObjectiveText(val.metric);
    const direction = sanitizeObjectiveText(val.direction);
    const sectionType = sanitizeObjectiveText(val.section_type);
    const factId = kind === 'source_coverage' ? sanitizeObjectiveText(val.fact_id) : '';
    const hasMetricAxis = kind === 'section_pacing' || (typeof val.metric === 'string' && val.metric.trim().length > 0);
    const hasFactAxis = kind === 'source_coverage' && factId.length > 0;
    const hasMarkAxis = kind === 'mark';
    const key = hasMarkAxis
      ? `${nodeId}\0${kind}\0${markName}`
      : (hasMetricAxis
        ? `${nodeId}\0${kind}\0${observation}\0${metric}\0${direction}`
        : (hasFactAxis
          ? `${nodeId}\0${kind}\0${observation}\0${factId}`
          : `${nodeId}\0${kind}\0${observation}`));
    if (byKey.has(key)) continue;

    const label = hasMarkAxis
      ? formatObservationLabel(markName, 'Mark observation')
      : formatObservationLabel(observation, 'Descriptive observation');
    let meta;
    if (kind === 'mark') {
      meta = formatMarkMeta(label, val, sig.confidence);
    } else if (kind === 'section_pacing') {
      meta = formatSectionPacingMeta(label, val, metric, direction);
    } else if (kind === 'source_coverage') {
      meta = formatSourceCoverageMeta(label, val);
    } else {
      const wordCount = typeof val.word_count === 'number' && Number.isFinite(val.word_count) && val.word_count > 0
        ? Math.round(val.word_count)
        : null;
      meta = wordCount !== null
        ? `${label} · ${wordCount} word${wordCount === 1 ? '' : 's'}`
        : label;
    }

    /** @type {string[]} */
    const reasons = [];
    const seenReasons = new Set();
    /** @param {unknown} rawReason */
    const pushReason = (rawReason) => {
      const clean = sanitizeObjectiveText(rawReason);
      if (clean && !seenReasons.has(clean)) {
        seenReasons.add(clean);
        reasons.push(clean);
      }
    };
    if (Array.isArray(val.reasons)) {
      for (const rawReason of val.reasons) pushReason(rawReason);
    }
    if (typeof val.message === 'string') {
      pushReason(val.message);
    }
    if (kind === 'source_coverage' && reasons.length === 0) {
      /** @type {string[]} */
      const noteParts = [];
      const sourceId = sanitizeObjectiveText(val.source_id);
      const heading = sanitizeObjectiveText(val.heading);
      const bestSim = typeof val.best_similarity === 'number' && Number.isFinite(val.best_similarity)
        ? val.best_similarity
        : null;
      const bestMatchUnitId = sanitizeObjectiveText(val.best_match_unit_id);
      if (sourceId) noteParts.push(`source ${sourceId}`);
      if (heading) noteParts.push(`heading ${heading}`);
      if (bestSim !== null) {
        noteParts.push(
          bestMatchUnitId
            ? `best similarity ${bestSim.toFixed(2)} (${bestMatchUnitId})`
            : `best similarity ${bestSim.toFixed(2)}`,
        );
      }
      if (noteParts.length > 0) {
        pushReason(noteParts.join(' · '));
      }
    }

    const evidence = val.evidence && typeof val.evidence === 'object' && !Array.isArray(val.evidence)
      ? /** @type {Record<string, unknown>} */ (val.evidence)
      : null;
    const rawFactText = kind === 'source_coverage'
      ? (typeof evidence?.fact_text === 'string' && evidence.fact_text.trim()
        ? evidence.fact_text.trim()
        : (typeof val.fact_text === 'string' && val.fact_text.trim() ? val.fact_text.trim() : ''))
      : '';
    const rawBestEntailment = kind === 'source_coverage' ? (evidence?.best_entailment ?? val.best_entailment) : undefined;
    const bestEntailment = typeof rawBestEntailment === 'number' && Number.isFinite(rawBestEntailment)
      ? rawBestEntailment
      : undefined;
    const rawTopMatches = kind === 'source_coverage' ? (evidence?.top_matches ?? val.top_matches) : undefined;
    const topMatches = Array.isArray(rawTopMatches) ? rawTopMatches : undefined;

    const seg = resolveSegment(
      nodeId,
      rawFactText || val.text || val.self_text,
      val.section_id ?? val.section ?? (sectionType || undefined),
      blocks,
      headings,
    );
    const order = blocks.get(nodeId)?.order ?? blocks.get(stripSentenceSuffix(nodeId))?.order ?? Number.POSITIVE_INFINITY;
    const id = hasMarkAxis
      ? `${nodeId}:${kind}:${markName}`
      : (hasMetricAxis
        ? [nodeId, kind, observation, metric, direction].filter(Boolean).join(':')
        : (hasFactAxis
          ? `${nodeId}:${kind}:${observation}:${factId}`
          : `${nodeId}:${kind}:${observation}`));

    /** @type {any} */
    const entry = {
      id,
      nodeId,
      kind,
      observation,
      label,
      meta,
      reasons,
      confidence: sig.confidence,
      methodRef: sig.method_ref,
      layer: sig.layer,
      sectionId: seg.sectionId,
      sectionLabel: seg.sectionLabel,
      text: rawFactText || seg.text,
      sortOrder: [order, nodeId, kind, observation, metric, direction, factId, markName],
    };
    if (rawFactText) entry.factText = rawFactText;
    if (bestEntailment !== undefined) entry.bestEntailment = bestEntailment;
    if (topMatches !== undefined) entry.topMatches = topMatches;
    byKey.set(key, entry);
  }

  return [...byKey.values()]
    .sort((x, y) => (
      x.sortOrder[0] - y.sortOrder[0]
      || x.sortOrder[1].localeCompare(y.sortOrder[1])
      || x.sortOrder[2].localeCompare(y.sortOrder[2])
      || x.sortOrder[3].localeCompare(y.sortOrder[3])
      || x.sortOrder[4].localeCompare(y.sortOrder[4])
      || x.sortOrder[5].localeCompare(y.sortOrder[5])
      || x.sortOrder[6].localeCompare(y.sortOrder[6])
      || x.sortOrder[7].localeCompare(y.sortOrder[7])
    ))
    .map(({ sortOrder: _sortOrder, ...entry }) => entry);
}

/**
 * Extract a clean, objective move label from a live `move` signal's `value`, skipping
 * cautious/abstained/null/empty values and enforcing I8 and D-197.
 * @param {unknown} rawValue
 * @returns {string}
 */
function extractLiveMoveLabel(rawValue) {
  if (rawValue === null || rawValue === undefined) return '';
  if (typeof rawValue === 'string') {
    const clean = sanitizeObjectiveText(rawValue);
    const lower = clean.toLowerCase();
    if (!clean || lower === 'abstained' || lower === 'cautious') return '';
    return clean;
  }
  if (typeof rawValue === 'object' && !Array.isArray(rawValue)) {
    const obj = /** @type {Record<string, unknown>} */ (rawValue);
    if (obj.abstained === true || obj.cautious === true) return '';
    if (typeof obj.status === 'string') {
      const st = obj.status.trim().toLowerCase();
      if (st === 'abstained' || st === 'cautious') return '';
    }
    for (const key of ['move', 'role', 'label']) {
      if (typeof obj[key] === 'string') {
        const clean = sanitizeObjectiveText(obj[key]);
        const lower = clean.toLowerCase();
        if (clean && lower !== 'abstained' && lower !== 'cautious') return clean;
      }
    }
  }
  return '';
}

/**
 * Map top-level ProseMirror blocks in `doc` by their `attrs.id` (`node_id` -> 0-based block index).
 * @param {import('prosemirror-model').Node | null | undefined} doc
 * @returns {Map<string, number>}
 */
function indexTopLevelBlockIds(doc) {
  /** @type {Map<string, number>} */
  const byId = new Map();
  if (!doc) return byId;
  if (typeof doc.forEach === 'function') {
    let idx = 0;
    doc.forEach((node) => {
      const id = typeof node?.attrs?.id === 'string' ? node.attrs.id.trim() : '';
      if (id && !byId.has(id)) byId.set(id, idx);
      idx += 1;
    });
    return byId;
  }
  if (typeof doc.childCount === 'number' && typeof doc.child === 'function') {
    for (let i = 0; i < doc.childCount; i += 1) {
      const node = doc.child(i);
      const id = typeof node?.attrs?.id === 'string' ? node.attrs.id.trim() : '';
      if (id && !byId.has(id)) byId.set(id, i);
    }
  }
  return byId;
}

/**
 * Count top-level blocks in a ProseMirror doc.
 * @param {import('prosemirror-model').Node | null | undefined} doc
 * @returns {number}
 */
function countTopLevelBlocks(doc) {
  if (!doc) return 0;
  if (typeof doc.childCount === 'number' && Number.isInteger(doc.childCount) && doc.childCount >= 0) {
    return doc.childCount;
  }
  if (typeof doc.forEach === 'function') {
    let count = 0;
    doc.forEach(() => { count += 1; });
    return count;
  }
  return 0;
}

/**
 * Return true when a signal payload is abstained, cautious, null, undefined, or empty.
 * @param {unknown} rawValue
 * @returns {boolean}
 */
function isAbstainedOrEmptyValue(rawValue) {
  if (rawValue === null || rawValue === undefined) return true;
  if (typeof rawValue === 'string') {
    const clean = sanitizeObjectiveText(rawValue);
    const lower = clean.toLowerCase();
    return !clean || lower === 'abstained' || lower === 'cautious';
  }
  if (typeof rawValue === 'object' && !Array.isArray(rawValue)) {
    const obj = /** @type {Record<string, unknown>} */ (rawValue);
    if (obj.abstained === true || obj.cautious === true) return true;
    if (typeof obj.status === 'string') {
      const st = obj.status.trim().toLowerCase();
      if (st === 'abstained' || st === 'cautious') return true;
    }
    const keys = Object.keys(obj);
    if (keys.length === 0) return true;
    // Reject objects whose primary descriptive text field contains forbidden I8/D-197 vocabulary.
    for (const key of ['feature', 'label', 'observation']) {
      if (typeof obj[key] === 'string' && !sanitizeObjectiveText(obj[key])) return true;
    }
  }
  return false;
}

/**
 * OV-01 / OV-03 / IN-01 / I3 / I4 / I8 / D-197: Convert normalized live `move` signals into
 * deterministic top-level block-move entries suitable for Overview (`refreshOverview`) and
 * Inspector (`mountInspector`).
 * Duplicate signals for the same block resolve deterministically: `confirmed` > `provisional`,
 * then higher `confidence`, then ASCII `<` on `move`.
 * @param {Array<{ node_id: string, level?: string, kind: string, value: unknown, confidence: number, method_ref: string, layer: 'provisional' | 'confirmed' }>} signals
 * @param {import('prosemirror-model').Node | null | undefined} doc
 * @returns {Array<{ block: number, move: string, confidence: number, layer: 'provisional' | 'confirmed', method_ref: string, overlay: 'moves', level: 'paragraph' }>}
 */
export function buildLiveBlockMoves(signals, doc) {
  if (!Array.isArray(signals) || signals.length === 0 || !doc) return [];
  const blockById = indexTopLevelBlockIds(doc);
  if (blockById.size === 0) return [];

  /** @param {'provisional' | 'confirmed'} layer */
  const layerRank = (layer) => (layer === 'confirmed' ? 2 : 1);

  /** @type {Map<number, { block: number, move: string, confidence: number, layer: 'provisional' | 'confirmed', method_ref: string, overlay: 'moves', level: 'paragraph' }>} */
  const byBlock = new Map();

  for (const sig of signals) {
    if (!sig || typeof sig !== 'object' || Array.isArray(sig)) continue;
    const kind = typeof sig.kind === 'string' ? sig.kind.trim() : '';
    if (kind !== 'move') continue;

    if (sig.level !== undefined && sig.level !== null) {
      if (typeof sig.level !== 'string') continue;
      const lvl = sig.level.trim();
      if (lvl !== '' && lvl !== 'paragraph') continue;
    }

    const nodeId = typeof sig.node_id === 'string' ? sig.node_id.trim() : '';
    if (!nodeId) continue;
    const block = blockById.get(nodeId) ?? blockById.get(stripSentenceSuffix(nodeId));
    if (block === undefined) continue;

    if (typeof sig.confidence !== 'number' || !Number.isFinite(sig.confidence) || sig.confidence < 0 || sig.confidence > 1) {
      continue;
    }
    if (typeof sig.layer !== 'string' || !VALID_LAYERS.has(sig.layer)) continue;
    const methodRef = typeof sig.method_ref === 'string' ? sig.method_ref.trim() : '';
    if (!methodRef) continue;

    const move = extractLiveMoveLabel(sig.value);
    if (!move) continue;

    /** @type {{ block: number, move: string, confidence: number, layer: 'provisional' | 'confirmed', method_ref: string, overlay: 'moves', level: 'paragraph' }} */
    const candidate = {
      block,
      move,
      confidence: sig.confidence,
      layer: /** @type {'provisional' | 'confirmed'} */ (sig.layer),
      method_ref: methodRef,
      overlay: 'moves',
      level: 'paragraph',
    };

    const existing = byBlock.get(block);
    if (!existing) {
      byBlock.set(block, candidate);
      continue;
    }
    const rankDiff = layerRank(candidate.layer) - layerRank(existing.layer);
    if (
      rankDiff > 0
      || (rankDiff === 0 && candidate.confidence > existing.confidence)
      || (rankDiff === 0 && candidate.confidence === existing.confidence && candidate.move < existing.move)
    ) {
      byBlock.set(block, candidate);
    }
  }

  return [...byBlock.values()].sort((a, b) => a.block - b.block);
}

/**
 * RE-09 / RE-10 / RE-11 / RE-14 / I3 / I4 / I8 / D-197: Filter normalized live non-move signals
 * to those matching `(on, overlay, granularity)`, skipping abstained/cautious/null/empty signals
 * and returning clean signal records with no computed colours.
 * @param {unknown} signals
 * @param {{ on?: boolean, overlay?: string, granularity?: string }} [opts]
 * @returns {Array<{ node_id: string, kind: string, overlay: string, level: string, confidence: number, method_ref: string, layer: 'provisional' | 'confirmed', fit?: string }>}
 */
export function filterLiveNonMoveSignals(signals, { on = true, overlay = 'moves', granularity = 'paragraph' } = {}) {
  if (!on || overlay === 'moves' || !Array.isArray(signals)) return [];
  if (typeof overlay !== 'string' || !VALID_OVERLAYS.has(overlay)) return [];
  if (typeof granularity !== 'string' || !VALID_GRANULARITIES.has(granularity)) return [];

  /** @type {Array<{ node_id: string, kind: string, overlay: string, level: string, confidence: number, method_ref: string, layer: 'provisional' | 'confirmed', fit?: string }>} */
  const out = [];
  for (const raw of signals) {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) continue;
    const s = /** @type {Record<string, unknown>} */ (raw);
    if (s.abstained === true || s.cautious === true) continue;

    const nodeId = typeof s.node_id === 'string' ? s.node_id.trim() : '';
    if (!nodeId) continue;

    const kind = typeof s.kind === 'string' ? s.kind.trim() : '';
    if (!kind || kind === 'move') continue;
    if (FORBIDDEN_I8_RE.test(kind) || FORBIDDEN_D197_RE.test(kind)) continue;

    const rawOverlay = s.overlay !== undefined && s.overlay !== null ? s.overlay : kind;
    if (typeof rawOverlay !== 'string') continue;
    const sigOverlay = rawOverlay.trim();
    if (!VALID_OVERLAYS.has(sigOverlay) || sigOverlay === 'moves' || sigOverlay !== overlay) continue;

    let sigLevel = 'paragraph';
    if (s.level !== undefined && s.level !== null) {
      if (typeof s.level !== 'string') continue;
      const trimmedLevel = s.level.trim();
      if (trimmedLevel) sigLevel = trimmedLevel;
    }
    if (!VALID_GRANULARITIES.has(sigLevel) || sigLevel !== granularity) continue;

    if (typeof s.confidence !== 'number' || !Number.isFinite(s.confidence) || s.confidence < 0 || s.confidence > 1) {
      continue;
    }
    if (typeof s.layer !== 'string' || !VALID_LAYERS.has(s.layer)) continue;
    const methodRef = typeof s.method_ref === 'string' ? s.method_ref.trim() : '';
    if (!methodRef) continue;

    if (isAbstainedOrEmptyValue(s.value)) continue;

    /** @type {{ node_id: string, kind: string, overlay: string, level: string, confidence: number, method_ref: string, layer: 'provisional' | 'confirmed', fit?: string }} */
    const entry = {
      node_id: nodeId,
      kind,
      overlay: sigOverlay,
      level: sigLevel,
      confidence: s.confidence,
      method_ref: methodRef,
      layer: /** @type {'provisional' | 'confirmed'} */ (s.layer),
    };
    if (typeof s.fit === 'string' && VALID_FITS.has(s.fit.trim())) {
      entry.fit = s.fit.trim();
    }
    out.push(entry);
  }
  return out;
}

/**
 * IN-03 / I3 / I4 / I8 / D-197: Extract valid live `support` signals into deterministic records
 * compatible with `supportEvidence(flags, block)` in `editor/src/inspector.js`.
 * @param {unknown} signals
 * @param {import('prosemirror-model').Node | null | undefined} doc
 * @returns {Array<{ block: number, candidates: Array<{ block: number, score: number, excerpt?: string }> }>}
 */
export function buildLiveSupportFlags(signals, doc) {
  if (!Array.isArray(signals) || signals.length === 0 || !doc) return [];
  const blockById = indexTopLevelBlockIds(doc);
  const blockCount = countTopLevelBlocks(doc);
  if (blockById.size === 0 || blockCount === 0) return [];

  /** @param {'provisional' | 'confirmed'} layer */
  const layerRank = (layer) => (layer === 'confirmed' ? 2 : 1);

  /** @type {Map<number, { block: number, candidates: Array<{ block: number, score: number, excerpt?: string }>, layer: 'provisional' | 'confirmed', confidence: number }>} */
  const byBlock = new Map();

  for (const raw of signals) {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) continue;
    const sig = /** @type {Record<string, unknown>} */ (raw);
    if (sig.abstained === true || sig.cautious === true) continue;

    const kind = typeof sig.kind === 'string' ? sig.kind.trim() : '';
    if (kind !== 'support') continue;

    if (sig.level !== undefined && sig.level !== null) {
      if (typeof sig.level !== 'string') continue;
      const lvl = sig.level.trim();
      if (lvl !== '' && lvl !== 'paragraph') continue;
    }

    const nodeId = typeof sig.node_id === 'string' ? sig.node_id.trim() : '';
    if (!nodeId) continue;
    const block = blockById.get(nodeId) ?? blockById.get(stripSentenceSuffix(nodeId));
    if (block === undefined) continue;

    if (typeof sig.confidence !== 'number' || !Number.isFinite(sig.confidence) || sig.confidence < 0 || sig.confidence > 1) {
      continue;
    }
    if (typeof sig.layer !== 'string' || !VALID_LAYERS.has(sig.layer)) continue;
    const methodRef = typeof sig.method_ref === 'string' ? sig.method_ref.trim() : '';
    if (!methodRef) continue;

    const val = sig.value;
    if (val === null || val === undefined) continue;

    /** @type {unknown[] | null} */
    let rawCandidates = null;
    if (Array.isArray(val)) {
      rawCandidates = val;
    } else if (typeof val === 'object') {
      const obj = /** @type {Record<string, unknown>} */ (val);
      if (obj.abstained === true || obj.cautious === true) continue;
      if (typeof obj.status === 'string') {
        const st = obj.status.trim().toLowerCase();
        if (st === 'abstained' || st === 'cautious') continue;
      }
      if (Array.isArray(obj.candidates)) rawCandidates = obj.candidates;
    }
    if (rawCandidates === null) continue;

    /** @type {Map<number, { block: number, score: number, excerpt?: string }>} */
    const candByBlock = new Map();
    for (const rc of rawCandidates) {
      if (!rc || typeof rc !== 'object' || Array.isArray(rc)) continue;
      const c = /** @type {Record<string, unknown>} */ (rc);

      /** @type {number | undefined} */
      let candBlock;
      if (typeof c.node_id === 'string' && c.node_id.trim()) {
        const cid = c.node_id.trim();
        candBlock = blockById.get(cid) ?? blockById.get(stripSentenceSuffix(cid));
      } else if (Number.isInteger(c.block) && /** @type {number} */ (c.block) >= 0 && /** @type {number} */ (c.block) < blockCount) {
        candBlock = /** @type {number} */ (c.block);
      }
      if (candBlock === undefined) continue;

      const rawScore = c.similarity !== undefined
        ? c.similarity
        : (c.score !== undefined ? c.score : c.confidence);
      if (typeof rawScore !== 'number' || !Number.isFinite(rawScore) || rawScore < 0 || rawScore > 1) {
        continue;
      }

      /** @type {{ block: number, score: number, excerpt?: string }} */
      const item = { block: candBlock, score: rawScore };
      if (typeof c.excerpt === 'string') {
        const cleanExcerpt = sanitizeObjectiveText(c.excerpt);
        if (cleanExcerpt) item.excerpt = cleanExcerpt;
      }

      const prevCand = candByBlock.get(candBlock);
      if (!prevCand || item.score > prevCand.score) {
        candByBlock.set(candBlock, item);
      }
    }

    const candidates = [...candByBlock.values()].sort((a, b) => b.score - a.score || a.block - b.block);
    const layer = /** @type {'provisional' | 'confirmed'} */ (sig.layer);
    const existing = byBlock.get(block);
    if (!existing) {
      byBlock.set(block, { block, candidates, layer, confidence: sig.confidence });
      continue;
    }
    const rankDiff = layerRank(layer) - layerRank(existing.layer);
    if (rankDiff > 0 || (rankDiff === 0 && sig.confidence > existing.confidence)) {
      byBlock.set(block, { block, candidates, layer, confidence: sig.confidence });
    }
  }

  return [...byBlock.values()]
    .sort((a, b) => a.block - b.block)
    .map(({ block, candidates }) => ({ block, candidates }));
}

/**
 * IN-04 / I3 / I4 / I8 / D-197: Extract valid live `register` signals into deterministic records
 * compatible with `registerFlag(flags, block)` in `editor/src/inspector.js`.
 * Duplicate signals for the same block resolve deterministically: `confirmed` > `provisional`,
 * then higher `confidence`, then ASCII `<` on `feature`.
 * @param {unknown} signals
 * @param {import('prosemirror-model').Node | null | undefined} doc
 * @returns {Array<{ block: number, feature: string, note?: string, distance?: number }>}
 */
export function buildLiveRegisterFlags(signals, doc) {
  if (!Array.isArray(signals) || signals.length === 0 || !doc) return [];
  const blockById = indexTopLevelBlockIds(doc);
  if (blockById.size === 0) return [];

  /** @param {'provisional' | 'confirmed'} layer */
  const layerRank = (layer) => (layer === 'confirmed' ? 2 : 1);

  /** @type {Map<number, { block: number, feature: string, note?: string, distance?: number, layer: 'provisional' | 'confirmed', confidence: number }>} */
  const byBlock = new Map();

  for (const raw of signals) {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) continue;
    const sig = /** @type {Record<string, unknown>} */ (raw);
    if (sig.abstained === true || sig.cautious === true) continue;

    const kind = typeof sig.kind === 'string' ? sig.kind.trim() : '';
    if (kind !== 'register') continue;

    if (sig.level !== undefined && sig.level !== null) {
      if (typeof sig.level !== 'string') continue;
      const lvl = sig.level.trim();
      if (lvl !== '' && lvl !== 'paragraph') continue;
    }

    const nodeId = typeof sig.node_id === 'string' ? sig.node_id.trim() : '';
    if (!nodeId) continue;
    const block = blockById.get(nodeId) ?? blockById.get(stripSentenceSuffix(nodeId));
    if (block === undefined) continue;

    if (typeof sig.confidence !== 'number' || !Number.isFinite(sig.confidence) || sig.confidence < 0 || sig.confidence > 1) {
      continue;
    }
    if (typeof sig.layer !== 'string' || !VALID_LAYERS.has(sig.layer)) continue;
    const methodRef = typeof sig.method_ref === 'string' ? sig.method_ref.trim() : '';
    if (!methodRef) continue;

    const val = sig.value;
    if (val === null || val === undefined) continue;

    let feature = '';
    /** @type {string | undefined} */
    let note;
    /** @type {number | undefined} */
    let distance;

    if (typeof val === 'string') {
      const clean = sanitizeObjectiveText(val);
      const lower = clean.toLowerCase();
      if (!clean || lower === 'abstained' || lower === 'cautious') continue;
      feature = clean;
    } else if (typeof val === 'object' && !Array.isArray(val)) {
      const obj = /** @type {Record<string, unknown>} */ (val);
      if (obj.abstained === true || obj.cautious === true) continue;
      if (typeof obj.status === 'string') {
        const st = obj.status.trim().toLowerCase();
        if (st === 'abstained' || st === 'cautious') continue;
      }
      const rawFeature = obj.feature ?? obj.label ?? obj.observation;
      const cleanFeature = sanitizeObjectiveText(rawFeature);
      const lower = cleanFeature.toLowerCase();
      if (!cleanFeature || lower === 'abstained' || lower === 'cautious') continue;
      feature = cleanFeature;

      if (typeof obj.note === 'string') {
        const cleanNote = sanitizeObjectiveText(obj.note);
        if (cleanNote) note = cleanNote;
      }
      if (typeof obj.distance === 'number' && Number.isFinite(obj.distance) && obj.distance >= 0 && obj.distance <= 1) {
        distance = obj.distance;
      }
    } else {
      continue;
    }

    const layer = /** @type {'provisional' | 'confirmed'} */ (sig.layer);
    const existing = byBlock.get(block);
    if (!existing) {
      byBlock.set(block, { block, feature, note, distance, layer, confidence: sig.confidence });
      continue;
    }
    const rankDiff = layerRank(layer) - layerRank(existing.layer);
    if (
      rankDiff > 0
      || (rankDiff === 0 && sig.confidence > existing.confidence)
      || (rankDiff === 0 && sig.confidence === existing.confidence && feature < existing.feature)
    ) {
      byBlock.set(block, { block, feature, note, distance, layer, confidence: sig.confidence });
    }
  }

  return [...byBlock.values()]
    .sort((a, b) => a.block - b.block)
    .map(({ block, feature, note, distance }) => {
      /** @type {{ block: number, feature: string, note?: string, distance?: number }} */
      const out = { block, feature };
      if (note !== undefined) out.note = note;
      if (distance !== undefined) out.distance = distance;
      return out;
    });
}

/**
 * Extract the canonical unordered pair key of a `redundancy` signal, supporting `stw.signal/v2`
 * `value.pair.{anchor_a, anchor_b}`, legacy `value.{other_node_id, paired_node_id, peer_node_id}`,
 * and `meta.{peer_node_id, paired_node_id}`.
 * @param {Record<string, unknown>} sig
 * @returns {string}
 */
function redundancyPairKeyOf(sig) {
  const val = sig.value && typeof sig.value === 'object' && !Array.isArray(sig.value)
    ? /** @type {Record<string, unknown>} */ (sig.value)
    : null;
  const pairObj = val?.pair && typeof val.pair === 'object' && !Array.isArray(val.pair)
    ? /** @type {Record<string, unknown>} */ (val.pair)
    : null;
  const anchorA = pairObj?.anchor_a && typeof pairObj.anchor_a === 'object' && !Array.isArray(pairObj.anchor_a)
    ? /** @type {Record<string, unknown>} */ (pairObj.anchor_a)
    : null;
  const anchorB = pairObj?.anchor_b && typeof pairObj.anchor_b === 'object' && !Array.isArray(pairObj.anchor_b)
    ? /** @type {Record<string, unknown>} */ (pairObj.anchor_b)
    : null;
  if (anchorA && anchorB) {
    return makePairKey(stripSentenceSuffix(anchorA.node_id), stripSentenceSuffix(anchorB.node_id));
  }
  const meta = sig.meta && typeof sig.meta === 'object' && !Array.isArray(sig.meta)
    ? /** @type {Record<string, unknown>} */ (sig.meta)
    : null;
  const peer = val?.other_node_id
    ?? val?.paired_node_id
    ?? val?.peer_node_id
    ?? meta?.peer_node_id
    ?? meta?.paired_node_id;
  return makePairKey(stripSentenceSuffix(sig.node_id), stripSentenceSuffix(peer));
}

/**
 * RD-03: Drop only `redundancy` signals whose unordered `{node_id, peer_node_id}` is in
 * `suppressedPairs` (a `Set<string>` of `makePairKey` keys or an iterable of `[first, second]` tuples),
 * leaving all non-redundancy signals and non-suppressed redundancy signals untouched.
 * Production caller: `editor/demo/app.js`.
 * @template T
 * @param {T[]} signals
 * @param {Iterable<string | readonly [string, string]> | null | undefined} suppressedPairs
 * @returns {T[]}
 */
export function filterSuppressedRedundancy(signals, suppressedPairs) {
  if (!Array.isArray(signals) || signals.length === 0) return [];
  if (!suppressedPairs) return [...signals];

  /** @type {Set<string>} */
  const keys = new Set();
  for (const item of suppressedPairs) {
    if (typeof item === 'string') {
      if (item) {
        keys.add(item);
        const sep = item.indexOf('\0');
        if (sep > 0) {
          const normalized = makePairKey(
            stripSentenceSuffix(item.slice(0, sep)),
            stripSentenceSuffix(item.slice(sep + 1)),
          );
          if (normalized) keys.add(normalized);
        }
      }
    } else if (Array.isArray(item) && item.length === 2) {
      const k = makePairKey(stripSentenceSuffix(item[0]), stripSentenceSuffix(item[1]));
      if (k) keys.add(k);
    }
  }
  if (keys.size === 0) return [...signals];

  return signals.filter((raw) => {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return true;
    const sig = /** @type {Record<string, unknown>} */ (raw);
    if (sig.kind !== 'redundancy') return true;
    const key = redundancyPairKeyOf(sig);
    return !key || !keys.has(key);
  });
}

/**
 * Strictly XSS-safe `<mark>` renderer for a paired segment's surrounding paragraph context
 * (`document.createTextNode` + `document.createElement('mark')` + `textContent`; ZERO `innerHTML`).
 * @param {Document} doc
 * @param {HTMLElement} container
 * @param {ReturnType<typeof buildPairedObservations>[number]['segmentA']} seg
 */
function renderPairedSegmentParagraph(doc, container, seg) {
  const contextText = seg.contextText || seg.sentenceText || seg.text || '';
  if (!contextText) {
    container.textContent = '(passage text unavailable)';
    return;
  }
  /** @type {[number, number] | null} */
  let range = null;
  if (
    Array.isArray(seg.highlightSpan)
    && seg.highlightSpan.length === 2
    && seg.highlightSpan[0] >= 0
    && seg.highlightSpan[1] > seg.highlightSpan[0]
    && seg.highlightSpan[1] <= contextText.length
  ) {
    range = [seg.highlightSpan[0], seg.highlightSpan[1]];
  } else if (
    Array.isArray(seg.mentionSpan)
    && seg.mentionSpan.length === 2
    && seg.mentionSpan[0] >= 0
    && seg.mentionSpan[1] > seg.mentionSpan[0]
    && seg.mentionSpan[1] <= contextText.length
  ) {
    range = [seg.mentionSpan[0], seg.mentionSpan[1]];
  } else if (seg.sentenceText && seg.sentenceText.length > 0 && seg.sentenceText.length <= contextText.length) {
    const idx = contextText.indexOf(seg.sentenceText);
    if (idx >= 0) range = [idx, idx + seg.sentenceText.length];
  }

  if (!range) {
    container.textContent = contextText;
    return;
  }
  const [start, end] = range;
  const frag = doc.createDocumentFragment();
  if (start > 0) frag.append(doc.createTextNode(contextText.slice(0, start)));
  const mark = doc.createElement('mark');
  mark.className = 'paired-signal-mark';
  mark.textContent = contextText.slice(start, end);
  frag.append(mark);
  if (end < contextText.length) frag.append(doc.createTextNode(contextText.slice(end)));
  container.replaceChildren(frag);
}

/**
 * RD-03: Normalize an iterable of suppressed redundancy pairs (`{ first, second, label? }`,
 * `[first, second]`, or canonical `makePairKey` `"a\0b"` strings) into deduplicated,
 * deterministically sorted entries with I8/D-197-sanitized display labels.
 * Unwired from `editor/demo/app.js` by design until the follow-up `RD-03` app-wiring lane
 * runs after `R313/A890`.
 * @param {Iterable<string | readonly [string, string] | { first: string, second: string, label?: string }> | null | undefined} suppressedPairs
 * @returns {Array<{ key: string, first: string, second: string, label: string }>}
 */
export function normalizeSuppressedEntries(suppressedPairs) {
  if (!suppressedPairs || typeof suppressedPairs === 'string') return [];
  if (typeof /** @type {any} */ (suppressedPairs)[Symbol.iterator] !== 'function') return [];

  /** @type {Map<string, { key: string, first: string, second: string, customLabel: string }>} */
  const byKey = new Map();
  for (const item of suppressedPairs) {
    /** @type {unknown} */
    let rawFirst;
    /** @type {unknown} */
    let rawSecond;
    /** @type {unknown} */
    let rawLabel;

    if (typeof item === 'string') {
      const parts = item.split('\0');
      if (parts.length !== 2) continue;
      [rawFirst, rawSecond] = parts;
    } else if (Array.isArray(item)) {
      if (item.length !== 2) continue;
      [rawFirst, rawSecond] = item;
    } else if (item && typeof item === 'object') {
      const obj = /** @type {Record<string, unknown>} */ (item);
      rawFirst = obj.first;
      rawSecond = obj.second;
      rawLabel = obj.label;
    } else {
      continue;
    }

    const key = makePairKey(rawFirst, rawSecond);
    if (!key) continue;
    const [first, second] = key.split('\0');
    const cleanLabel = sanitizeObjectiveText(rawLabel);

    const existing = byKey.get(key);
    if (!existing) {
      byKey.set(key, { key, first, second, customLabel: cleanLabel });
    } else if (!existing.customLabel && cleanLabel) {
      existing.customLabel = cleanLabel;
    }
  }

  return [...byKey.values()]
    .sort((a, b) => (a.key < b.key ? -1 : a.key > b.key ? 1 : 0))
    .map(({ key, first, second, customLabel }) => ({
      key,
      first,
      second,
      label: customLabel || `${first} ↔ ${second}`,
    }));
}

/**
 * LY-01 / D-198 / D-199 / D-197 / RD-03: Render side-by-side paired observation cards into `mount`.
 * When an observation has `kind === 'redundancy'` and `onSuppressPair` is provided, renders a quiet,
 * non-directive `"Mark intentional"` button (`data-suppress-pair`, `type="button"`) calling
 * `onSuppressPair({ first, second })`.
 * When `suppressedPairs` is non-empty and `onUnsuppressPair` is provided, appends a quiet,
 * collapsed-by-default `<details class="paired-suppressed-details">` section allowing the writer
 * to restore marked pairs via `"Show again"`, keeping `mount` visible even when `pairs` is empty.
 * Note: `suppressedPairs`/`onUnsuppressPair` are unwired from `editor/demo/app.js` by design until
 * the follow-up `RD-03` app-wiring lane runs after `R313/A890`.
 * Production caller: `editor/demo/app.js`.
 * @param {HTMLElement | null} mount
 * @param {ReturnType<typeof buildPairedObservations>} pairs
 * @param {{
 *   document?: Document,
 *   onHighlight?: (pair: ReturnType<typeof buildPairedObservations>[number] | null) => void,
 *   onJump?: (pair: ReturnType<typeof buildPairedObservations>[number], nodeId: string) => void,
 *   onSuppressPair?: (pair: { first: string, second: string }) => void,
 *   suppressedPairs?: Iterable<string | readonly [string, string] | { first: string, second: string, label?: string }> | null,
 *   onUnsuppressPair?: (pair: { first: string, second: string }) => void,
 * }} [opts]
 */
export function renderPairedPanel(mount, pairs, opts = {}) {
  if (!mount) return;
  const doc = opts.document ?? mount.ownerDocument ?? globalThis.document;
  const activePairs = Array.isArray(pairs) ? pairs : [];
  const suppressedEntries = typeof opts.onUnsuppressPair === 'function'
    ? normalizeSuppressedEntries(opts.suppressedPairs)
    : [];

  if (activePairs.length === 0 && suppressedEntries.length === 0) {
    opts.onHighlight?.(null);
    mount.replaceChildren();
    mount.hidden = true;
    return;
  }

  /** @type {Node[]} */
  const children = [];

  if (activePairs.length > 0) {
    const heading = doc.createElement('h3');
    heading.className = 'paired-signals-heading';
    heading.textContent = `Paired passages (${activePairs.length})`;
    children.push(heading);

    for (const pair of activePairs) {
      const card = doc.createElement('article');
      card.className = 'paired-signal-card';
      card.dataset.pairId = pair.id;
      card.tabIndex = 0;

      if (typeof opts.onHighlight === 'function') {
        card.addEventListener('mouseenter', () => opts.onHighlight?.(pair));
        card.addEventListener('focusin', () => opts.onHighlight?.(pair));
        card.addEventListener('click', () => opts.onHighlight?.(pair));
        card.addEventListener('mouseleave', () => {
          if (!card.contains(doc.activeElement)) opts.onHighlight?.(null);
        });
        card.addEventListener('focusout', (event) => {
          const next = /** @type {Node | null} */ (event.relatedTarget);
          if (!next || !card.contains(next)) opts.onHighlight?.(null);
        });
      }

      const header = doc.createElement('div');
      header.className = 'paired-signal-header';

      const meta = doc.createElement('p');
      meta.className = 'paired-signal-meta';
      meta.textContent = pair.meta;
      header.append(meta);

      if (pair.kind === 'redundancy' && typeof opts.onSuppressPair === 'function') {
        const btn = doc.createElement('button');
        btn.type = 'button';
        btn.className = 'paired-signal-suppress';
        btn.dataset.suppressPair = makePairKey(pair.segmentA.nodeId, pair.segmentB.nodeId);
        btn.textContent = 'Mark intentional';
        btn.addEventListener('click', (event) => {
          event.stopPropagation();
          opts.onSuppressPair?.({ first: pair.segmentA.nodeId, second: pair.segmentB.nodeId });
        });
        header.append(btn);
      }

      const segs = doc.createElement('div');
      segs.className = 'paired-signal-segments';

      for (const [tag, seg] of /** @type {const} */ ([['Passage A', pair.segmentA], ['Passage B', pair.segmentB]])) {
        const box = doc.createElement('div');
        box.className = 'paired-signal-segment';
        box.dataset.nodeId = seg.nodeId;

        const jump = doc.createElement('button');
        jump.type = 'button';
        jump.className = 'paired-signal-jump';
        jump.textContent = `${tag} — ${seg.sectionLabel}`;
        jump.addEventListener('click', () => {
          opts.onHighlight?.(pair);
          opts.onJump?.(pair, seg.nodeId);
        });

        const body = doc.createElement('p');
        body.className = 'paired-signal-text';
        renderPairedSegmentParagraph(doc, body, seg);

        box.append(jump, body);
        segs.append(box);
      }

      card.append(header, segs);
      children.push(card);
    }
  } else {
    opts.onHighlight?.(null);
  }

  if (suppressedEntries.length > 0 && typeof opts.onUnsuppressPair === 'function') {
    const details = doc.createElement('details');
    details.className = 'paired-suppressed-details';

    const summary = doc.createElement('summary');
    summary.className = 'paired-suppressed-summary';
    summary.textContent = `Marked intentional (${suppressedEntries.length})`;
    details.append(summary);

    const list = doc.createElement('ul');
    list.className = 'paired-suppressed-list';

    for (const entry of suppressedEntries) {
      const li = doc.createElement('li');
      li.className = 'paired-suppressed-item';

      const labelSpan = doc.createElement('span');
      labelSpan.className = 'paired-suppressed-label';
      labelSpan.textContent = entry.label;

      const btn = doc.createElement('button');
      btn.type = 'button';
      btn.className = 'paired-signal-unsuppress';
      btn.dataset.unsuppressPair = entry.key;
      btn.textContent = 'Show again';
      btn.addEventListener('click', (event) => {
        event.stopPropagation();
        opts.onUnsuppressPair?.({ first: entry.first, second: entry.second });
      });

      li.append(labelSpan, btn);
      list.append(li);
    }

    details.append(list);
    children.push(details);
  }

  mount.replaceChildren(...children);
  mount.hidden = false;
}

// RE-02: default document-position margin around the visible viewport window (mirrors editor/src/decorations.js).
const DEFAULT_LIVE_VIEWPORT_MARGIN = 2000;

/**
 * RE-02: structural equality for live viewport windows `{ from, to, margin } | null | undefined`.
 * Production caller: `editor/demo/app.js`.
 * @param {{ from: number, to: number, margin: number } | null | undefined} a
 * @param {{ from: number, to: number, margin: number } | null | undefined} b
 * @returns {boolean}
 */
export function viewportsEqual(a, b) {
  if (a === b) return true;
  if (!a || !b) return false;
  return a.from === b.from && a.to === b.to && a.margin === b.margin;
}

/**
 * RE-02: compute the visible ProseMirror document position range `{ from, to, margin }` for `view`
 * bounded by `win.innerHeight` and `view.dom.getBoundingClientRect()`, clamped to `[0, doc.content.size]`.
 * Returns `null` cleanly when layout or coordinates are unavailable (e.g. jsdom or zero-size rect)
 * so non-layout callers seamlessly fall back to whole-document decorations.
 * Production caller: `editor/demo/app.js`.
 * @param {any} view
 * @param {{ innerHeight?: number } | null | undefined} [win]
 * @param {number} [margin]
 * @returns {{ from: number, to: number, margin: number } | null}
 */
export function computeVisibleDocViewport(view, win = globalThis.window, margin = DEFAULT_LIVE_VIEWPORT_MARGIN) {
  if (
    !view
    || !view.state
    || !view.state.doc
    || !view.state.doc.content
    || !view.dom
    || typeof view.posAtCoords !== 'function'
    || typeof view.dom.getBoundingClientRect !== 'function'
  ) {
    return null;
  }
  const innerHeight = win && typeof win.innerHeight === 'number' && Number.isFinite(win.innerHeight)
    ? win.innerHeight
    : 0;
  if (innerHeight <= 0) return null;

  let rect;
  try {
    rect = view.dom.getBoundingClientRect();
  } catch {
    return null;
  }
  if (
    !rect
    || typeof rect.width !== 'number'
    || typeof rect.height !== 'number'
    || !Number.isFinite(rect.width)
    || !Number.isFinite(rect.height)
    || rect.width <= 0
    || rect.height <= 0
  ) {
    return null;
  }

  const safeMargin = typeof margin === 'number' && Number.isInteger(margin) && margin >= 0
    ? margin
    : DEFAULT_LIVE_VIEWPORT_MARGIN;
  const docSize = typeof view.state.doc.content.size === 'number' && Number.isFinite(view.state.doc.content.size)
    ? Math.max(0, Math.trunc(view.state.doc.content.size))
    : 0;

  const visibleTop = Math.max(rect.top, 0);
  const visibleBottom = Math.min(rect.bottom, innerHeight);
  const minY = rect.top;
  const maxY = Math.max(rect.top, rect.bottom - 1);
  const topY = Math.min(Math.max(visibleTop + 1, minY), maxY);
  const bottomY = Math.max(topY, Math.min(Math.max(visibleBottom - 1, minY), maxY));
  const probeX = rect.left + Math.min(rect.width / 2, Math.max(1, rect.width - 1));

  let topHit = null;
  let bottomHit = null;
  try {
    topHit = view.posAtCoords({ left: probeX, top: topY });
    bottomHit = view.posAtCoords({ left: probeX, top: bottomY });
  } catch {
    return null;
  }

  const topPos = topHit && typeof topHit.pos === 'number' && Number.isFinite(topHit.pos) ? topHit.pos : null;
  const bottomPos = bottomHit && typeof bottomHit.pos === 'number' && Number.isFinite(bottomHit.pos) ? bottomHit.pos : null;
  if (topPos === null && bottomPos === null) return null;

  const rawFrom = topPos !== null ? topPos : /** @type {number} */ (bottomPos);
  const rawTo = bottomPos !== null ? bottomPos : /** @type {number} */ (topPos);
  const from = Math.max(0, Math.min(docSize, Math.trunc(Math.min(rawFrom, rawTo))));
  const to = Math.max(from, Math.min(docSize, Math.trunc(Math.max(rawFrom, rawTo))));
  return { from, to, margin: safeMargin };
}

/**
 * Map a block node's plain text characters to ProseMirror document positions.
 * @param {import('prosemirror-model').Node} node
 * @param {number} offset
 * @returns {{ text: string, pos: number[] }}
 */
function mapBlockCharPositions(node, offset) {
  let text = '';
  /** @type {number[]} */
  const pos = [];
  node.descendants((child, p) => {
    if (child.isText && child.text) {
      for (let k = 0; k < child.text.length; k += 1) {
        pos.push(offset + 1 + p + k);
      }
      text += child.text;
    }
    return true;
  });
  return { text, pos };
}

/**
 * D-218 / D-216 / D-208: Build sentence-level rhetorical role + discourse mark overlay entries
 * for all completed sentences in paragraph blocks across `doc`.
 * - Supports explicit sentence-level signals (`node_id: "<blockId>::s<idx>"` or `sentence_index`),
 *   paragraph-level live `move` / `mark` signals (both `level: 'sentence'` and `level: 'paragraph'`),
 *   and static sidecar `moves` fallback so sentence highlights & margin pills appear on first load.
 * - Strictly honors D-216: skips any sentence currently marked `COMPOSING` or `EDITING_MUTED`
 *   under the active caret.
 *
 * @param {readonly any[]} signals
 * @param {import('prosemirror-model').Node | null | undefined} doc
 * @param {{
 *   staticMoves?: ReadonlyArray<{ block: number, move?: string, overlay?: string, level?: string, sentence?: number, confidence?: number, layer?: string }>,
 *   mutedSentenceKeys?: ReadonlySet<string>,
 *   activeParagraphId?: string | null,
 *   highConfidenceTau?: number,
 * }} [opts]
 */
export function buildLiveSentenceOverlays(signals, doc, opts = {}) {
  if (!doc || typeof doc.forEach !== 'function') return [];
  const mutedSentenceKeys = opts.mutedSentenceKeys ?? new Set();
  const activeParagraphId = opts.activeParagraphId ?? null;
  const highTau = typeof opts.highConfidenceTau === 'number' && Number.isFinite(opts.highConfidenceTau)
    ? opts.highConfidenceTau
    : DEFAULT_ROLE_HIGH_CONFIDENCE;

  /** @param {string} layer */
  const layerRank = (layer) => (layer === 'confirmed' ? 2 : 1);

  /** @type {Map<string, { role: NonNullable<ReturnType<typeof getRoleSpec>>, confidence: number, layer: 'provisional' | 'confirmed' }>} */
  const moveBySentenceKey = new Map();
  /** @type {Map<string, { role: NonNullable<ReturnType<typeof getRoleSpec>>, confidence: number, layer: 'provisional' | 'confirmed' }>} */
  const moveByBlockId = new Map();
  /** @type {Map<string, Map<string, NonNullable<ReturnType<typeof getMarkSpec>>>>} */
  const marksBySentenceKey = new Map();
  /** @type {Map<string, Map<string, NonNullable<ReturnType<typeof getMarkSpec>>>>} */
  const marksByBlockId = new Map();

  /**
   * @param {Map<string, { role: NonNullable<ReturnType<typeof getRoleSpec>>, confidence: number, layer: 'provisional' | 'confirmed' }>} map
   * @param {string} key
   * @param {{ role: NonNullable<ReturnType<typeof getRoleSpec>>, confidence: number, layer: 'provisional' | 'confirmed' }} cand
   */
  const upsertMove = (map, key, cand) => {
    const existing = map.get(key);
    if (!existing) {
      map.set(key, cand);
      return;
    }
    const diff = layerRank(cand.layer) - layerRank(existing.layer);
    if (diff > 0 || (diff === 0 && cand.confidence > existing.confidence)) {
      map.set(key, cand);
    }
  };

  /**
   * @param {Map<string, Map<string, NonNullable<ReturnType<typeof getMarkSpec>>>>} map
   * @param {string} key
   * @param {NonNullable<ReturnType<typeof getMarkSpec>>} spec
   */
  const addMark = (map, key, spec) => {
    let set = map.get(key);
    if (!set) {
      set = new Map();
      map.set(key, set);
    }
    set.set(spec.key, spec);
  };

  if (Array.isArray(signals)) {
    for (const raw of signals) {
      if (!raw || typeof raw !== 'object' || Array.isArray(raw)) continue;
      const sig = /** @type {Record<string, any>} */ (raw);
      if (sig.abstained === true || sig.cautious === true) continue;
      const nodeId = typeof sig.node_id === 'string' ? sig.node_id.trim() : '';
      if (!nodeId) continue;
      const kind = typeof sig.kind === 'string' ? sig.kind.trim() : '';
      const val = sig.value && typeof sig.value === 'object' && !Array.isArray(sig.value)
        ? /** @type {Record<string, any>} */ (sig.value)
        : null;
      const explicitSentIdx = Number.isInteger(sig.sentence)
        ? sig.sentence
        : (Number.isInteger(val?.sentence_index) ? val.sentence_index : null);

      if (kind === 'move') {
        const rawRole = val ? (val.role ?? val.move ?? val.label) : sig.value;
        const roleSpec = getRoleSpec(rawRole);
        if (!roleSpec) continue;
        const confidence = typeof sig.confidence === 'number' && Number.isFinite(sig.confidence)
          ? Math.max(0, Math.min(1, sig.confidence))
          : 0.85;
        const layer = sig.layer === 'confirmed' ? 'confirmed' : 'provisional';
        const cand = { role: roleSpec, confidence, layer };
        if (nodeId.includes('::s')) {
          upsertMove(moveBySentenceKey, nodeId, cand);
        } else if (explicitSentIdx !== null && explicitSentIdx >= 0) {
          upsertMove(moveBySentenceKey, `${nodeId}::s${explicitSentIdx}`, cand);
        } else {
          upsertMove(moveByBlockId, nodeId, cand);
        }
      } else if (kind === 'mark') {
        if (val && val.present === false) continue;
        const rawMark = val ? (val.mark ?? val.label ?? val.name) : sig.value;
        const markSpec = getMarkSpec(rawMark);
        if (!markSpec) continue;
        if (nodeId.includes('::s')) {
          addMark(marksBySentenceKey, nodeId, markSpec);
        } else if (explicitSentIdx !== null && explicitSentIdx >= 0) {
          addMark(marksBySentenceKey, `${nodeId}::s${explicitSentIdx}`, markSpec);
        } else {
          addMark(marksByBlockId, nodeId, markSpec);
        }
      }
    }
  }

  /** @type {Map<string, { role: NonNullable<ReturnType<typeof getRoleSpec>>, confidence: number, layer: 'provisional' | 'confirmed' }>} */
  const staticBySentence = new Map();
  /** @type {Map<number, { role: NonNullable<ReturnType<typeof getRoleSpec>>, confidence: number, layer: 'provisional' | 'confirmed' }>} */
  const staticByBlock = new Map();
  if (Array.isArray(opts.staticMoves)) {
    for (const entry of opts.staticMoves) {
      if (!entry || typeof entry !== 'object') continue;
      if ((entry.overlay ?? 'moves') !== 'moves') continue;
      const roleSpec = getRoleSpec(entry.move);
      if (!roleSpec) continue;
      const confidence = typeof entry.confidence === 'number' && Number.isFinite(entry.confidence) ? entry.confidence : 0.85;
      const layer = entry.layer === 'confirmed' ? 'confirmed' : 'provisional';
      if (entry.level === 'sentence' && Number.isInteger(entry.sentence)) {
        staticBySentence.set(`${entry.block}::s${entry.sentence}`, { role: roleSpec, confidence, layer });
      } else if ((entry.level ?? 'paragraph') === 'paragraph' && Number.isInteger(entry.block)) {
        staticByBlock.set(entry.block, { role: roleSpec, confidence, layer });
      }
    }
  }

  /**
   * @type {Array<{
   *   id: string,
   *   nodeId: string,
   *   blockIndex: number,
   *   sentenceIndex: number,
   *   from: number,
   *   to: number,
   *   text: string,
   *   roleSpec: NonNullable<ReturnType<typeof getRoleSpec>>,
   *   confidence: number,
   *   isHighConfidence: boolean,
   *   layer: 'provisional' | 'confirmed',
   *   marks: Array<NonNullable<ReturnType<typeof getMarkSpec>>>,
   * }>}
   */
  const overlays = [];
  let blockIndex = 0;

  doc.forEach((node, offset) => {
    const idx = blockIndex;
    blockIndex += 1;
    if (node.type?.name !== 'paragraph') return;
    const nodeId = typeof node.attrs?.id === 'string' && node.attrs.id.trim()
      ? node.attrs.id.trim()
      : `__block_${offset}`;
    const { text, pos } = mapBlockCharPositions(node, offset);
    if (!text.trim() || pos.length === 0) return;

    const isActiveBlock = activeParagraphId !== null && nodeId === activeParagraphId;
    const { completed } = splitCompletedSentences(text, { requireTrailingSpace: isActiveBlock });
    const blockMarks = marksByBlockId.get(nodeId);

    for (let sIdx = 0; sIdx < completed.length; sIdx += 1) {
      const sent = completed[sIdx];
      const sentKey = `${nodeId}::s${sIdx}`;
      if (mutedSentenceKeys.has(sentKey)) continue;
      if (sent.start < 0 || sent.end <= sent.start || sent.end > pos.length) continue;

      const resolvedMove = moveBySentenceKey.get(sentKey)
        ?? moveByBlockId.get(nodeId)
        ?? staticBySentence.get(`${idx}::s${sIdx}`)
        ?? staticByBlock.get(idx)
        ?? null;
      if (!resolvedMove) continue;

      const sentMarksMap = new Map();
      const explicitMarks = marksBySentenceKey.get(sentKey);
      if (explicitMarks) {
        for (const [k, v] of explicitMarks.entries()) sentMarksMap.set(k, v);
      }
      if (blockMarks && sIdx === 0) {
        for (const [k, v] of blockMarks.entries()) {
          if (!sentMarksMap.has(k)) sentMarksMap.set(k, v);
        }
      }

      overlays.push({
        id: sentKey,
        nodeId,
        blockIndex: idx,
        sentenceIndex: sIdx,
        from: pos[sent.start],
        to: pos[sent.end - 1] + 1,
        text: sent.text,
        roleSpec: resolvedMove.role,
        confidence: resolvedMove.confidence,
        isHighConfidence: resolvedMove.confidence >= highTau,
        layer: resolvedMove.layer,
        marks: [...sentMarksMap.values()],
      });
    }
  });

  return overlays;
}
