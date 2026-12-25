// @ts-check
// LY-01 (D-050, D-191, D-194): browser-safe live analysis client helper for editor/demo.
// Zero external dependencies and zero `node:` imports so server.js buildImportMap() serves it cleanly.

const VALID_LAYERS = new Set(['provisional', 'confirmed']);
// I8: banned quality/coherence/score vocabulary (matches analysis/signals.py BANNED_WORDS).
const FORBIDDEN_I8_RE = /quality|score|coherence|correct/i;
// D-197: banned judgmental/prescriptive vocabulary for objective signal labels.
const FORBIDDEN_D197_RE = /filler|fluff|cuttable|trim|keep|delete|remove|rewrite/i;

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

/**
 * Sanitize an observation identifier to enforce I8 and D-197 (strictly objective, non-directive).
 * @param {unknown} rawObservation
 * @param {string} kind
 * @returns {string}
 */
function sanitizeObservation(rawObservation, kind) {
  if (typeof rawObservation === 'string') {
    const trimmed = rawObservation.trim();
    if (trimmed && !FORBIDDEN_I8_RE.test(trimmed) && !FORBIDDEN_D197_RE.test(trimmed)) {
      return trimmed;
    }
  }
  if (kind === 'redundancy') return 'repeated_passage';
  return 'paired_passage';
}

/**
 * Convert a sanitized observation token into a strictly descriptive human label (I8, D-197).
 * @param {string} observation
 * @returns {string}
 */
function formatObservationLabel(observation) {
  if (observation === 'repeated_passage') return 'Repeated passage';
  if (observation === 'paired_passage') return 'Paired passage';
  const words = observation
    .replace(/[_-]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  if (!words || FORBIDDEN_I8_RE.test(words) || FORBIDDEN_D197_RE.test(words)) {
    return 'Paired passage';
  }
  return words.charAt(0).toUpperCase() + words.slice(1);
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
 * Resolve a segment's full text and human-readable section label from signal payload or ProseMirror doc fallback.
 * @param {string} nodeId
 * @param {unknown} payloadText
 * @param {unknown} payloadSection
 * @param {Map<string, { text: string, sectionId: string, sectionTitle: string, order: number }>} blocks
 * @param {Map<string, string>} headings
 */
function resolveSegment(nodeId, payloadText, payloadSection, blocks, headings) {
  const docBlock = blocks.get(nodeId);
  const textFromPayload = typeof payloadText === 'string' ? payloadText.trim() : '';
  const text = textFromPayload || docBlock?.text || '';
  const sectionFromPayload = typeof payloadSection === 'string' ? payloadSection.trim() : '';
  const sectionId = sectionFromPayload || docBlock?.sectionId || '';
  const sectionLabel =
    (sectionId && headings.get(sectionId))
    || (docBlock && (!sectionFromPayload || sectionFromPayload === docBlock.sectionId) ? docBlock.sectionTitle : '')
    || sectionId
    || 'Document';
  return { nodeId, sectionId, sectionLabel, text };
}

/**
 * D-198 / D-197 / D-194 / I8: Extract unique, deterministically ordered paired observations
 * from normalized live signals so both paired segments can be rendered together without scrolling.
 * @param {Array<{ node_id: string, level: string, kind: string, value: unknown, confidence: number, method_ref: string, layer: 'provisional' | 'confirmed' }>} signals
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
   *   segmentA: { nodeId: string, sectionId: string, sectionLabel: string, text: string },
   *   segmentB: { nodeId: string, sectionId: string, sectionLabel: string, text: string },
   *   sortOrder: [number, number, string, string],
   * }>}
   */
  const byPairKey = new Map();

  for (const sig of signals) {
    if (!sig || typeof sig !== 'object') continue;
    if (!sig.value || typeof sig.value !== 'object' || Array.isArray(sig.value)) continue;
    const val = /** @type {Record<string, unknown>} */ (sig.value);
    const rawOther = typeof val.other_node_id === 'string' && val.other_node_id.trim()
      ? val.other_node_id.trim()
      : (typeof val.paired_node_id === 'string' && val.paired_node_id.trim() ? val.paired_node_id.trim() : '');
    const selfId = typeof sig.node_id === 'string' ? sig.node_id.trim() : '';
    if (!selfId || !rawOther || selfId === rawOther) continue;

    const kind = typeof sig.kind === 'string' ? sig.kind.trim() : '';
    if (!kind || FORBIDDEN_I8_RE.test(kind)) continue;

    const selfSeg = resolveSegment(selfId, val.self_text, val.section_a, blocks, headings);
    const otherSeg = resolveSegment(rawOther, val.other_text, val.section_b, blocks, headings);

    const selfOrder = blocks.get(selfId)?.order ?? Number.POSITIVE_INFINITY;
    const otherOrder = blocks.get(rawOther)?.order ?? Number.POSITIVE_INFINITY;
    const swap = otherOrder < selfOrder || (otherOrder === selfOrder && rawOther < selfId);
    const segmentA = swap ? otherSeg : selfSeg;
    const segmentB = swap ? selfSeg : otherSeg;

    const pairKey = `${segmentA.nodeId}\0${segmentB.nodeId}\0${kind}`;
    const existing = byPairKey.get(pairKey);
    if (existing) {
      if (!existing.segmentA.text && segmentA.text) existing.segmentA.text = segmentA.text;
      if (!existing.segmentB.text && segmentB.text) existing.segmentB.text = segmentB.text;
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

    const observation = sanitizeObservation(val.observation, kind);
    const label = formatObservationLabel(observation);
    const similarity = typeof val.similarity === 'number' && Number.isFinite(val.similarity)
      ? val.similarity
      : null;
    const meta = similarity !== null ? `${label} · cosine ${similarity.toFixed(2)}` : label;

    byPairKey.set(pairKey, {
      id: `${segmentA.nodeId}<->${segmentB.nodeId}:${kind}`,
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
        Math.min(selfOrder, otherOrder),
        Math.max(selfOrder, otherOrder),
        segmentA.nodeId,
        segmentB.nodeId,
      ],
    });
  }

  return [...byPairKey.values()]
    .sort((x, y) => (
      x.sortOrder[0] - y.sortOrder[0]
      || x.sortOrder[1] - y.sortOrder[1]
      || x.sortOrder[2].localeCompare(y.sortOrder[2])
      || x.sortOrder[3].localeCompare(y.sortOrder[3])
    ))
    .map(({ sortOrder: _sortOrder, ...entry }) => entry);
}
