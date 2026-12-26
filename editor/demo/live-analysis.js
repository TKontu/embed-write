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
      /** @type {{ node_id: string, level: string, kind: string, value: unknown, confidence: number, method_ref: string, layer: 'provisional' | 'confirmed', computed_at?: string }} */
      const clean = {
        node_id: nodeId,
        level,
        kind,
        value: cleanValue,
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
 * Return a trimmed string if it is non-empty and free of I8/D-197 forbidden vocabulary, else ''.
 * @param {unknown} raw
 * @returns {string}
 */
function sanitizeObjectiveText(raw) {
  if (typeof raw !== 'string') return '';
  const trimmed = raw.trim();
  if (!trimmed || FORBIDDEN_I8_RE.test(trimmed) || FORBIDDEN_D197_RE.test(trimmed)) return '';
  return trimmed;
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
   *   sortOrder: [number, number, string, string, string, string],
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
    if (!kind || FORBIDDEN_I8_RE.test(kind) || FORBIDDEN_D197_RE.test(kind)) continue;

    const selfSeg = resolveSegment(selfId, val.self_text, val.section_a, blocks, headings);
    const otherSeg = resolveSegment(rawOther, val.other_text, val.section_b, blocks, headings);

    const selfOrder = blocks.get(selfId)?.order ?? Number.POSITIVE_INFINITY;
    const otherOrder = blocks.get(rawOther)?.order ?? Number.POSITIVE_INFINITY;
    const swap = otherOrder < selfOrder || (otherOrder === selfOrder && rawOther < selfId);
    const segmentA = swap ? otherSeg : selfSeg;
    const segmentB = swap ? selfSeg : otherSeg;

    const observation = sanitizeObservation(val.observation, kind, 'paired_passage');
    const pairKey = `${segmentA.nodeId}\0${segmentB.nodeId}\0${kind}\0${observation}`;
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

    const label = formatObservationLabel(observation, 'Paired passage');
    const similarity = typeof val.similarity === 'number' && Number.isFinite(val.similarity)
      ? val.similarity
      : null;
    const metaParts = [label];
    if (similarity !== null) {
      metaParts.push(`cosine ${similarity.toFixed(2)}`);
    }
    const rawMentionA = swap ? val.mention_b : val.mention_a;
    const rawMentionB = swap ? val.mention_a : val.mention_b;
    const mentionA = extractMentionText(rawMentionA);
    const mentionB = extractMentionText(rawMentionB);
    if (mentionA && mentionB) {
      metaParts.push(`${mentionA} vs ${mentionB}`);
    }
    if (
      typeof val.contradiction_prob === 'number'
      && Number.isFinite(val.contradiction_prob)
      && val.contradiction_prob >= 0
      && val.contradiction_prob <= 1
    ) {
      metaParts.push(`p=${val.contradiction_prob.toFixed(2)}`);
    }
    const anchorSummary = formatSharedAnchors(val.shared_anchors);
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
        Math.min(selfOrder, otherOrder),
        Math.max(selfOrder, otherOrder),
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
  const parts = [label];
  const factId = sanitizeObjectiveText(val.fact_id);
  const sourceId = sanitizeObjectiveText(val.source_id);
  const heading = sanitizeObjectiveText(val.heading);
  const bestSim = typeof val.best_similarity === 'number' && Number.isFinite(val.best_similarity)
    ? val.best_similarity
    : null;
  const bestMatchUnitId = sanitizeObjectiveText(val.best_match_unit_id);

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
    if (
      (typeof val.other_node_id === 'string' && val.other_node_id.trim())
      || (typeof val.paired_node_id === 'string' && val.paired_node_id.trim())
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

    const seg = resolveSegment(
      nodeId,
      val.text ?? val.self_text,
      val.section_id ?? val.section ?? (sectionType || undefined),
      blocks,
      headings,
    );
    const order = blocks.get(nodeId)?.order ?? Number.POSITIVE_INFINITY;
    const id = hasMarkAxis
      ? `${nodeId}:${kind}:${markName}`
      : (hasMetricAxis
        ? [nodeId, kind, observation, metric, direction].filter(Boolean).join(':')
        : (hasFactAxis
          ? `${nodeId}:${kind}:${observation}:${factId}`
          : `${nodeId}:${kind}:${observation}`));

    byKey.set(key, {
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
      text: seg.text,
      sortOrder: [order, nodeId, kind, observation, metric, direction, factId, markName],
    });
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
    if (!clean || clean.toLowerCase() === 'abstained') return '';
    return clean;
  }
  if (typeof rawValue === 'object' && !Array.isArray(rawValue)) {
    const obj = /** @type {Record<string, unknown>} */ (rawValue);
    if (obj.abstained === true || obj.cautious === true) return '';
    if (typeof obj.status === 'string' && obj.status.trim().toLowerCase() === 'abstained') return '';
    for (const key of ['move', 'role', 'label']) {
      if (typeof obj[key] === 'string') {
        const clean = sanitizeObjectiveText(obj[key]);
        if (clean && clean.toLowerCase() !== 'abstained') return clean;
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
 * OV-01 / OV-03 / IN-01 / I3 / I4 / I8 / D-197: Convert normalized live `move` signals into
 * deterministic top-level block-move entries suitable for Overview (`refreshOverview`) and
 * Inspector (`mountInspector`).
 * Duplicate signals for the same block resolve deterministically: `confirmed` > `provisional`,
 * then higher `confidence`, then lexicographical `move`.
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
    const block = blockById.get(nodeId);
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
      || (rankDiff === 0 && candidate.confidence === existing.confidence && candidate.move.localeCompare(existing.move) < 0)
    ) {
      byBlock.set(block, candidate);
    }
  }

  return [...byBlock.values()].sort((a, b) => a.block - b.block);
}
