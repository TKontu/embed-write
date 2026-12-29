// @ts-check
// D-217 / D-216 / D-208 / D-197 / D-194 / D-213 / I8 / I9:
// Single framework-free UX policy core shared by editor/demo/ (Web shell),
// obsidian-plugin/ (Obsidian CM6 adapter), and future editor plugins over stw.signal/v2.
// Zero DOM, zero Node built-ins, zero framework imports.

// ---------------------------------------------------------------------------
// Invariant I9: Strict loopback-only URL guard
// ---------------------------------------------------------------------------

export const DEFAULT_BACKEND_URL = 'http://127.0.0.1:8765';

const ALLOWED_LOOPBACK_HOSTS = new Set(['127.0.0.1', 'localhost', '[::1]', '::1']);

export class LoopbackGuardError extends Error {
  /** @param {string} message */
  constructor(message) {
    super(message);
    this.name = 'LoopbackGuardError';
  }
}

/**
 * Validate and normalize a backend URL under Invariant I9.
 * Permits ONLY `http://127.0.0.1:<port>`, `http://localhost:<port>`, or `http://[::1]:<port>`.
 * Rejects external hosts, LAN IPs, non-http protocols, credentials, and missing/invalid ports.
 * @param {string} rawUrl
 * @returns {string}
 */
export function assertLoopbackUrl(rawUrl) {
  const trimmed = typeof rawUrl === 'string' ? rawUrl.trim() : '';
  if (!trimmed) {
    throw new LoopbackGuardError('Backend URL is required (use http://127.0.0.1:<port>).');
  }

  /** @type {URL} */
  let parsed;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new LoopbackGuardError(
      'Invalid backend URL. Only local loopback URLs (http://127.0.0.1:<port>, http://localhost:<port>, or http://[::1]:<port>) are permitted.',
    );
  }

  if (parsed.protocol !== 'http:') {
    throw new LoopbackGuardError(
      `Unsupported protocol "${parsed.protocol}". Only http:// loopback URLs are permitted (I9).`,
    );
  }

  if (parsed.username || parsed.password) {
    throw new LoopbackGuardError('Credentials in backend URL are not permitted (I9).');
  }

  const host = parsed.hostname.toLowerCase();
  if (!ALLOWED_LOOPBACK_HOSTS.has(host)) {
    throw new LoopbackGuardError(
      `Refused non-loopback host "${parsed.hostname}". Only 127.0.0.1, localhost, or [::1] is permitted (I9).`,
    );
  }

  if (!parsed.port || !/^\d+$/.test(parsed.port)) {
    throw new LoopbackGuardError(
      'Explicit port is required (for example http://127.0.0.1:8765).',
    );
  }

  const portNum = Number(parsed.port);
  if (!Number.isInteger(portNum) || portNum < 1 || portNum > 65535) {
    throw new LoopbackGuardError(`Invalid port "${parsed.port}".`);
  }

  const formattedHost = host === '::1' || host === '[::1]' ? '[::1]' : host;
  return `http://${formattedHost}:${portNum}`;
}

// ---------------------------------------------------------------------------
// D-208: Paul Tol colorblind-safe Role Palette & Discourse Mark definitions
// ---------------------------------------------------------------------------

/**
 * @typedef {{ key: string, short: string, label: string, description: string, color: string, cssSlug: string }} RoleSpec
 * @typedef {{ key: string, label: string, description: string }} MarkSpec
 */

/**
 * D-208 rhetorical role palette matching `scripts/build_showcase.py` (Paul Tol colorblind-safe)
 * and `editor/demo/` role names.
 * @type {readonly RoleSpec[]}
 */
export const ROLE_SPECS = Object.freeze([
  Object.freeze({
    key: 'provide_background_or_context',
    short: 'Background',
    label: 'Provide background',
    description: 'Gives prior context, literature framing, or domain background.',
    color: '#999933',
    cssSlug: 'background',
  }),
  Object.freeze({
    key: 'propose_or_recommend',
    short: 'Propose',
    label: 'Propose / recommend',
    description: 'Introduces a proposed approach, framework, or design.',
    color: '#332288',
    cssSlug: 'propose',
  }),
  Object.freeze({
    key: 'describe_method_or_procedure',
    short: 'Method',
    label: 'Describe method',
    description: 'Describes an experimental setup, algorithm, or procedure.',
    color: '#0077BB',
    cssSlug: 'method',
  }),
  Object.freeze({
    key: 'report_finding_or_observation',
    short: 'Finding',
    label: 'Report finding',
    description: 'Reports an empirical observation or measured outcome.',
    color: '#117733',
    cssSlug: 'finding',
  }),
  Object.freeze({
    key: 'explain_mechanism_or_cause',
    short: 'Mechanism',
    label: 'Explain mechanism',
    description: 'Explains why a behavior or outcome occurs.',
    color: '#44AA99',
    cssSlug: 'mechanism',
  }),
  Object.freeze({
    key: 'compare_or_contrast',
    short: 'Compare',
    label: 'Compare / contrast',
    description: 'Contrasts or compares two methods, settings, or outcomes.',
    color: '#EE7733',
    cssSlug: 'compare',
  }),
  Object.freeze({
    key: 'define_or_classify',
    short: 'Define',
    label: 'Define / classify',
    description: 'Defines a term, category, or formal notion.',
    color: '#AA4499',
    cssSlug: 'define',
  }),
  Object.freeze({
    key: 'state_limitation_or_caveat',
    short: 'Limitation',
    label: 'State limitation / caveat',
    description: 'States a boundary, constraint, or caveat of a method or result.',
    color: '#882255',
    cssSlug: 'limitation',
  }),
  Object.freeze({
    key: 'other',
    short: 'Other',
    label: 'Other',
    description: 'Passage outside the eight named rhetorical roles.',
    color: '#777777',
    cssSlug: 'other',
  }),
]);

/**
 * D-208 discourse mark definitions.
 * @type {readonly MarkSpec[]}
 */
export const MARK_SPECS = Object.freeze([
  Object.freeze({ key: 'hedged', label: 'hedged', description: 'Uses cautious or qualified phrasing.' }),
  Object.freeze({ key: 'cites_source', label: 'cites source', description: 'References external literature or cited work.' }),
  Object.freeze({ key: 'quantified', label: 'quantified', description: 'Includes explicit numbers, counts, or magnitudes.' }),
  Object.freeze({ key: 'evaluative', label: 'evaluative', description: 'Expresses a descriptive assessment of behavior or trade-offs.' }),
  Object.freeze({ key: 'comparative_or_contrastive', label: 'comparative', description: 'Marks a comparison or contrast between alternatives.' }),
  Object.freeze({ key: 'causal_or_explanatory', label: 'causal', description: 'Expresses a cause, effect, or explanatory link.' }),
  Object.freeze({ key: 'signposting_or_metadiscourse', label: 'signposting', description: 'Guides the reader through structure or argument flow.' }),
  Object.freeze({ key: 'states_own_conclusion', label: 'own conclusion', description: 'States a claim or takeaway attributed to this text.' }),
]);

/**
 * D-208 / D-218 confidence threshold separating solid high-confidence role pills (>= tau)
 * from soft outlined moderate-confidence role pills.
 */
export const DEFAULT_ROLE_HIGH_CONFIDENCE = 0.75;

/**
 * @typedef {{ variant: 'solid' | 'soft', sampleLabel: string, sampleColor: string, text: string }} LegendConfidenceKeyItem
 * @typedef {{
 *   title: string,
 *   rolesTitle: string,
 *   marksTitle: string,
 *   confidenceKey: readonly LegendConfidenceKeyItem[],
 *   roles: readonly RoleSpec[],
 *   marks: readonly MarkSpec[],
 * }} LegendSpec
 */

/**
 * D-208 / D-218 plain-English confidence key matching `scripts/build_showcase.py`.
 * Zero internal IDs, zero raw floats, strictly I8/D-197 clean.
 * @type {readonly LegendConfidenceKeyItem[]}
 */
export const LEGEND_CONFIDENCE_KEY = Object.freeze([
  Object.freeze({
    variant: 'solid',
    sampleLabel: 'Method',
    sampleColor: '#0077BB',
    text: 'Solid pill: high confidence at or above tau',
  }),
  Object.freeze({
    variant: 'soft',
    sampleLabel: 'Method',
    sampleColor: '#0077BB',
    text: 'Outlined pill: moderate confidence',
  }),
]);

/**
 * Clean 2-section D-208 Legend specification shared across Web and Obsidian adapters (D-217/D-218).
 * @type {LegendSpec}
 */
export const LEGEND_SPEC = Object.freeze({
  title: 'Legend',
  rolesTitle: 'Rhetorical Roles',
  marksTitle: 'Discourse Marks',
  confidenceKey: LEGEND_CONFIDENCE_KEY,
  roles: ROLE_SPECS,
  marks: MARK_SPECS,
});

/**
 * Return the clean 2-section D-208 Legend specification.
 * @returns {LegendSpec}
 */
export function getLegendSpec() {
  return LEGEND_SPEC;
}

/** @type {Record<string, RoleSpec>} */
const ROLE_ALIAS_MAP = (() => {
  /** @type {Record<string, RoleSpec>} */
  const map = {};
  for (const spec of ROLE_SPECS) {
    map[spec.key] = spec;
    map[spec.cssSlug] = spec;
    map[spec.short.toLowerCase()] = spec;
  }
  /** @param {string} slug */
  const bySlug = (slug) => ROLE_SPECS.find((r) => r.cssSlug === slug) ?? ROLE_SPECS[ROLE_SPECS.length - 1];
  // Demo genre aliases
  map.context = bySlug('background');
  map.gap = bySlug('limitation');
  map.implication = bySlug('propose');
  return map;
})();

/** @type {Record<string, MarkSpec>} */
const MARK_ALIAS_MAP = (() => {
  /** @type {Record<string, MarkSpec>} */
  const map = {};
  for (const spec of MARK_SPECS) {
    map[spec.key] = spec;
    map[spec.label.toLowerCase()] = spec;
  }
  return map;
})();

/**
 * Look up a D-208 rhetorical role specification by canonical key, cssSlug, short label, or alias.
 * @param {unknown} rawRole
 * @returns {RoleSpec | null}
 */
export function getRoleSpec(rawRole) {
  if (typeof rawRole !== 'string') return null;
  const key = rawRole.trim().toLowerCase();
  if (!key) return null;
  return ROLE_ALIAS_MAP[key] ?? null;
}

/** Alias retained for backward compatibility with adapter callers. */
export const resolveRoleSpec = getRoleSpec;

/**
 * Look up a D-208 discourse mark specification by canonical key or label.
 * @param {unknown} rawMark
 * @returns {MarkSpec | null}
 */
export function getMarkSpec(rawMark) {
  if (typeof rawMark !== 'string') return null;
  const key = rawMark.trim().toLowerCase();
  if (!key) return null;
  return MARK_ALIAS_MAP[key] ?? null;
}

// ---------------------------------------------------------------------------
// I8 / D-197 non-directive text guards & D-216 verbal confidence tiers
// ---------------------------------------------------------------------------

// I8: banned quality/coherence/score vocabulary (matches analysis/signals.py BANNED_WORDS).
export const FORBIDDEN_I8_RE = /quality|score|coherence|correct/i;

// D-197: banned judgmental/prescriptive vocabulary for objective signal labels
// (word-boundary regex synced with Python analysis/signals.py _NON_DIRECTIVE_WORD_RE).
export const FORBIDDEN_D197_RE = /(?<![A-Za-z])(?:qualities|coherent|fillers?|fluffy?|cuttable|trims?|trimmed|trimming|keeps?|keeping|cuts?|cutting|deletes?|deleted|deleting|removes?|removed|removing|rewrites?|rewritten|rewriting|throat[_ -]clearing|empty[_ -]metadiscourse|bloat(?:ed)?|verbose|verbosity|wordy|shortens?|shortened|shortening|condenses?|condensed|condensing|eliminates?|eliminated|eliminating|must[_ -]fix|should[_ -](?:cut|trim|delete|remove|rewrite|shorten))(?![A-Za-z])/i;

// D-216: raw 3+ decimal floats must never be rendered in UI copy.
export const RAW_FLOAT_RE = /\b0\.\d{3,}/;

/**
 * Return true iff `raw` is a non-empty string free of I8 and D-197 forbidden vocabulary.
 * @param {unknown} raw
 * @returns {boolean}
 */
export function isNonDirectiveText(raw) {
  if (typeof raw !== 'string') return false;
  const trimmed = raw.trim();
  if (!trimmed) return false;
  return !FORBIDDEN_I8_RE.test(trimmed) && !FORBIDDEN_D197_RE.test(trimmed);
}

/**
 * Return a trimmed string if it is non-empty and free of I8/D-197 forbidden vocabulary, else `''`.
 * @param {unknown} raw
 * @returns {string}
 */
export function sanitizeObjectiveText(raw) {
  if (typeof raw !== 'string') return '';
  const trimmed = raw.trim();
  if (!trimmed || FORBIDDEN_I8_RE.test(trimmed) || FORBIDDEN_D197_RE.test(trimmed)) return '';
  return trimmed;
}

/**
 * Return true if `text` contains a raw 3+ decimal float (`/\b0\.\d{3,}/`).
 * @param {unknown} text
 * @returns {boolean}
 */
export function hasRawFloat(text) {
  return typeof text === 'string' && RAW_FLOAT_RE.test(text);
}

/**
 * Map a numeric confidence/similarity `[0, 1]` to a calm verbal tier (`High` / `Moderate` / `Low`)
 * so the UI never displays raw `/\b0\.\d{3,}/` floats.
 * @param {unknown} value
 * @returns {'High' | 'Moderate' | 'Low'}
 */
export function formatConfidenceTier(value) {
  const n = typeof value === 'number' && Number.isFinite(value) ? value : 0;
  if (n >= 0.8) return 'High';
  if (n >= 0.55) return 'Moderate';
  return 'Low';
}

/**
 * Format a `[0, 1]` ratio as a rounded integer percentage (e.g. `91%`), never a raw 3+ decimal float.
 * @param {unknown} value
 * @returns {string}
 */
export function formatPercent(value) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '';
  return `${Math.round(Math.max(0, Math.min(1, value)) * 100)}%`;
}

// ---------------------------------------------------------------------------
// D-216 / D-213 / RD-03: Paragraph guiding-note aggregator & signal helpers
// ---------------------------------------------------------------------------

/** Strict D-216 priority order for paragraph-level guiding notes (<= 1 pill per paragraph). */
export const GUIDING_NOTE_PRIORITY = Object.freeze([
  'cross_section_consistency',
  'source_coverage',
  'section_pacing',
  'redundancy',
  'contextual_density',
]);

/**
 * RD-03: Canonical unordered pair key so `{a, b}` and `{b, a}` match identically.
 * Returns `''` for non-string, empty, whitespace-only, or self-referential pairs.
 * @param {unknown} first
 * @param {unknown} second
 * @returns {string}
 */
export function makePairKey(first, second) {
  if (typeof first !== 'string' || typeof second !== 'string') return '';
  const a = first.trim();
  const b = second.trim();
  if (!a || !b || a === b) return '';
  return a <= b ? `${a}\0${b}` : `${b}\0${a}`;
}

/**
 * @typedef {{
 *   node_id: string,
 *   level: string,
 *   kind: string,
 *   subkind?: string,
 *   value: unknown,
 *   confidence?: number,
 *   method_ref?: string,
 *   layer?: 'provisional' | 'confirmed' | string,
 * }} StwSignal
 *
 * @typedef {{
 *   priority: number,
 *   kind: 'cross_section_consistency' | 'source_coverage' | 'section_pacing' | 'redundancy' | 'contextual_density',
 *   nodeId: string,
 *   pillLabel: string,
 *   title: string,
 *   tier: 'High' | 'Moderate' | 'Low',
 *   summary: string,
 *   currentText: string,
 *   peerLabel: string,
 *   peerText: string,
 *   suppressionPair: { first: string, second: string },
 * }} ParagraphGuidingNote
 *
 * @typedef {{
 *   id: string,
 *   factId: string,
 *   factText: string,
 *   nodeId: string,
 *   tier: 'High' | 'Moderate' | 'Low',
 *   overlapLabel: string,
 *   summary: string,
 * }} SourceCoverageEntry
 */

/**
 * Flatten a `/v1/batch` response into a flat array of signals with resolved `node_id`.
 * @param {{ results?: Array<{ id?: string, node_id?: string, signals?: StwSignal[], result?: { node_id?: string, signals?: StwSignal[] } }> } | null | undefined} response
 * @returns {StwSignal[]}
 */
export function flattenBatchSignals(response) {
  if (!response || !Array.isArray(response.results)) return [];
  /** @type {StwSignal[]} */
  const out = [];
  for (const entry of response.results) {
    if (!entry || typeof entry !== 'object') continue;
    const inner = entry.result && typeof entry.result === 'object' ? entry.result : entry;
    const fallbackId = typeof inner.node_id === 'string'
      ? inner.node_id
      : (typeof entry.id === 'string' ? entry.id : '');
    const sigs = Array.isArray(inner.signals) ? inner.signals : [];
    for (const sig of sigs) {
      if (!sig || typeof sig !== 'object') continue;
      out.push({
        ...sig,
        node_id: typeof sig.node_id === 'string' && sig.node_id ? sig.node_id : fallbackId,
      });
    }
  }
  return out;
}

/**
 * Strip a trailing sentence index suffix (`::s0`, `::s1`, ...) from a signal `node_id`
 * so paragraph-level consumers cleanly map sentence-level signals back to their parent block ID.
 * @param {unknown} nodeId
 * @returns {string}
 */
export function stripSentenceSuffix(nodeId) {
  if (typeof nodeId !== 'string') return '';
  return nodeId.trim().replace(/::s\d+$/, '');
}

/**
 * Extract the D-208 rhetorical role for `nodeId` from `signals`.
 * @param {string} nodeId
 * @param {readonly StwSignal[]} signals
 * @returns {RoleSpec | null}
 */
export function extractParagraphRole(nodeId, signals) {
  const baseNodeId = stripSentenceSuffix(nodeId);
  if (!baseNodeId || !Array.isArray(signals)) return null;
  /** @type {RoleSpec | null} */
  let sentenceFallback = null;
  for (const sig of signals) {
    if (!sig || sig.kind !== 'move') continue;
    const rawId = typeof sig.node_id === 'string' ? sig.node_id.trim() : '';
    const isExact = rawId === nodeId;
    const isChild = !isExact && stripSentenceSuffix(rawId) === baseNodeId;
    if (!isExact && !isChild) continue;
    const val = sig.value && typeof sig.value === 'object' && !Array.isArray(sig.value)
      ? /** @type {Record<string, unknown>} */ (sig.value)
      : null;
    const rawRole = val ? (val.role ?? val.move ?? val.label) : sig.value;
    const resolved = getRoleSpec(rawRole);
    if (!resolved) continue;
    if (isExact) return resolved;
    if (!sentenceFallback) sentenceFallback = resolved;
  }
  return sentenceFallback;
}

/**
 * Truncate a sanitized short label cleanly for right-margin pills without raw floats or forbidden words.
 * @param {unknown} raw
 * @param {number} [maxLen]
 * @returns {string}
 */
function formatConciseTag(raw, maxLen = 20) {
  const clean = sanitizeObjectiveText(raw);
  if (!clean || hasRawFloat(clean)) return '';
  const collapsed = clean.replace(/\s+/g, ' ').trim();
  if (collapsed.length <= maxLen) return collapsed;
  return `${collapsed.slice(0, Math.max(1, maxLen - 1)).trimEnd()}…`;
}

/**
 * Build a calm, non-directive paragraph guiding note candidate for `nodeId` from one `stw.signal/v2` signal.
 * Supports both nested `value.pair.{anchor_a, anchor_b}` and legacy flat peer fields.
 * Produces concrete, scannable `pillLabel` copy (D-218) free of I8/D-197 words and raw floats.
 * @param {StwSignal} sig
 * @param {string} nodeId
 * @param {ReadonlyMap<string, string>} textById
 * @param {boolean} sourcesAttached
 * @param {ReadonlySet<string>} suppressedPairKeys
 * @param {ReadonlyMap<string, string>} [sectionTitleById]
 * @returns {ParagraphGuidingNote | null}
 */
function buildGuidingNoteCandidate(sig, nodeId, textById, sourcesAttached, suppressedPairKeys, sectionTitleById) {
  const kind = /** @type {ParagraphGuidingNote['kind']} */ (sig.kind);
  const priority = GUIDING_NOTE_PRIORITY.indexOf(kind);
  if (priority < 0) return null;
  if (kind === 'source_coverage' && !sourcesAttached) return null;

  const val = sig.value && typeof sig.value === 'object' && !Array.isArray(sig.value)
    ? /** @type {Record<string, any>} */ (sig.value)
    : {};
  const ev = val.evidence && typeof val.evidence === 'object' && !Array.isArray(val.evidence)
    ? /** @type {Record<string, any>} */ (val.evidence)
    : {};
  const pairObj = val.pair && typeof val.pair === 'object' && !Array.isArray(val.pair)
    ? /** @type {Record<string, any>} */ (val.pair)
    : null;
  const anchorA = pairObj?.anchor_a && typeof pairObj.anchor_a === 'object' && !Array.isArray(pairObj.anchor_a)
    ? /** @type {Record<string, any>} */ (pairObj.anchor_a)
    : null;
  const anchorB = pairObj?.anchor_b && typeof pairObj.anchor_b === 'object' && !Array.isArray(pairObj.anchor_b)
    ? /** @type {Record<string, any>} */ (pairObj.anchor_b)
    : null;

  const baseNodeId = stripSentenceSuffix(nodeId);
  if (!baseNodeId) return null;
  const sigBaseId = stripSentenceSuffix(sig.node_id);

  const anchorAId = stripSentenceSuffix(anchorA?.node_id);
  const anchorBId = stripSentenceSuffix(anchorB?.node_id);
  const selfAnchor = anchorAId === baseNodeId ? anchorA : (anchorBId === baseNodeId ? anchorB : anchorA);
  const peerAnchor = anchorBId && anchorBId !== baseNodeId
    ? anchorB
    : (anchorAId && anchorAId !== baseNodeId ? anchorA : anchorB);
  const anchorPeerId = stripSentenceSuffix(peerAnchor?.node_id);
  const anchorSelfText = (
    typeof selfAnchor?.sentence_text === 'string' && selfAnchor.sentence_text.trim()
      ? selfAnchor.sentence_text.trim()
      : (typeof selfAnchor?.context_text === 'string' && selfAnchor.context_text.trim()
        ? selfAnchor.context_text.trim()
        : '')
  );
  const anchorPeerText = (
    typeof peerAnchor?.sentence_text === 'string' && peerAnchor.sentence_text.trim()
      ? peerAnchor.sentence_text.trim()
      : (typeof peerAnchor?.context_text === 'string' && peerAnchor.context_text.trim()
        ? peerAnchor.context_text.trim()
        : '')
  );

  const rawPeerId = typeof val.peer_node_id === 'string' && val.peer_node_id.trim()
    ? val.peer_node_id.trim()
    : (typeof val.other_node_id === 'string' && val.other_node_id.trim()
      ? val.other_node_id.trim()
      : (typeof ev.peer_node_id === 'string' && ev.peer_node_id.trim()
        ? ev.peer_node_id.trim()
        : anchorPeerId));
  const peerId = stripSentenceSuffix(rawPeerId);
  const rawBestMatchId = typeof val.best_match_unit_id === 'string' && val.best_match_unit_id.trim()
    ? val.best_match_unit_id.trim()
    : (typeof ev.best_match_unit_id === 'string' && ev.best_match_unit_id.trim() ? ev.best_match_unit_id.trim() : '');
  const bestMatchId = stripSentenceSuffix(rawBestMatchId);

  const appliesToNode = sigBaseId === baseNodeId
    || (kind === 'source_coverage' && bestMatchId === baseNodeId)
    || ((kind === 'cross_section_consistency' || kind === 'redundancy') && (anchorAId === baseNodeId || anchorBId === baseNodeId));
  if (!appliesToNode) return null;

  const factId = String(val.fact_id ?? ev.fact_id ?? sig.node_id ?? '').trim();
  const first = kind === 'source_coverage' ? `source_coverage:${factId || baseNodeId}` : baseNodeId;
  const second = peerId || bestMatchId || `${kind}:${sig.subkind ?? 'note'}`;
  const pairKey = makePairKey(first, second);
  if (pairKey && suppressedPairKeys.has(pairKey)) return null;

  const tier = formatConfidenceTier(sig.confidence);
  const currentText = String(anchorSelfText || val.text_a || ev.text_a || textById.get(baseNodeId) || textById.get(nodeId) || '').trim();

  if (kind === 'cross_section_consistency') {
    const peerText = String(anchorPeerText || val.text_b || ev.text_b || (peerId ? (textById.get(peerId) ?? '') : '')).trim();
    const rawPeerSection = peerAnchor?.section_heading
      ?? val.peer_section_heading
      ?? val.section_b_heading
      ?? ev.peer_section_heading
      ?? (peerId ? sectionTitleById?.get(peerId) : '');
    const peerSection = formatConciseTag(rawPeerSection, 18);
    const pillLabel = peerSection ? `Conflict vs ${peerSection}` : 'Cross-section conflict';
    return {
      priority,
      kind,
      nodeId,
      pillLabel,
      title: peerSection ? `Consistency vs ${peerSection}` : 'Cross-section consistency',
      tier,
      summary: peerSection
        ? `Related statement appears in ${peerSection} with differing details.`
        : 'Related statement appears in another section with differing details.',
      currentText,
      peerLabel: peerSection ? `${peerSection} passage` : 'Other section passage',
      peerText: peerText || 'Related passage in another section.',
      suppressionPair: { first, second },
    };
  }

  if (kind === 'source_coverage') {
    const factText = String(val.fact_text ?? ev.fact_text ?? '').trim();
    const simPct = formatPercent(val.best_similarity ?? ev.best_similarity);
    const topicTag = formatConciseTag(val.topic ?? val.source_title ?? ev.topic ?? ev.source_title, 18);
    const pillLabel = topicTag ? `Source: ${topicTag}` : 'Unaddressed source';
    return {
      priority,
      kind,
      nodeId,
      pillLabel,
      title: 'Source coverage',
      tier,
      summary: simPct
        ? `Attached source item relates to this passage (${simPct} overlap).`
        : 'Attached source item relates to this passage.',
      currentText,
      peerLabel: 'Source item',
      peerText: factText || 'Attached source material.',
      suppressionPair: { first, second },
    };
  }

  if (kind === 'section_pacing') {
    const observed = typeof val.observed === 'number' && Number.isFinite(val.observed) ? Math.round(val.observed) : null;
    const low = typeof val.low_bound === 'number' && Number.isFinite(val.low_bound) ? Math.round(val.low_bound) : null;
    const high = typeof val.high_bound === 'number' && Number.isFinite(val.high_bound) ? Math.round(val.high_bound) : null;
    const rawMissingMove = val.missing_move ?? val.missing_role ?? ev.missing_move ?? ev.missing_role;
    const missingSpec = getRoleSpec(rawMissingMove);
    const missingTag = missingSpec ? missingSpec.short : formatConciseTag(rawMissingMove, 16);
    const dir = typeof val.direction === 'string' ? val.direction.trim().toLowerCase() : '';
    let pillLabel = 'Section pacing';
    if (missingTag) {
      pillLabel = `Missing: ${missingTag}`;
    } else if (dir === 'below_envelope' || (observed !== null && low !== null && observed < low)) {
      pillLabel = 'Short section';
    } else if (dir === 'above_envelope' || (observed !== null && high !== null && observed > high)) {
      pillLabel = 'Long section';
    }
    const summary = missingTag
      ? `Expected section move (${missingTag}) does not appear in this section.`
      : (observed !== null && low !== null && high !== null
        ? `Section length is ${observed} words compared to the typical ${low}–${high} range.`
        : 'Section length differs from the typical range for this section type.');
    return {
      priority,
      kind,
      nodeId,
      pillLabel,
      title: 'Section pacing',
      tier,
      summary,
      currentText,
      peerLabel: 'Reference envelope',
      peerText: low !== null && high !== null ? `Typical range: ${low}–${high} words.` : 'Based on reference section pacing.',
      suppressionPair: { first, second },
    };
  }

  if (kind === 'redundancy') {
    const simPct = formatPercent(val.similarity ?? ev.similarity);
    const peerText = String(anchorPeerText || val.text_b || ev.text_b || (peerId ? (textById.get(peerId) ?? '') : '')).trim();
    return {
      priority,
      kind,
      nodeId,
      pillLabel: 'Repeated passage',
      title: 'Repeated passage',
      tier,
      summary: simPct
        ? `Similar wording appears in another passage (${simPct} similarity).`
        : 'Similar wording appears in another passage.',
      currentText,
      peerLabel: 'Matching passage',
      peerText: peerText || 'Related passage elsewhere in this document.',
      suppressionPair: { first, second },
    };
  }

  return {
    priority,
    kind: 'contextual_density',
    nodeId,
    pillLabel: 'Sparse detail',
    title: 'Contextual density',
    tier,
    summary: 'Passage has lower concrete-detail density than surrounding paragraphs.',
    currentText,
    peerLabel: 'Context',
    peerText: 'Descriptive observation for this paragraph.',
    suppressionPair: { first, second },
  };
}

/**
 * Select at most ONE calm, strictly non-directive paragraph guiding note for `nodeId`
 * following D-216 strict priority order:
 * 1. `cross_section_consistency`
 * 2. `source_coverage` (strictly silent when `sourcesAttached` is false)
 * 3. `section_pacing`
 * 4. `redundancy` (label: "Repeated passage") / `contextual_density` (label: "Sparse detail")
 *
 * When multiple distinct non-suppressed notes apply to `nodeId`, preserves `<= 1` pill per
 * paragraph and appends ` (+N)` to `pillLabel` (with `additionalCount: N`).
 *
 * @param {string} nodeId
 * @param {readonly StwSignal[]} signals
 * @param {{ sourcesAttached?: boolean, suppressedPairKeys?: ReadonlySet<string>, textById?: ReadonlyMap<string, string>, sectionTitleById?: ReadonlyMap<string, string> }} [opts]
 * @returns {(ParagraphGuidingNote & { additionalCount?: number }) | null}
 */
export function selectParagraphGuidingNote(nodeId, signals, opts = {}) {
  if (!nodeId || !Array.isArray(signals) || signals.length === 0) return null;
  const sourcesAttached = opts.sourcesAttached === true;
  const suppressed = opts.suppressedPairKeys ?? new Set();
  const textById = opts.textById ?? new Map();
  const sectionTitleById = opts.sectionTitleById;

  /** @type {ParagraphGuidingNote[]} */
  const candidates = [];
  /** @type {Set<string>} */
  const seenKeys = new Set();
  for (const sig of signals) {
    if (!sig || typeof sig !== 'object') continue;
    const note = buildGuidingNoteCandidate(sig, nodeId, textById, sourcesAttached, suppressed, sectionTitleById);
    if (!note) continue;
    const key = `${note.kind}:${makePairKey(note.suppressionPair.first, note.suppressionPair.second)}`;
    if (seenKeys.has(key)) continue;
    seenKeys.add(key);
    candidates.push(note);
  }
  if (candidates.length === 0) return null;
  candidates.sort((a, b) => a.priority - b.priority);
  const top = candidates[0];
  const additionalCount = candidates.length - 1;
  if (additionalCount > 0) {
    return {
      ...top,
      pillLabel: `${top.pillLabel} (+${additionalCount})`,
      additionalCount,
    };
  }
  return top;
}

/**
 * Extract all non-suppressed findings across the document for the sidebar `Issues` tab,
 * sorted by D-216 priority order and deduplicated by `kind + pairKey`.
 * @param {readonly StwSignal[]} signals
 * @param {{ sourcesAttached?: boolean, suppressedPairKeys?: ReadonlySet<string>, textById?: ReadonlyMap<string, string>, sectionTitleById?: ReadonlyMap<string, string> }} [opts]
 * @returns {ParagraphGuidingNote[]}
 */
export function extractAllIssues(signals, opts = {}) {
  if (!Array.isArray(signals) || signals.length === 0) return [];
  const sourcesAttached = opts.sourcesAttached === true;
  const suppressed = opts.suppressedPairKeys ?? new Set();
  const textById = opts.textById ?? new Map();
  const sectionTitleById = opts.sectionTitleById;
  /** @type {Set<string>} */
  const seenKeys = new Set();
  /** @type {ParagraphGuidingNote[]} */
  const items = [];

  for (const sig of signals) {
    if (!sig || typeof sig !== 'object') continue;
    const targetId = stripSentenceSuffix(sig.node_id);
    const note = buildGuidingNoteCandidate(sig, targetId, textById, sourcesAttached, suppressed, sectionTitleById);
    if (!note) continue;
    const key = `${note.kind}:${makePairKey(note.suppressionPair.first, note.suppressionPair.second)}`;
    if (seenKeys.has(key)) continue;
    seenKeys.add(key);
    items.push(note);
  }

  items.sort((a, b) => a.priority - b.priority);
  return items;
}

/**
 * Extract attached source coverage items. Strictly returns `[]` when `sourcesAttached` is false.
 * @param {readonly StwSignal[]} signals
 * @param {boolean} sourcesAttached
 * @returns {SourceCoverageEntry[]}
 */
export function extractSourceItems(signals, sourcesAttached) {
  if (!sourcesAttached || !Array.isArray(signals)) return [];
  /** @type {SourceCoverageEntry[]} */
  const out = [];
  /** @type {Set<string>} */
  const seen = new Set();

  for (const sig of signals) {
    if (!sig || sig.kind !== 'source_coverage') continue;
    const val = sig.value && typeof sig.value === 'object' && !Array.isArray(sig.value)
      ? /** @type {Record<string, any>} */ (sig.value)
      : {};
    const ev = val.evidence && typeof val.evidence === 'object' && !Array.isArray(val.evidence)
      ? /** @type {Record<string, any>} */ (val.evidence)
      : {};
    const factId = String(val.fact_id ?? ev.fact_id ?? sig.node_id ?? `src-${out.length + 1}`).trim();
    if (seen.has(factId)) continue;
    seen.add(factId);

    const factText = String(val.fact_text ?? ev.fact_text ?? 'Attached source item.').trim();
    const simPct = formatPercent(val.best_similarity ?? ev.best_similarity);
    const tier = formatConfidenceTier(sig.confidence);
    out.push({
      id: factId,
      factId,
      factText,
      nodeId: String(val.best_match_unit_id ?? ev.best_match_unit_id ?? sig.node_id ?? ''),
      tier,
      overlapLabel: simPct ? `${simPct} overlap` : tier,
      summary: simPct
        ? `Source statement shows ${simPct} topical overlap with the draft.`
        : 'Source statement relates to the current draft.',
    });
  }
  return out;
}
