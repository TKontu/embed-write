// D-216 / D-208 / D-197 / D-194 / D-213: Calm, strictly non-directive signal formatting,
// paragraph guiding note selection, D-208 role palette, and issue/source extraction.

export interface StwSignal {
  node_id: string;
  level: string;
  kind: string;
  subkind?: string;
  value: unknown;
  confidence?: number;
  method_ref?: string;
  layer?: 'provisional' | 'confirmed' | string;
}

export interface BatchResultEntry {
  id?: string;
  node_id?: string;
  signals?: StwSignal[];
  result?: {
    node_id?: string;
    signals?: StwSignal[];
  };
}

export interface BatchResponse {
  results: BatchResultEntry[];
  sources_attached?: boolean;
}

export interface RoleSpec {
  key: string;
  short: string;
  label: string;
  description: string;
  color: string;
  cssSlug: string;
}

export interface MarkSpec {
  key: string;
  label: string;
  description: string;
}

/**
 * D-208 rhetorical role palette matching `scripts/build_showcase.py` (Paul Tol colorblind-safe)
 * and `editor/demo/` role names.
 */
export const ROLE_SPECS: readonly RoleSpec[] = Object.freeze([
  {
    key: 'provide_background_or_context',
    short: 'Background',
    label: 'Provide background',
    description: 'Gives prior context, literature framing, or domain background.',
    color: '#999933',
    cssSlug: 'background',
  },
  {
    key: 'propose_or_recommend',
    short: 'Propose',
    label: 'Propose / recommend',
    description: 'Introduces a proposed approach, framework, or design.',
    color: '#332288',
    cssSlug: 'propose',
  },
  {
    key: 'describe_method_or_procedure',
    short: 'Method',
    label: 'Describe method',
    description: 'Describes an experimental setup, algorithm, or procedure.',
    color: '#0077BB',
    cssSlug: 'method',
  },
  {
    key: 'report_finding_or_observation',
    short: 'Finding',
    label: 'Report finding',
    description: 'Reports an empirical observation or measured outcome.',
    color: '#117733',
    cssSlug: 'finding',
  },
  {
    key: 'explain_mechanism_or_cause',
    short: 'Mechanism',
    label: 'Explain mechanism',
    description: 'Explains why a behavior or outcome occurs.',
    color: '#44AA99',
    cssSlug: 'mechanism',
  },
  {
    key: 'compare_or_contrast',
    short: 'Compare',
    label: 'Compare / contrast',
    description: 'Contrasts or compares two methods, settings, or outcomes.',
    color: '#EE7733',
    cssSlug: 'compare',
  },
  {
    key: 'define_or_classify',
    short: 'Define',
    label: 'Define / classify',
    description: 'Defines a term, category, or formal notion.',
    color: '#AA4499',
    cssSlug: 'define',
  },
  {
    key: 'state_limitation_or_caveat',
    short: 'Limitation',
    label: 'State limitation / caveat',
    description: 'States a boundary, constraint, or caveat of a method or result.',
    color: '#882255',
    cssSlug: 'limitation',
  },
  {
    key: 'other',
    short: 'Other',
    label: 'Other',
    description: 'Passage outside the eight named rhetorical roles.',
    color: '#777777',
    cssSlug: 'other',
  },
]);

export const MARK_SPECS: readonly MarkSpec[] = Object.freeze([
  { key: 'hedged', label: 'hedged', description: 'Uses cautious or qualified phrasing.' },
  { key: 'cites_source', label: 'cites source', description: 'References external literature or cited work.' },
  { key: 'quantified', label: 'quantified', description: 'Includes explicit numbers, counts, or magnitudes.' },
  { key: 'evaluative', label: 'evaluative', description: 'Expresses a descriptive assessment of behavior or trade-offs.' },
  { key: 'comparative_or_contrastive', label: 'comparative', description: 'Marks a comparison or contrast between alternatives.' },
  { key: 'causal_or_explanatory', label: 'causal', description: 'Expresses a cause, effect, or explanatory link.' },
  { key: 'signposting_or_metadiscourse', label: 'signposting', description: 'Guides the reader through structure or argument flow.' },
  { key: 'states_own_conclusion', label: 'own conclusion', description: 'States a claim or takeaway attributed to this text.' },
]);

const ROLE_ALIAS_MAP: Record<string, RoleSpec> = (() => {
  const map: Record<string, RoleSpec> = {};
  for (const spec of ROLE_SPECS) {
    map[spec.key] = spec;
    map[spec.cssSlug] = spec;
    map[spec.short.toLowerCase()] = spec;
  }
  // Demo genre aliases
  const bySlug = (slug: string): RoleSpec => ROLE_SPECS.find((r) => r.cssSlug === slug) ?? ROLE_SPECS[ROLE_SPECS.length - 1];
  map['context'] = bySlug('background');
  map['gap'] = bySlug('limitation');
  map['implication'] = bySlug('propose');
  return map;
})();

export function resolveRoleSpec(rawRole: unknown): RoleSpec | null {
  if (typeof rawRole !== 'string') return null;
  const key = rawRole.trim().toLowerCase();
  if (!key) return null;
  return ROLE_ALIAS_MAP[key] ?? null;
}

/** Strict D-216 priority order for paragraph-level guiding notes (<= 1 pill per paragraph). */
export const GUIDING_NOTE_PRIORITY = Object.freeze([
  'cross_section_consistency',
  'source_coverage',
  'section_pacing',
  'redundancy',
  'contextual_density',
] as const);

export type GuidingNoteKind = (typeof GUIDING_NOTE_PRIORITY)[number];
export type ConfidenceTier = 'High' | 'Moderate' | 'Low';

/**
 * Map a numeric confidence/similarity `[0, 1]` to a calm verbal tier (`High` / `Moderate` / `Low`)
 * so the UI never displays raw `/\b0\.\d{3,}/` floats.
 */
export function formatConfidenceTier(value: unknown): ConfidenceTier {
  const n = typeof value === 'number' && Number.isFinite(value) ? value : 0;
  if (n >= 0.8) return 'High';
  if (n >= 0.55) return 'Moderate';
  return 'Low';
}

/**
 * Format a `[0, 1]` ratio as a rounded integer percentage (e.g. `91%`).
 */
export function formatPercent(value: unknown): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '';
  return `${Math.round(Math.max(0, Math.min(1, value)) * 100)}%`;
}

/**
 * Canonical symmetric key for RD-03 `"Mark intentional"` suppression.
 */
export function makePairKey(first: string, second: string): string {
  const a = String(first ?? '').trim();
  const b = String(second ?? '').trim();
  if (!a && !b) return '';
  return a <= b ? `${a}||${b}` : `${b}||${a}`;
}

export interface ParagraphGuidingNote {
  priority: number;
  kind: GuidingNoteKind;
  nodeId: string;
  pillLabel: string;
  title: string;
  tier: ConfidenceTier;
  summary: string;
  currentText: string;
  peerLabel: string;
  peerText: string;
  suppressionPair: { first: string; second: string };
}

export interface SourceCoverageEntry {
  id: string;
  factId: string;
  factText: string;
  nodeId: string;
  tier: ConfidenceTier;
  overlapLabel: string;
  summary: string;
}

export function flattenBatchSignals(response: BatchResponse | null | undefined): StwSignal[] {
  if (!response || !Array.isArray(response.results)) return [];
  const out: StwSignal[] = [];
  for (const entry of response.results) {
    if (!entry || typeof entry !== 'object') continue;
    const inner = entry.result && typeof entry.result === 'object' ? entry.result : entry;
    const fallbackId = typeof inner.node_id === 'string' ? inner.node_id : typeof entry.id === 'string' ? entry.id : '';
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

export function extractParagraphRole(nodeId: string, signals: readonly StwSignal[]): RoleSpec | null {
  for (const sig of signals) {
    if (!sig || sig.node_id !== nodeId || sig.kind !== 'move') continue;
    const val = sig.value && typeof sig.value === 'object' && !Array.isArray(sig.value)
      ? (sig.value as Record<string, unknown>)
      : null;
    const rawRole = val ? (val.role ?? val.move ?? val.label) : sig.value;
    const resolved = resolveRoleSpec(rawRole);
    if (resolved) return resolved;
  }
  return null;
}

function buildGuidingNoteCandidate(
  sig: StwSignal,
  nodeId: string,
  textById: ReadonlyMap<string, string>,
  sourcesAttached: boolean,
  suppressedPairKeys: ReadonlySet<string>,
): ParagraphGuidingNote | null {
  const kind = sig.kind as GuidingNoteKind;
  const priority = GUIDING_NOTE_PRIORITY.indexOf(kind);
  if (priority < 0) return null;
  if (kind === 'source_coverage' && !sourcesAttached) return null;

  const val =
    sig.value && typeof sig.value === 'object' && !Array.isArray(sig.value)
      ? (sig.value as Record<string, unknown>)
      : {};
  const ev =
    val.evidence && typeof val.evidence === 'object' && !Array.isArray(val.evidence)
      ? (val.evidence as Record<string, unknown>)
      : {};

  const peerId =
    typeof val.peer_node_id === 'string' && val.peer_node_id.trim()
      ? val.peer_node_id.trim()
      : typeof val.other_node_id === 'string' && val.other_node_id.trim()
        ? val.other_node_id.trim()
        : typeof ev.peer_node_id === 'string' && ev.peer_node_id.trim()
          ? ev.peer_node_id.trim()
          : '';
  const bestMatchId =
    typeof val.best_match_unit_id === 'string' && val.best_match_unit_id.trim()
      ? val.best_match_unit_id.trim()
      : typeof ev.best_match_unit_id === 'string' && ev.best_match_unit_id.trim()
        ? ev.best_match_unit_id.trim()
        : '';

  const appliesToNode = sig.node_id === nodeId || (kind === 'source_coverage' && bestMatchId === nodeId);
  if (!appliesToNode) return null;

  const factId = String(val.fact_id ?? ev.fact_id ?? sig.node_id ?? '').trim();
  const first = kind === 'source_coverage' ? `source_coverage:${factId || nodeId}` : nodeId;
  const second = peerId || bestMatchId || `${kind}:${sig.subkind ?? 'note'}`;
  const pairKey = makePairKey(first, second);
  if (pairKey && suppressedPairKeys.has(pairKey)) return null;

  const tier = formatConfidenceTier(sig.confidence);
  const currentText = String(val.text_a ?? ev.text_a ?? textById.get(nodeId) ?? '').trim();

  if (kind === 'cross_section_consistency') {
    const peerText = String(val.text_b ?? ev.text_b ?? (peerId ? textById.get(peerId) ?? '' : '')).trim();
    return {
      priority,
      kind,
      nodeId,
      pillLabel: 'Cross-section note',
      title: 'Cross-section consistency',
      tier,
      summary: 'Related statement appears in another section with differing details.',
      currentText,
      peerLabel: 'Other section passage',
      peerText: peerText || 'Related passage in another section.',
      suppressionPair: { first, second },
    };
  }

  if (kind === 'source_coverage') {
    const factText = String(val.fact_text ?? ev.fact_text ?? '').trim();
    const simPct = formatPercent(val.best_similarity ?? ev.best_similarity);
    return {
      priority,
      kind,
      nodeId,
      pillLabel: 'Source note',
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
    const summary =
      observed !== null && low !== null && high !== null
        ? `Section length is ${observed} words compared to the typical ${low}–${high} range.`
        : 'Section length differs from the typical range for this section type.';
    return {
      priority,
      kind,
      nodeId,
      pillLabel: 'Section pacing',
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
    const peerText = String(val.text_b ?? ev.text_b ?? (peerId ? textById.get(peerId) ?? '' : '')).trim();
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
    pillLabel: 'Passage density',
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
 * following D-216 priority order.
 */
export function selectParagraphGuidingNote(
  nodeId: string,
  signals: readonly StwSignal[],
  opts: {
    sourcesAttached?: boolean;
    suppressedPairKeys?: ReadonlySet<string>;
    textById?: ReadonlyMap<string, string>;
  } = {},
): ParagraphGuidingNote | null {
  if (!nodeId || !Array.isArray(signals) || signals.length === 0) return null;
  const sourcesAttached = opts.sourcesAttached === true;
  const suppressed = opts.suppressedPairKeys ?? new Set<string>();
  const textById = opts.textById ?? new Map<string, string>();

  const candidates: ParagraphGuidingNote[] = [];
  for (const sig of signals) {
    if (!sig || typeof sig !== 'object') continue;
    const note = buildGuidingNoteCandidate(sig, nodeId, textById, sourcesAttached, suppressed);
    if (note) candidates.push(note);
  }
  if (candidates.length === 0) return null;
  candidates.sort((a, b) => a.priority - b.priority);
  return candidates[0];
}

/**
 * Extract all non-suppressed findings across the document for the right-sidebar `Issues` tab,
 * sorted by D-216 priority order. Deduplicates by pairKey.
 */
export function extractAllIssues(
  signals: readonly StwSignal[],
  opts: {
    sourcesAttached?: boolean;
    suppressedPairKeys?: ReadonlySet<string>;
    textById?: ReadonlyMap<string, string>;
  } = {},
): ParagraphGuidingNote[] {
  const sourcesAttached = opts.sourcesAttached === true;
  const suppressed = opts.suppressedPairKeys ?? new Set<string>();
  const textById = opts.textById ?? new Map<string, string>();
  const seenKeys = new Set<string>();
  const items: ParagraphGuidingNote[] = [];

  for (const sig of signals) {
    if (!sig || typeof sig !== 'object') continue;
    const targetId = sig.node_id;
    const note = buildGuidingNoteCandidate(sig, targetId, textById, sourcesAttached, suppressed);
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
 */
export function extractSourceItems(
  signals: readonly StwSignal[],
  sourcesAttached: boolean,
): SourceCoverageEntry[] {
  if (!sourcesAttached) return [];
  const out: SourceCoverageEntry[] = [];
  const seen = new Set<string>();

  for (const sig of signals) {
    if (!sig || sig.kind !== 'source_coverage') continue;
    const val =
      sig.value && typeof sig.value === 'object' && !Array.isArray(sig.value)
        ? (sig.value as Record<string, unknown>)
        : {};
    const ev =
      val.evidence && typeof val.evidence === 'object' && !Array.isArray(val.evidence)
        ? (val.evidence as Record<string, unknown>)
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
