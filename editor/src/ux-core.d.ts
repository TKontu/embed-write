// D-217 / D-216 / D-208 / D-197 / D-194 / D-213 / I8 / I9:
// Companion TypeScript declarations for editor/src/ux-core.js.

export declare const DEFAULT_BACKEND_URL: 'http://127.0.0.1:8765';

export declare class LoopbackGuardError extends Error {
  constructor(message: string);
}

export declare function assertLoopbackUrl(rawUrl: string): string;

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

export interface LegendConfidenceKeyItem {
  variant: 'solid' | 'soft';
  sampleLabel: string;
  sampleColor: string;
  text: string;
}

export interface LegendSpec {
  title: string;
  rolesTitle: string;
  marksTitle: string;
  confidenceKey: readonly LegendConfidenceKeyItem[];
  roles: readonly RoleSpec[];
  marks: readonly MarkSpec[];
}

export declare const ROLE_SPECS: readonly RoleSpec[];
export declare const MARK_SPECS: readonly MarkSpec[];
export declare const DEFAULT_ROLE_HIGH_CONFIDENCE: number;
export declare const LEGEND_CONFIDENCE_KEY: readonly LegendConfidenceKeyItem[];
export declare const LEGEND_SPEC: LegendSpec;
export declare function getLegendSpec(): LegendSpec;

export declare function getRoleSpec(rawRole: unknown): RoleSpec | null;
export declare const resolveRoleSpec: typeof getRoleSpec;
export declare function getMarkSpec(rawMark: unknown): MarkSpec | null;

export declare const FORBIDDEN_I8_RE: RegExp;
export declare const FORBIDDEN_D197_RE: RegExp;
export declare const RAW_FLOAT_RE: RegExp;

export declare function isNonDirectiveText(raw: unknown): boolean;
export declare function sanitizeObjectiveText(raw: unknown): string;
export declare function hasRawFloat(text: unknown): boolean;

export type ConfidenceTier = 'High' | 'Moderate' | 'Low';

export declare function formatConfidenceTier(value: unknown): ConfidenceTier;
export declare function formatPercent(value: unknown): string;

export declare const GUIDING_NOTE_PRIORITY: readonly [
  'cross_section_consistency',
  'source_coverage',
  'section_pacing',
  'redundancy',
  'contextual_density',
];

export type GuidingNoteKind = (typeof GUIDING_NOTE_PRIORITY)[number];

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
  additionalCount?: number;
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

export declare function makePairKey(first: unknown, second: unknown): string;

export declare function stripSentenceSuffix(id: unknown): string;

export declare function flattenBatchSignals(response: BatchResponse | null | undefined): StwSignal[];

export declare function extractParagraphRole(nodeId: string, signals: readonly StwSignal[]): RoleSpec | null;

export declare function selectParagraphGuidingNote(
  nodeId: string,
  signals: readonly StwSignal[],
  opts?: {
    sourcesAttached?: boolean;
    suppressedPairKeys?: ReadonlySet<string>;
    textById?: ReadonlyMap<string, string>;
    sectionTitleById?: ReadonlyMap<string, string>;
  },
): ParagraphGuidingNote | null;

export declare function extractAllIssues(
  signals: readonly StwSignal[],
  opts?: {
    sourcesAttached?: boolean;
    suppressedPairKeys?: ReadonlySet<string>;
    textById?: ReadonlyMap<string, string>;
    sectionTitleById?: ReadonlyMap<string, string>;
  },
): ParagraphGuidingNote[];

export declare function extractSourceItems(
  signals: readonly StwSignal[],
  sourcesAttached: boolean,
): SourceCoverageEntry[];
