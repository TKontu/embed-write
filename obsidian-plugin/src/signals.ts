// D-217: Thin adapter re-export over the single shared framework-free UX policy core.
// Zero duplicated runtime logic; all edits happen in editor/src/ux-core.js.

export {
  ROLE_SPECS,
  MARK_SPECS,
  DEFAULT_ROLE_HIGH_CONFIDENCE,
  LEGEND_CONFIDENCE_KEY,
  LEGEND_SPEC,
  getLegendSpec,
  getRoleSpec,
  resolveRoleSpec,
  getMarkSpec,
  GUIDING_NOTE_PRIORITY,
  formatConfidenceTier,
  formatPercent,
  makePairKey,
  flattenBatchSignals,
  extractParagraphRole,
  selectParagraphGuidingNote,
  extractAllIssues,
  extractSourceItems,
  isNonDirectiveText,
  sanitizeObjectiveText,
  hasRawFloat,
} from '../../editor/src/ux-core.js';

export type {
  StwSignal,
  BatchResultEntry,
  BatchResponse,
  RoleSpec,
  MarkSpec,
  LegendConfidenceKeyItem,
  LegendSpec,
  GuidingNoteKind,
  ConfidenceTier,
  ParagraphGuidingNote,
  SourceCoverageEntry,
} from '../../editor/src/ux-core.js';
