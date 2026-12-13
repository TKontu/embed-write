// @ts-check
// OV-07: the one predicate for a sidecar's paragraph-level move labels, without imports. Production
// callers: comparison.js, minimap.js, issues.js and corrections.js, reached from editor/demo/app.js;
// AP-01 wires the app. O(1) per entry.

/**
 * OV-06: is this sidecar entry a block move, i.e. a move label of a whole paragraph-level block?
 * Entries of other overlays and the section-level and sentence-level move entries are not steps of
 * the sequence. 'moves' and 'paragraph' are DEFAULT_OVERLAY and DEFAULT_GRANULARITY of
 * decorations.js, written out because importing them would pull ProseMirror into this pure module.
 * @param {any} e
 * @returns {boolean}
 */
export const isBlockMove = (e) => Number.isInteger(e.block) && typeof e.move === 'string' && e.move !== ''
  && (e.overlay === undefined || e.overlay === 'moves')
  && (e.level === undefined || e.level === 'paragraph');
