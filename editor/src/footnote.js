// @ts-check
// BH-04 (footnote half): insert, delete and jump between GFM footnote references and definitions.
// Pure ProseMirror commands over docmodel's footnote_reference mark (a run of text holding the
// label) and footnote_definition block. No renumbering of existing labels (BH-03).
// Ids: the new footnote_definition and its paragraph are made with id null; idPlugin (docmodel)
// gives each a fresh ULID in the same history event (appendTransaction), the docmodel's rule for
// new nodes (NI-01/NI-04). Deleting removes nodes with their ids; undo restores them.
// Production callers: editor/demo/insert-bar.js (insertFootnote, goToFootnote, deleteFootnote via
// footnoteLabelAt) in `npm run demo`; the app shell (DE-04) does not call them yet.
import { TextSelection, Selection } from '@milkdown/prose/state';
import { closeHistory } from '@milkdown/prose/history';
import { ownUndoStep } from './undostep.js';

/** @typedef {import('prosemirror-state').Command} Command */
/** @typedef {import('prosemirror-state').EditorState} EditorState */
/** @typedef {import('prosemirror-model').Node} PMNode */
/** @typedef {import('prosemirror-model').Mark} PMMark */

/** @param {PMNode | null | undefined} n @returns {PMMark | undefined} */
const refOf = (n) => (n?.isText ? n.marks.find((m) => m.type.name === 'footnote_reference') : undefined);

/**
 * Every reference run (contiguous text with one equal footnote_reference mark), in document order.
 * @param {PMNode} doc @returns {{ from: number, to: number, label: string }[]}
 */
function referenceRuns(doc) {
  /** @type {{ from: number, to: number, label: string, mark: PMMark }[]} */
  const runs = [];
  doc.descendants((n, pos) => {
    const m = refOf(n);
    if (!m) return;
    const last = runs[runs.length - 1];
    if (last && last.to === pos && m.eq(last.mark)) last.to = pos + n.nodeSize;
    else runs.push({ from: pos, to: pos + n.nodeSize, label: m.attrs.label, mark: m });
  });
  return runs.map(({ from, to, label }) => ({ from, to, label }));
}

/**
 * Positions of the references with `label`, in document order (each run's text range).
 * @param {EditorState} state @param {string} label @returns {{ from: number, to: number }[]}
 */
export function footnoteReferencesFor(state, label) {
  return referenceRuns(state.doc).filter((r) => r.label === label).map(({ from, to }) => ({ from, to }));
}

/**
 * The first footnote_definition with `label` (node start and end), or null.
 * @param {EditorState} state @param {string} label @returns {{ from: number, to: number } | null}
 */
export function footnoteDefinitionFor(state, label) {
  /** @type {{ from: number, to: number } | null} */
  let r = null;
  state.doc.descendants((n, pos) => {
    if (r) return false;
    if (n.type.name === 'footnote_definition' && n.attrs.label === label) { r = { from: pos, to: pos + n.nodeSize }; return false; }
    return true;
  });
  return r;
}

/** The next free numeric label: max numeric label (references and definitions) + 1. @param {PMNode} doc */
function nextLabel(doc) {
  let max = 0;
  const see = (/** @type {string} */ l) => { if (/^[0-9]+$/.test(l)) max = Math.max(max, Number(l)); };
  for (const r of referenceRuns(doc)) see(r.label);
  doc.descendants((n) => { if (n.type.name === 'footnote_definition') see(n.attrs.label); });
  return String(max + 1);
}

/**
 * Insert a footnote at the selection end (a non-empty selection is kept): a reference with the next
 * free numeric label and an empty footnote_definition (one empty paragraph) at the end of the
 * document; the cursor goes into the definition. One undo step. False inside code (code block or
 * code span) and strictly inside an existing reference; the edges of a reference are allowed.
 * @returns {Command}
 */
export const insertFootnote = () => (state, dispatch) => {
  const { schema } = state;
  const $to = state.selection.$to;
  const parent = $to.parent;
  if (!parent.inlineContent || parent.type.spec.code) return false;
  const before = $to.nodeBefore; const after = $to.nodeAfter;
  const isCode = (/** @type {PMNode | null} */ n) => !!n && n.marks.some((m) => m.type.name === 'code');
  if (isCode(before) && isCode(after)) return false;
  const rb = refOf(before); const ra = refOf(after);
  if (rb && ra && rb.eq(ra)) return false;
  if (!parent.type.allowsMarkType(schema.marks.footnote_reference)) return false;
  if (dispatch) {
    const label = nextLabel(state.doc);
    const ref = schema.text(label, [schema.marks.footnote_reference.create({ label })]);
    const tr = state.tr.insert($to.pos, ref);
    const end = tr.doc.content.size;
    tr.insert(end, schema.nodes.footnote_definition.create({ label }, schema.nodes.paragraph.create()));
    tr.setSelection(TextSelection.create(tr.doc, end + 2));
    dispatch(ownUndoStep(tr.scrollIntoView()));
  }
  return true;
};

/**
 * Delete every reference with `label` and its definition(s); one undo step. False when the label
 * has neither. References with one label that come side by side are kept apart by referencePlugin.
 * @param {string} label @returns {Command}
 */
export const deleteFootnote = (label) => (state, dispatch) => {
  /** @type {{ from: number, to: number }[]} */
  const defs = [];
  state.doc.descendants((n, pos) => {
    if (n.type.name === 'footnote_definition' && n.attrs.label === label) { defs.push({ from: pos, to: pos + n.nodeSize }); return false; }
    return true;
  });
  // A reference nested in a definition being deleted collapses into it (A178): deleting it first
  // would leave the definition's range stale, so it would delete too much or throw.
  const refs = footnoteReferencesFor(state, label).filter((r) => !defs.some((d) => d.from <= r.from && r.to <= d.to));
  const ranges = [...refs, ...defs];
  if (!ranges.length) return false;
  if (dispatch) {
    const tr = state.tr;
    for (const r of ranges.sort((a, b) => b.from - a.from)) tr.delete(r.from, r.to);
    dispatch(closeHistory(tr));
  }
  return true;
};

/**
 * The footnote at the caret: a reference at either edge of the head or under it, else the innermost
 * enclosing definition, else null. The one rule behind footnoteLabelAt and goToFootnote.
 * @param {EditorState} state @returns {{ label: string, in: 'reference' | 'definition' } | null}
 */
function footnoteAt(state) {
  const $h = state.selection.$head;
  const m = refOf($h.nodeAfter) ?? refOf($h.nodeBefore);
  if (m) return { label: m.attrs.label, in: 'reference' };
  for (let depth = $h.depth; depth > 0; depth--) {
    const n = $h.node(depth);
    if (n.type.name === 'footnote_definition') return { label: n.attrs.label, in: 'definition' };
  }
  return null;
}

/**
 * Label of the footnote at the caret (the reference it touches, else the definition it is in), or
 * null. Production caller: editor/demo/insert-bar.js ("Delete footnote" passes it to deleteFootnote).
 * @param {EditorState} state @returns {string | null}
 */
export function footnoteLabelAt(state) {
  return footnoteAt(state)?.label ?? null;
}

/**
 * From a cursor touching a reference (either edge or inside) to the start of its definition's
 * content; from a cursor inside a definition to the start of its first reference. False otherwise
 * or when the target is missing.
 * @type {Command}
 */
export const goToFootnote = (state, dispatch) => {
  const at = footnoteAt(state);
  /** @type {Selection | null} */
  let sel = null;
  if (at?.in === 'reference') {
    const d = footnoteDefinitionFor(state, at.label);
    if (d) sel = Selection.near(state.doc.resolve(d.from + 1));
  } else if (at) {
    const r = footnoteReferencesFor(state, at.label)[0];
    if (r) sel = TextSelection.create(state.doc, r.from);
  }
  if (!sel) return false;
  dispatch?.(state.tr.setSelection(sel).scrollIntoView());
  return true;
};
