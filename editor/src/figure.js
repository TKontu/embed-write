// @ts-check
// BH-02: figures with captions and automatic numbering. Pure ProseMirror commands, no schema change.
// Stored form: a figure is a paragraph whose only child is an image (docmodel blocks.js isFigure);
// its caption is the image title: `![alt](src "Caption")`. docmodel already parses and serializes
// the title (quotes and backslashes escaped), so a caption round-trips with no new syntax, and an
// untouched document is byte-identical. A following emphasis line was rejected: it is ordinary text
// that a writer may mean as body, so detecting it would misclassify paragraphs.
// Numbers are not stored: figureNumbers(doc) computes 1..N in document order. No cross-refs (BH-03).
// Ids: the new paragraph is made with id null; idPlugin gives it a ULID in the same history event.
// Production caller: none yet. All exports are unwired by design until a figure UI row.
import { TextSelection, NodeSelection } from '@milkdown/prose/state';
import { closeHistory } from '@milkdown/prose/history';
import { ownUndoStep } from './undostep.js';

/** @typedef {import('prosemirror-state').Command} Command */
/** @typedef {import('prosemirror-model').Node} PMNode */

/** @param {PMNode} n */
const isFigure = (n) => n.type.name === 'paragraph' && n.childCount === 1 && n.firstChild?.type.name === 'image';

/**
 * Figures in document order, numbered 1..N. `pos` is the paragraph's start.
 * @param {PMNode} doc
 * @returns {{ number: number, pos: number, src: string, alt: string | null, caption: string | null }[]}
 */
export function figureNumbers(doc) {
  /** @type {{ number: number, pos: number, src: string, alt: string | null, caption: string | null }[]} */
  const out = [];
  doc.descendants((n, pos) => {
    if (!isFigure(n)) return !n.isTextblock;
    const { src, alt, title } = /** @type {PMNode} */ (n.firstChild).attrs;
    out.push({ number: out.length + 1, pos, src, alt, caption: title });
    return false;
  });
  return out;
}

/**
 * Insert a figure (image `src`, caption `caption`; empty caption = none) as a new paragraph after
 * the textblock holding the selection end; the cursor goes after the image. One undo step. False
 * inside a code block or code span, or where a paragraph cannot go.
 * @param {string} src @param {string | null} [caption] @returns {Command}
 */
export const insertFigure = (src, caption = null) => (state, dispatch) => {
  const { schema } = state;
  const $to = state.selection.$to;
  const parent = $to.parent;
  if (!parent.isTextblock || parent.type.spec.code) return false;
  const isCode = (/** @type {PMNode | null} */ n) => !!n && n.marks.some((m) => m.type.name === 'code');
  if (isCode($to.nodeBefore) && isCode($to.nodeAfter)) return false;
  const at = $to.after();
  const para = schema.nodes.paragraph.create(null, schema.nodes.image.create({ src, title: caption || null }));
  const $at = state.doc.resolve(at);
  if (!$at.parent.canReplaceWith($at.index(), $at.index(), schema.nodes.paragraph)) return false;
  if (dispatch) {
    const tr = state.tr.insert(at, para);
    tr.setSelection(TextSelection.create(tr.doc, at + 2));
    dispatch(ownUndoStep(tr.scrollIntoView()));
  }
  return true;
};

/**
 * Set the caption of the figure at the selection (cursor in the figure paragraph, or the image
 * node-selected); empty or null removes it. One undo step. False when not in a figure.
 * @param {string | null} caption @returns {Command}
 */
export const setCaption = (caption) => (state, dispatch) => {
  const sel = state.selection;
  let pos = -1;
  if (sel instanceof NodeSelection && sel.node.type.name === 'image' && isFigure(sel.$from.parent)) pos = sel.from;
  else if (isFigure(sel.$head.parent)) pos = sel.$head.start();
  if (pos < 0) return false;
  if (dispatch) dispatch(closeHistory(state.tr.setNodeAttribute(pos, 'title', caption || null)));
  return true;
};
