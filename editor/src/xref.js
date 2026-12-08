// @ts-check
// BH-03 (figures half): cross-references to figures that follow renumbering. Pure ProseMirror
// commands over BH-02 figures (figure.js), no schema change, no new syntax.
// Stored form: a figure's stable name is its image alt `fig:<name>`: `![fig:arch](a.png "Cap")`;
// a reference is an ordinary link whose href is the fragment `#fig:<name>`: `[Figure](#fig:arch)`.
// docmodel already parses and serializes both (alt and href kept verbatim), so references survive
// a Markdown round trip and an untouched document is byte-identical. `{#fig:name}` attributes were
// rejected: docmodel has no attribute syntax and would need a schema change. Names are limited to
// [A-Za-z0-9_-] so neither form ever needs escaping.
// Numbers are never stored: the link text is the fixed word "Figure"; figureRefs(doc) resolves each
// reference to figureNumbers order at read time, and a reference to no figure is reported dangling.
// Production caller: none yet. All exports are unwired by design until a cross-reference UI row.
import { NodeSelection } from '@milkdown/prose/state';
import { closeHistory } from '@milkdown/prose/history';
import { ownUndoStep } from './undostep.js';
import { figureNumbers } from './figure.js';

/** @typedef {import('prosemirror-state').Command} Command */
/** @typedef {import('prosemirror-model').Node} PMNode */

const NAME = /^[A-Za-z0-9_-]+$/;
const ALT = /^fig:([A-Za-z0-9_-]+)$/;
const HREF = /^#fig:([A-Za-z0-9_-]+)$/;

/** @param {PMNode} n */
const isFigure = (n) => n.type.name === 'paragraph' && n.childCount === 1 && n.firstChild?.type.name === 'image';

/**
 * Figure name -> number (figureNumbers order); the first figure with a name wins.
 * @param {PMNode} doc @returns {Map<string, number>}
 */
function namedNumbers(doc) {
  const m = new Map();
  for (const f of figureNumbers(doc)) {
    const k = ALT.exec(f.alt ?? '')?.[1];
    if (k && !m.has(k)) m.set(k, f.number);
  }
  return m;
}

/**
 * Every figure reference (contiguous link run with href `#fig:<name>`) in document order, with its
 * resolved number; `number` null and `dangling` true when no figure has that name.
 * @param {PMNode} doc
 * @returns {{ from: number, to: number, name: string, number: number | null, dangling: boolean }[]}
 */
export function figureRefs(doc) {
  const nums = namedNumbers(doc);
  /** @type {{ from: number, to: number, name: string, mark: import('prosemirror-model').Mark }[]} */
  const runs = [];
  doc.descendants((n, pos) => {
    if (!n.isText) return true;
    const m = n.marks.find((x) => x.type.name === 'link' && HREF.test(x.attrs.href ?? ''));
    if (!m) return false;
    const last = runs[runs.length - 1];
    if (last && last.to === pos && m.eq(last.mark)) last.to = pos + n.nodeSize;
    else runs.push({ from: pos, to: pos + n.nodeSize, name: /** @type {RegExpExecArray} */ (HREF.exec(m.attrs.href))[1], mark: m });
    return false;
  });
  return runs.map(({ from, to, name }) => {
    const number = nums.get(name) ?? null;
    return { from, to, name, number, dangling: number === null };
  });
}

/**
 * Insert a reference to the figure named `name` (text "Figure", link `#fig:<name>`) replacing the
 * selection. One undo step. False for an invalid or unknown name, or inside code.
 * @param {string} name @returns {Command}
 */
export const insertFigureRef = (name) => (state, dispatch) => {
  if (!NAME.test(name) || !namedNumbers(state.doc).has(name)) return false;
  const { $from, $to } = state.selection;
  const parent = $from.parent;
  if (!parent.inlineContent || parent.type.spec.code || $to.parent !== parent) return false;
  const code = state.schema.marks.inlineCode ?? state.schema.marks.code;
  const isCode = (/** @type {PMNode | null} */ n) => !!n && n.marks.some((m) => m.type.spec.code || m.type === code);
  if (isCode($from.nodeBefore) && isCode($from.nodeAfter)) return false;
  if (dispatch) {
    const link = state.schema.marks.link.create({ href: `#fig:${name}` });
    const text = state.schema.text('Figure', [link]);
    dispatch(ownUndoStep(state.tr.replaceSelectionWith(text, false).scrollIntoView()));
  }
  return true;
};

/**
 * Give the figure at the selection (cursor in its paragraph, or the image node-selected) the name
 * `name`, stored as its alt `fig:<name>`. One undo step. False for an invalid name or not in a figure.
 * @param {string} name @returns {Command}
 */
export const setFigureName = (name) => (state, dispatch) => {
  if (!NAME.test(name)) return false;
  const sel = state.selection;
  let pos = -1;
  if (sel instanceof NodeSelection && sel.node.type.name === 'image' && isFigure(sel.$from.parent)) pos = sel.from;
  else if (isFigure(sel.$head.parent)) pos = sel.$head.start();
  if (pos < 0) return false;
  if (dispatch) dispatch(closeHistory(state.tr.setNodeAttribute(pos, 'alt', `fig:${name}`)));
  return true;
};
