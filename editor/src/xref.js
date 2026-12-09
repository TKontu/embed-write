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
// Tables and sections (A175): a table's or a heading's stable name is an html_block holding exactly
// `<!-- tbl:<name> -->` / `<!-- sec:<name> -->` that is the node's previous sibling; a reference is
// a link `[Table](#tbl:<name>)` / `[Section](#sec:<name>)`. docmodel keeps html_block values and
// hrefs verbatim, so both round-trip byte-identically (blank-line separated) with no schema change.
// Inline HTML in a heading was rejected (docmodel refuses inline html), `{#sec:x}` too (no attribute
// syntax: it stays visible heading text), and a table has no attribute or caption slot. Numbers:
// tableNumbers (table.js, 1..N) and sectionNumbers (sections.js, 1, 1.1, ...), resolved at read time.
// Production caller: none yet. All exports are unwired by design until a cross-reference UI row.
import { NodeSelection } from '@milkdown/prose/state';
import { closeHistory } from '@milkdown/prose/history';
import { ownUndoStep } from './undostep.js';
import { figureNumbers } from './figure.js';
import { tableNumbers } from './table.js';
import { sectionNumbers } from './sections.js';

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
  return refsTo(doc, HREF, namedNumbers(doc));
}

/**
 * @template T
 * @param {PMNode} doc @param {RegExp} href @param {Map<string, T>} nums
 * @returns {{ from: number, to: number, name: string, number: T | null, dangling: boolean }[]}
 */
function refsTo(doc, href, nums) {
  /** @type {{ from: number, to: number, name: string, mark: import('prosemirror-model').Mark }[]} */
  const runs = [];
  doc.descendants((n, pos) => {
    if (!n.isText) return true;
    const m = n.marks.find((x) => x.type.name === 'link' && href.test(x.attrs.href ?? ''));
    if (!m) return false;
    const last = runs[runs.length - 1];
    if (last && last.to === pos && m.eq(last.mark)) last.to = pos + n.nodeSize;
    else runs.push({ from: pos, to: pos + n.nodeSize, name: /** @type {RegExpExecArray} */ (href.exec(m.attrs.href))[1], mark: m });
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
export const insertFigureRef = (name) => insertRef(name, 'fig', 'Figure', namedNumbers);

/**
 * @param {string} name @param {string} kind @param {string} word
 * @param {(doc: PMNode) => Map<string, unknown>} names @returns {Command}
 */
const insertRef = (name, kind, word, names) => (state, dispatch) => {
  if (!NAME.test(name) || !names(state.doc).has(name)) return false;
  const { $from, $to } = state.selection;
  const parent = $from.parent;
  if (!parent.inlineContent || parent.type.spec.code || $to.parent !== parent) return false;
  const code = state.schema.marks.inlineCode ?? state.schema.marks.code;
  const isCode = (/** @type {PMNode | null} */ n) => !!n && n.marks.some((m) => m.type.spec.code || m.type === code);
  if (isCode($from.nodeBefore) && isCode($from.nodeAfter)) return false;
  if (dispatch) {
    const link = state.schema.marks.link.create({ href: `#${kind}:${name}` });
    const text = state.schema.text(word, [link]);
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

const TBL_HREF = /^#tbl:([A-Za-z0-9_-]+)$/;
const SEC_HREF = /^#sec:([A-Za-z0-9_-]+)$/;

/**
 * The name in the html_block right before the node at `pos` (`<!-- kind:name -->`), or null.
 * @param {PMNode} doc @param {number} pos @param {string} kind @returns {string | null}
 */
function nameBefore(doc, pos, kind) {
  const prev = doc.resolve(pos).nodeBefore;
  if (prev?.type.name !== 'html_block') return null;
  return new RegExp(`^<!-- ${kind}:([A-Za-z0-9_-]+) -->$`).exec(prev.attrs.value ?? '')?.[1] ?? null;
}

/**
 * @template T
 * @param {PMNode} doc @param {{ pos: number, number: T }[]} list @param {string} kind
 * @returns {Map<string, T>} name -> number; the first node with a name wins
 */
function names(doc, list, kind) {
  const m = new Map();
  for (const x of list) {
    const k = nameBefore(doc, x.pos, kind);
    if (k && !m.has(k)) m.set(k, x.number);
  }
  return m;
}

/** @param {PMNode} doc */
const tableNames = (doc) => names(doc, tableNumbers(doc), 'tbl');
/** @param {PMNode} doc */
const sectionNames = (doc) => names(doc, sectionNumbers(doc), 'sec');

/**
 * Every table reference (link `#tbl:<name>`) in document order with its number (tableNumbers
 * order); dangling when no table has that name.
 * @param {PMNode} doc
 */
export const tableRefs = (doc) => refsTo(doc, TBL_HREF, tableNames(doc));

/**
 * Every section reference (link `#sec:<name>`) in document order with its number (sectionNumbers
 * scheme, a string such as '2.1'); dangling when no heading has that name.
 * @param {PMNode} doc
 */
export const sectionRefs = (doc) => refsTo(doc, SEC_HREF, sectionNames(doc));

/**
 * Insert `[Table](#tbl:<name>)` replacing the selection. One undo step; typing after is its own.
 * False for an invalid or unknown name, or inside code.
 * @param {string} name @returns {Command}
 */
export const insertTableRef = (name) => insertRef(name, 'tbl', 'Table', tableNames);

/**
 * Insert `[Section](#sec:<name>)` replacing the selection. One undo step; typing after is its own.
 * False for an invalid or unknown name, or inside code.
 * @param {string} name @returns {Command}
 */
export const insertSectionRef = (name) => insertRef(name, 'sec', 'Section', sectionNames);

/**
 * @param {string} kind @param {(state: import('prosemirror-state').EditorState) => number} target
 * @returns {(name: string) => Command}
 */
const setName = (kind, target) => (name) => (state, dispatch) => {
  if (!NAME.test(name)) return false;
  const pos = target(state);
  if (pos < 0) return false;
  if (dispatch) {
    const value = `<!-- ${kind}:${name} -->`;
    const prev = state.doc.resolve(pos).nodeBefore;
    const tr = state.tr;
    if (nameBefore(state.doc, pos, kind) !== null && prev) tr.setNodeAttribute(pos - prev.nodeSize, 'value', value);
    else tr.insert(pos, state.schema.nodes.html_block.create({ value }));
    dispatch(ownUndoStep(tr));
  }
  return true;
};

/**
 * Name the table holding the selection head: an html_block `<!-- tbl:<name> -->` before it,
 * replacing an existing tbl name block. One undo step. False for an invalid name or not in a table.
 */
export const setTableName = setName('tbl', (state) => {
  const $h = state.selection.$head;
  for (let d = $h.depth; d > 0; d--) if ($h.node(d).type.name === 'table') return $h.before(d);
  return -1;
});

/**
 * Name the top-level heading holding the selection head: an html_block `<!-- sec:<name> -->` before
 * it, replacing an existing sec name block. One undo step. False for an invalid name or not in a
 * top-level heading (only those are numbered).
 */
export const setSectionName = setName('sec', (state) => {
  const $h = state.selection.$head;
  return $h.depth === 1 && $h.parent.type.name === 'heading' ? $h.before(1) : -1;
});
