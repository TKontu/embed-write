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
// Deleted targets (A177): a name block belongs to the table/heading right after it, so deleting the
// target would hand the name to whatever table/heading follows. nameCleanupPlugin (an
// appendTransaction) removes the name block of every target a non-history transaction deleted,
// when the block itself survived; as an appended transaction it joins the deleting transaction's
// undo step, so one undo restores target, name and reference number. Chosen as the smallest
// mechanism: no stored-form change, and it acts only on what this editor deleted, so a loaded
// file's orphan or detached name blocks are never touched (detachedNames reports them).
// duplicateNames reports names a later target loses (the first keeps it, as figures).
// Cut and paste (A179): a cut removes the name like a delete (so no other target inherits it while
// it sits on the clipboard), and nameCleanupPlugin remembers it with the cut target; a paste that
// inserts an equal top-level table/heading (ids aside) gives the name back, once, unless another
// target already holds it. The clipboard never carries a name (render.js clipboardSerializer writes
// name blocks empty), so a copy can never duplicate one. Chosen over carrying the name in the
// clipboard HTML: paste.js never creates html_block from HTML (by design), copy vs cut would need
// telling apart in the serializer, and the memory needs no stored-form or schema change.
// Production callers: nameCleanupPlugin is registered by createEditor; namedTargets and the
// commands by demo/xref-bar.js (BH-08).
import { NodeSelection, Plugin, PluginKey } from '@milkdown/prose/state';
import { closeHistory, isHistoryTransaction } from '@milkdown/prose/history';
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

const NAME_BLOCK = /^<!-- (tbl|sec):([A-Za-z0-9_-]+) -->$/;

/**
 * Is `n` (child of `parent`) a target that a `kind` name block can name?
 * @param {string} kind @param {PMNode | null} n @param {PMNode} parent
 */
const isTarget = (kind, n, parent) => !!n && (kind === 'tbl' ? n.type.name === 'table'
  : n.type.name === 'heading' && parent.type.name === 'doc');

/**
 * Every tbl/sec name block in document order with the target it names (null when the next sibling
 * is not a target of its kind).
 * @param {PMNode} doc
 * @returns {{ kind: string, name: string, pos: number, size: number, target: { pos: number, size: number } | null }[]}
 */
function nameBlocks(doc) {
  /** @type {ReturnType<typeof nameBlocks>} */
  const out = [];
  doc.descendants((n, pos, parent, index) => {
    if (n.type.name !== 'html_block') return !n.isTextblock;
    const m = NAME_BLOCK.exec(n.attrs.value ?? '');
    if (m && parent) {
      const next = parent.maybeChild(index + 1);
      out.push({ kind: m[1], name: m[2], pos, size: n.nodeSize,
        target: isTarget(m[1], next, parent) && next ? { pos: pos + n.nodeSize, size: next.nodeSize } : null });
    }
    return false;
  });
  return out;
}

/**
 * Name blocks that name nothing (their next sibling is not a table / top-level heading), e.g. left
 * in a file by another tool. Reported, never changed or thrown.
 * @param {PMNode} doc @returns {{ kind: string, name: string, pos: number }[]}
 */
export const detachedNames = (doc) => nameBlocks(doc).filter((b) => !b.target)
  .map(({ kind, name, pos }) => ({ kind, name, pos }));

/**
 * Names given to more than one target of a kind (fig, tbl, sec): one entry per losing (later)
 * target, at its name's position; the first target keeps the name.
 * @param {PMNode} doc @returns {{ kind: string, name: string, pos: number }[]}
 */
export function duplicateNames(doc) {
  /** @type {{ kind: string, name: string, pos: number }[]} */
  const out = [];
  const seen = new Set();
  /** @param {string} kind @param {string} name @param {number} pos */
  const add = (kind, name, pos) => {
    if (seen.has(`${kind}:${name}`)) out.push({ kind, name, pos });
    else seen.add(`${kind}:${name}`);
  };
  for (const f of figureNumbers(doc)) { const k = ALT.exec(f.alt ?? '')?.[1]; if (k) add('fig', k, f.pos); }
  for (const b of nameBlocks(doc)) if (b.target) add(b.kind, b.name, b.pos);
  return out;
}

/**
 * Every named figure, table and top-level section in figure, table, section order, with its kind,
 * name, position (the figure's paragraph, the table, the heading) and current number; the first
 * target holding a name keeps it (as the reference commands resolve it). Parsed by this module's
 * own name forms (ALT, nameBefore). Production caller: demo/xref-bar.js (the Reference… list).
 * @param {PMNode} doc
 * @returns {{ kind: 'fig' | 'tbl' | 'sec', name: string, pos: number, number: number | string }[]}
 */
export function namedTargets(doc) {
  /** @type {ReturnType<typeof namedTargets>} */
  const out = [];
  const seen = new Set();
  /** @param {'fig' | 'tbl' | 'sec'} kind @param {string | null | undefined} name @param {number} pos @param {number | string} number */
  const add = (kind, name, pos, number) => {
    if (!name || seen.has(`${kind}:${name}`)) return;
    seen.add(`${kind}:${name}`);
    out.push({ kind, name, pos, number });
  };
  for (const f of figureNumbers(doc)) add('fig', ALT.exec(f.alt ?? '')?.[1], f.pos, f.number);
  for (const t of tableNumbers(doc)) add('tbl', nameBefore(doc, t.pos, 'tbl'), t.pos, t.number);
  for (const s of sectionNumbers(doc)) add('sec', nameBefore(doc, s.pos, 'sec'), s.pos, s.number);
  return out;
}

/**
 * Removes the name block of a table/heading that a transaction deleted (see the module comment).
 * Production caller: createEditor.
 * @returns {import('prosemirror-state').Plugin}
 */
export function nameCleanupPlugin() {
  /** Names removed by the last cut, with the target they named (A179). */
  /** @type {{ kind: string, name: string, node: PMNode }[]} */
  let cutNames = [];
  return new Plugin({
    key: new PluginKey('bh03-name-cleanup'),
    appendTransaction(trs, oldState, newState) {
      const changed = trs.filter((t) => t.docChanged);
      if (!changed.length || changed.some(isHistoryTransaction)) return null;
      if (changed.some((t) => t.getMeta('uiEvent') === 'paste')) return restoreCutNames(changed, newState, cutNames);
      const isCut = changed.some((t) => t.getMeta('uiEvent') === 'cut');
      if (isCut) cutNames = [];
      // Old document of the first changing transaction; map through all of them.
      const doc = changed[0].before;
      const maps = changed.flatMap((t) => t.mapping.maps);
      // The token after `p` (a node's opening) deleted by any of the transactions?
      const mapRes = (/** @type {number} */ p) => maps.reduce((r, m) => {
        if (r.del) return r;
        const x = m.mapResult(r.pos, 1);
        return { pos: x.pos, del: x.deletedAfter };
      }, { pos: p, del: false });
      const tr = newState.tr;
      for (const b of nameBlocks(doc)) {
        if (!b.target || !mapRes(b.target.pos).del) continue;
        const node = doc.nodeAt(b.target.pos);
        if (isCut && node) cutNames.push({ kind: b.kind, name: b.name, node });
        const kept = mapRes(b.pos);
        if (kept.del) continue;
        const at = tr.mapping.map(kept.pos, 1);
        const n = tr.doc.nodeAt(at);
        if (n?.type.name === 'html_block' && n.attrs.value === `<!-- ${b.kind}:${b.name} -->`) tr.delete(at, at + n.nodeSize);
      }
      return tr.docChanged ? tr : null;
    },
  });
}

/** JSON of a node without its id attributes (ids are reassigned on paste). @param {PMNode} n */
const shape = (n) => JSON.stringify(n.toJSON(), (k, v) => (k === 'id' ? undefined : v));

/**
 * After a paste: give each pasted top-level table/heading that equals a target the last cut removed
 * (same content, ids aside) its name block back, as previous sibling, when it has none and no other
 * target in the document holds that name; each cut name is restored once. The appended transaction
 * joins the paste's undo step. Copy never adds a name (the clipboard never carries one, render.js).
 * @param {import('prosemirror-state').Transaction[]} trs
 * @param {import('prosemirror-state').EditorState} state
 * @param {{ kind: string, name: string, node: PMNode }[]} cutNames mutated: restored entries removed
 */
function restoreCutNames(trs, state, cutNames) {
  if (!cutNames.length) return null;
  const maps = trs.flatMap((t) => t.mapping.maps);
  /** @type {[number, number][]} pasted ranges in the new document */
  const ranges = [];
  maps.forEach((m, i) => m.forEach((_a, _b, from, to) => {
    let f = from, t = to;
    for (const later of maps.slice(i + 1)) { f = later.map(f, -1); t = later.map(t, 1); }
    ranges.push([f, t]);
  }));
  const doc = state.doc;
  const used = new Set(nameBlocks(doc).filter((b) => b.target).map((b) => `${b.kind}:${b.name}`));
  /** @type {[number, string][]} */
  const inserts = [];
  doc.forEach((n, pos, index) => {
    if (!ranges.some(([f, t]) => pos < t && pos + n.nodeSize > f)) return;
    const kind = isTarget('tbl', n, doc) ? 'tbl' : isTarget('sec', n, doc) ? 'sec' : null;
    if (!kind) return;
    const prev = index > 0 ? doc.child(index - 1) : null;
    if (prev?.type.name === 'html_block' && NAME_BLOCK.test(prev.attrs.value ?? '')) return;
    const s = shape(n);
    const i = cutNames.findIndex((c) => c.kind === kind && !used.has(`${kind}:${c.name}`) && shape(c.node) === s);
    if (i < 0) return;
    const [c] = cutNames.splice(i, 1);
    used.add(`${kind}:${c.name}`);
    inserts.push([pos, `<!-- ${kind}:${c.name} -->`]);
  });
  if (!inserts.length) return null;
  const tr = state.tr;
  for (const [pos, value] of inserts.reverse()) tr.insert(pos, state.schema.nodes.html_block.create({ value }));
  return tr;
}
