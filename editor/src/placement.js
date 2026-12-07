// @ts-check
// DE-07 (D-050): stored placement suggestions shown beside the text. Each item of the sidecar
// written by service/demo_placement.py gets a dotted underline over its sentence and a margin mark
// in its block; the inspector names it a "machine suggestion" with its score and a "show the other
// paragraph" action that selects and outlines the paragraph it points to. Everything is
// decorations and widgets in plugin state (IA-02): the document is never changed.
// DE-08: a list of the suggestions in document order (placementEntries, selectPlacement), where the
// other paragraph is in fixed plain words (placementDistance), and the suggestion the outline
// belongs to (placementOutlinedFor), all read from plugin state and the document as shown.
// Production caller: editor/demo/app.js (`--placement`).
import { Decoration, DecorationSet } from '@milkdown/prose/view';
import { Plugin, PluginKey, Selection, TextSelection } from '@milkdown/prose/state';
import { parseMarkdown } from 'docmodel';

export const PLACEMENT_LABEL = 'machine suggestion';
export const ACTION_TEXT = 'show the other paragraph';
const FORBIDDEN = ['misplaced', 'error', 'should'];
// Shown in the page's warning when the placement file does not belong to the report text served.
export const MISMATCH_TEXT = 'The placement file was built for a different text of this report, so no machine suggestion is drawn.';
export const placementKey = new PluginKey('demoPlacement');

/**
 * @typedef {{ index: number, score: number, list: string, block: number, otherBlock: number, from: number, to: number }} PlacementItem
 * @typedef {{ label: string, limits: string }} PlacementWording
 */

/**
 * Validate the sidecar's shape and fixed wording; returns it. Throws on anything else.
 * @param {any} side
 */
export function checkPlacement(side) {
  if (!side || typeof side !== 'object') throw new Error('placement sidecar must be an object');
  const w = side.wording;
  if (!w || w.label !== PLACEMENT_LABEL) throw new Error(`placement label must be "${PLACEMENT_LABEL}"`);
  if (typeof w.limits !== 'string' || !w.limits) throw new Error('placement limits text missing');
  const lower = w.limits.toLowerCase();
  const bad = FORBIDDEN.find((f) => lower.includes(f));
  if (bad) throw new Error(`placement limits text has a forbidden word: ${bad}`);
  // The served report is compared with this hash by the demo server; a sidecar without it is refused.
  if (typeof side.report_sha256 !== 'string' || !/^[0-9a-f]{64}$/.test(side.report_sha256)) {
    throw Object.assign(new Error('placement report_sha256 missing'), { code: 'PLACEMENT_MISMATCH' });
  }
  if (!Array.isArray(side.items)) throw new Error('placement items must be a list');
  for (const it of side.items) {
    const ok = (p) => p && Number.isInteger(p.start) && Number.isInteger(p.end) && p.start >= 0 && p.end > p.start;
    if (!it || typeof it.score !== 'number' || !ok(it.sentence) || !ok(it.other)) throw new Error('bad placement item');
  }
  return side;
}

/**
 * The top-level block holding Markdown offset `offset`: the last block of the prefix through it.
 * @param {string} markdown @param {number} offset
 */
function blockAt(markdown, offset) {
  return parseMarkdown(markdown.slice(0, offset + 1)).childCount - 1;
}

/** @param {import('@milkdown/prose/model').Node} doc @param {number} block */
function blockStart(doc, block) {
  let pos = 0;
  for (let i = 0; i < block; i += 1) pos += doc.child(i).nodeSize;
  return pos;
}

/**
 * The block's text and the document position of each of its characters.
 * @param {import('@milkdown/prose/model').Node} doc @param {number} block
 */
function blockText(doc, block) {
  const start = blockStart(doc, block) + 1;
  let text = '';
  /** @type {number[]} */
  const pos = [];
  doc.child(block).descendants((n, p) => {
    if (n.isText && n.text) {
      for (let k = 0; k < n.text.length; k += 1) pos.push(start + p + k);
      text += n.text;
    }
    return true;
  });
  return { text, pos };
}

/**
 * Resolve each sidecar item against the opened document: its sentence's block and exact range, and
 * the other paragraph's block. An item whose sentence text is not found exactly once in its block
 * as shown is dropped and counted (never guessed).
 * @param {string} markdown @param {any} side @param {import('@milkdown/prose/model').Node} doc
 * @returns {{ items: PlacementItem[], dropped: number }}
 */
export function resolvePlacement(markdown, side, doc) {
  /** @type {PlacementItem[]} */
  const items = [];
  let dropped = 0;
  side.items.forEach((/** @type {any} */ it, /** @type {number} */ index) => {
    const s = it.sentence, o = it.other;
    if (s.end > markdown.length || o.end > markdown.length) { dropped += 1; return; }
    const block = blockAt(markdown, s.start);
    const otherBlock = blockAt(markdown, o.start);
    if (block < 0 || block >= doc.childCount || otherBlock < 0 || otherBlock >= doc.childCount) { dropped += 1; return; }
    const want = markdown.slice(s.start, s.end);
    const { text, pos } = blockText(doc, block);
    const k = text.indexOf(want);
    if (k < 0 || text.indexOf(want, k + 1) >= 0) { dropped += 1; return; }
    items.push({ index, score: it.score, list: it.list, block, otherBlock, from: pos[k], to: pos[k + want.length - 1] + 1 });
  });
  return { items, dropped };
}

/** @param {number} score */
const fmt = (score) => score.toFixed(3);

/**
 * @param {Document} dom @param {PlacementItem} item @param {number} nth its place among its block's marks
 * @param {number} num its number in the side panel's list (document order) @param {number} total
 */
function mark(dom, item, nth, num, total) {
  const el = dom.createElement('span');
  el.className = 'placement-mark';
  el.setAttribute('contenteditable', 'false');
  el.setAttribute('aria-label', `${PLACEMENT_LABEL} ${num} of ${total}`);
  el.dataset.placement = String(item.index);
  el.style.setProperty('--placement-n', String(nth));
  el.title = `${PLACEMENT_LABEL}, score ${fmt(item.score)} (not in the text)`;
  el.textContent = '◆';
  return el;
}

/**
 * Plugin state. `decos` (underlines and margin marks) is the source of truth for where each
 * suggestion is: it is made once from the document as opened and from then on only mapped through
 * each change, never rebuilt from the opened positions. `others` holds, per suggestion, a mapped
 * position inside the paragraph it points to. `outlined` is the index of the outlined block now.
 * `outlinedFor` is the index of the suggestion whose action drew the outline.
 * @typedef {{ decos: DecorationSet, shown: DecorationSet, others: Map<number, number>, outlinedPos: number | null, outlined: number | null, outlinedFor: number | null }} PlacementState
 */

const isLine = (/** @type {any} */ spec) => spec.kind === 'line';
const isMark = (/** @type {any} */ spec) => spec.kind === 'mark';

/**
 * The underline of each suggestion still in the text (first part, if marks split it), by index.
 * @param {DecorationSet} decos @returns {Map<number, { from: number, to: number, item: PlacementItem }>}
 */
function lines(decos) {
  const by = new Map();
  for (const d of decos.find(undefined, undefined, isLine)) {
    if (!by.has(d.spec.item.index)) by.set(d.spec.item.index, { from: d.from, to: d.to, item: d.spec.item });
  }
  return by;
}

/**
 * The underline of one suggestion in the current document, or null once its sentence is gone.
 * @param {import('@milkdown/prose/state').EditorState} state @param {number} index
 */
function lineOf(state, index) {
  /** @type {PlacementState | undefined} */
  const ps = placementKey.getState(state);
  return ps ? lines(ps.decos).get(index) ?? null : null;
}

/**
 * Put each margin mark at the start of the block its underline is in now, with its place among that
 * block's marks; a mark whose underline is gone is removed (the suggestion is dropped).
 * @param {import('@milkdown/prose/model').Node} doc @param {DecorationSet} decos
 */
function syncMarks(doc, decos) {
  /** @type {Map<number, number>} */
  const perBlock = new Map();
  /** @type {Map<number, { at: number, nth: number, num: number, total: number, item: PlacementItem }>} */
  const want = new Map();
  const all = [...lines(decos)];
  // DE-09: each mark's label uses the list's number (document order of the underlines now).
  const byPos = all.map(([index, line]) => [index, line.from]).sort((a, b) => a[1] - b[1]).map(([index]) => index);
  const total = all.length;
  for (const [index, line] of all.sort((a, b) => a[0] - b[0])) {
    const $from = doc.resolve(line.from);
    if ($from.depth < 1) continue;
    const at = $from.before(1) + 1;
    const nth = perBlock.get(at) ?? 0;
    perBlock.set(at, nth + 1);
    want.set(index, { at, nth, num: byPos.indexOf(index) + 1, total, item: line.item });
  }
  const stale = [];
  for (const d of decos.find(undefined, undefined, isMark)) {
    const w = want.get(d.spec.item.index);
    if (w && w.at === d.from && w.nth === d.spec.nth && w.num === d.spec.num && w.total === d.spec.total) want.delete(d.spec.item.index);
    else stale.push(d);
  }
  let next = stale.length ? decos.remove(stale) : decos;
  if (want.size) {
    next = next.add(doc, [...want.values()].map(({ at, nth, num, total, item }) => Decoration.widget(at,
      (view) => mark(view.dom.ownerDocument, item, nth, num, total),
      { side: -1, ignoreSelection: true, key: `placement-${item.index}-${nth}-${num}-${total}`, kind: 'mark', nth, num, total, item })));
  }
  return next;
}

/**
 * The top-level block around a mapped position inside it, or null.
 * @param {import('@milkdown/prose/model').Node} doc @param {number | null | undefined} pos
 */
function blockAround(doc, pos) {
  if (pos === null || pos === undefined || pos < 0 || pos > doc.content.size) return null;
  const $pos = doc.resolve(pos);
  if ($pos.depth < 1) return null;
  return { index: $pos.index(0), from: $pos.before(1), to: $pos.after(1) };
}

/**
 * @param {import('@milkdown/prose/model').Node} doc @param {DecorationSet} decos
 * @param {Map<number, number>} others @param {number | null} outlinedPos
 * @returns {PlacementState}
 */
function withOutline(doc, decos, others, outlinedPos, outlinedFor = null) {
  const block = blockAround(doc, outlinedPos);
  const shown = block ? decos.add(doc, [Decoration.node(block.from, block.to, { class: 'placement-other' })]) : decos;
  return { decos, shown, others, outlinedPos: block ? outlinedPos : null, outlined: block ? block.index : null,
    outlinedFor: block ? outlinedFor : null };
}

/**
 * The state for the document as opened: the only place the resolved positions are used.
 * @param {import('@milkdown/prose/model').Node} doc @param {PlacementItem[]} items
 * @returns {PlacementState}
 */
function opened(doc, items) {
  const decos = [];
  /** @type {Map<number, number>} */
  const others = new Map();
  for (const item of items) {
    if (item.from < 0 || item.to > doc.content.size || item.from >= item.to) continue;
    decos.push(Decoration.inline(item.from, item.to,
      { class: 'placement-suggestion', 'data-placement': String(item.index) }, { kind: 'line', item }));
    if (item.otherBlock >= 0 && item.otherBlock < doc.childCount) others.set(item.index, blockStart(doc, item.otherBlock) + 1);
  }
  return withOutline(doc, syncMarks(doc, DecorationSet.create(doc, decos)), others, null);
}

/**
 * A position after a change; null when the text on both sides of it was deleted (its block is gone).
 * @param {import('@milkdown/prose/transform').Mapping} mapping @param {number} pos
 */
function mapInside(mapping, pos) {
  const r = mapping.mapResult(pos, -1);
  return r.deletedBefore && r.deletedAfter ? null : r.pos;
}

/**
 * The suggestion under the selection head, or null.
 * @param {import('@milkdown/prose/state').EditorState} state
 * @returns {PlacementItem | null}
 */
export function placementAtSelection(state) {
  const ps = placementKey.getState(state);
  if (!ps) return null;
  const head = state.selection.head;
  const hit = ps.decos.find(head, head, isLine);
  // DE-10: where one sentence ends and the next begins, the cursor is in the one that begins there.
  const inside = hit.find((d) => d.from <= head && head < d.to);
  return (inside ?? hit[0])?.spec.item ?? null;
}

/**
 * @param {PlacementItem[]} items
 * @param {{ onSelect?: (item: PlacementItem | null) => void, onChange?: () => void }} [opts]
 */
export function placementPlugin(items, opts = {}) {
  return new Plugin({
    key: placementKey,
    state: {
      init: (_config, state) => opened(state.doc, items),
      apply: (tr, /** @type {PlacementState} */ value) => {
        let { decos, others, outlinedPos, outlinedFor } = value;
        if (tr.docChanged) {
          decos = syncMarks(tr.doc, decos.map(tr.mapping, tr.doc));
          others = new Map();
          for (const [index, pos] of value.others) {
            const at = mapInside(tr.mapping, pos);
            if (at !== null) others.set(index, at);
          }
          if (outlinedPos !== null) outlinedPos = mapInside(tr.mapping, outlinedPos);
        }
        // The action: only the outline changes; underlines and marks stay the mapped ones.
        const meta = tr.getMeta(placementKey);
        if (meta && 'showOther' in meta) {
          outlinedPos = meta.showOther === null ? null : others.get(meta.showOther) ?? null;
          outlinedFor = meta.showOther;
        } else if (!tr.docChanged) return value;
        return withOutline(tr.doc, decos, others, outlinedPos, outlinedFor);
      },
    },
    props: {
      decorations: (state) => placementKey.getState(state)?.shown,
      handleDOMEvents: {
        mousedown: (view, event) => {
          const el = /** @type {HTMLElement | null} */ (/** @type {any} */ (event.target)?.closest?.('.placement-mark'));
          if (!el) return false;
          // Where the sentence is now (the mapped underline), never where it was when opened.
          const line = lineOf(view.state, Number(el.dataset.placement));
          if (!line) return false;
          event.preventDefault();
          view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, line.from)));
          view.focus();
          return true;
        },
      },
    },
    view: (view) => {
      let last = /** @type {PlacementItem | null | undefined} */ (undefined);
      const tell = () => {
        const now = placementAtSelection(view.state);
        if (now !== last) { last = now; opts.onSelect?.(now); }
      };
      tell();
      return { update: (_view, prev) => { tell(); if (prev.doc !== view.state.doc) opts.onChange?.(); } };
    },
  });
}

/**
 * Select the start of the paragraph the suggestion points to, scroll to it and outline it.
 * Changes no text: a selection and plugin state only. Does nothing once that paragraph, or the
 * suggestion's own sentence, has been deleted.
 * @param {import('@milkdown/prose/view').EditorView} view @param {PlacementItem} item
 * @param {(tr: import('@milkdown/prose/state').Transaction) => void} [dispatch]
 */
export function showOtherParagraph(view, item, dispatch = (tr) => view.dispatch(tr)) {
  const { doc } = view.state;
  /** @type {PlacementState | undefined} */
  const ps = placementKey.getState(view.state);
  if (!ps || !lineOf(view.state, item.index)) return;
  const block = blockAround(doc, ps.others.get(item.index));
  if (!block) return;
  const tr = view.state.tr.setSelection(Selection.near(doc.resolve(block.from + 1)))
    .setMeta(placementKey, { showOther: item.index }).scrollIntoView();
  dispatch(tr);
}

/**
 * DE-08: where the other paragraph is, counted over the document's top-level blocks as shown now:
 * across a heading "in another section, above/below"; else "the paragraph directly above/below"
 * when no block lies between; else "N block(s) between, above/below". Null once either is gone.
 * @param {import('@milkdown/prose/state').EditorState} state @param {number} index
 * @returns {string | null}
 */
export function placementDistance(state, index) {
  /** @type {PlacementState | undefined} */
  const ps = placementKey.getState(state);
  const line = lineOf(state, index);
  if (!ps || !line) return null;
  const own = blockAround(state.doc, line.from);
  const other = blockAround(state.doc, ps.others.get(index));
  if (!own || !other) return null;
  const side = other.index < own.index ? 'above' : 'below';
  const lo = Math.min(own.index, other.index), hi = Math.max(own.index, other.index);
  for (let i = lo + 1; i < hi; i += 1) {
    if (state.doc.child(i).type.name === 'heading') return `in another section, ${side}`;
  }
  const n = hi - lo - 1;
  if (n === 0) return `the paragraph directly ${side}`;
  return `${n} block${n === 1 ? '' : 's'} between, ${side}`;
}

/**
 * DE-08: the suggestions still in the text, in document order, each with up to the first 8 words of
 * its sentence as the open document shows it now (never from the sidecar).
 * @param {import('@milkdown/prose/state').EditorState} state
 * @returns {{ item: PlacementItem, from: number, to: number, words: string, more: boolean, distance: string | null }[]}
 */
export function placementEntries(state) {
  /** @type {PlacementState | undefined} */
  const ps = placementKey.getState(state);
  if (!ps) return [];
  return [...lines(ps.decos).values()].sort((a, b) => a.from - b.from).map(({ from, to, item }) => {
    // The whole sentence: the first part of a split underline starts it, the last part ends it.
    const end = Math.max(...ps.decos.find(undefined, undefined, (spec) => isLine(spec) && spec.item.index === item.index).map((d) => d.to));
    const all = state.doc.textBetween(from, end, ' ').split(/\s+/).filter(Boolean);
    return { item, from, to: end, words: all.slice(0, 8).join(' '), more: all.length > 8, distance: placementDistance(state, item.index) };
  });
}

/**
 * DE-08: the suggestion whose "show the other paragraph" drew the outline now, or null.
 * @param {import('@milkdown/prose/state').EditorState} state @returns {PlacementItem | null}
 */
export function placementOutlinedFor(state) {
  /** @type {PlacementState | undefined} */
  const ps = placementKey.getState(state);
  if (!ps || ps.outlinedFor === null || ps.outlined === null) return null;
  return lineOf(state, ps.outlinedFor)?.item ?? null;
}

/**
 * DE-08: put the cursor on one suggestion's sentence, drop any outline and scroll it into view.
 * DE-10: a collapsed cursor at the sentence's start, never a range, so no key removes the sentence.
 * Changes no text.
 * @param {import('@milkdown/prose/view').EditorView} view @param {number} index
 */
export function selectPlacement(view, index) {
  const entry = placementEntries(view.state).find((e) => e.item.index === index);
  if (!entry) return;
  view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, entry.from))
    .setMeta(placementKey, { showOther: null }).scrollIntoView());
}

/**
 * The inspector for one suggestion: the fixed wording, its place in the list, where the other
 * paragraph is, the score and the action.
 * @param {Document} dom @param {PlacementItem} item @param {PlacementWording} wording @param {() => void} onShow
 * @param {{ nth?: number, total?: number, distance?: string | null }} [where]
 */
export function renderPlacementInspector(dom, item, wording, onShow, where = {}) {
  const box = dom.createElement('div');
  box.className = 'placement-inspector';
  const label = dom.createElement('p');
  label.className = 'placement-label';
  label.textContent = where.nth && where.total ? `${wording.label} ${where.nth} of ${where.total}` : wording.label;
  box.append(label);
  if (where.distance) {
    const dist = dom.createElement('p');
    dist.append('The other paragraph: ');
    const d = dom.createElement('span');
    d.className = 'placement-distance';
    d.textContent = where.distance;
    dist.append(d);
    box.append(dist);
  }
  const score = dom.createElement('p');
  score.textContent = `Score ${fmt(item.score)} on list ${item.list ?? 'N'}: how much nearer this `
    + 'sentence sits to the other paragraph than to the rest of its own paragraph, computed from sentence vectors.';
  const limits = dom.createElement('p');
  limits.className = 'placement-note';
  limits.textContent = 'Machine-computed: no person has judged it, and many machine suggestions will be wrong.';
  const button = dom.createElement('button');
  button.type = 'button';
  button.className = 'placement-show';
  button.textContent = ACTION_TEXT;
  button.addEventListener('click', onShow);
  box.append(score, limits, button);
  return box;
}
