// @ts-check
// DE-07 (D-050): stored placement suggestions shown beside the text. Each item of the sidecar
// written by service/demo_placement.py gets a dotted underline over its sentence and a margin mark
// in its block; the inspector names it a "machine suggestion" with its score and a "show the other
// paragraph" action that selects and outlines the paragraph it points to. Everything is
// decorations and widgets in plugin state (IA-02): the document is never changed.
// Production caller: editor/demo/app.js (`--placement`).
import { Decoration, DecorationSet } from '@milkdown/prose/view';
import { Plugin, PluginKey, Selection, TextSelection } from '@milkdown/prose/state';
import { parseMarkdown } from 'docmodel';

export const PLACEMENT_LABEL = 'machine suggestion';
export const ACTION_TEXT = 'show the other paragraph';
const FORBIDDEN = ['misplaced', 'error', 'should'];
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

/** @param {Document} dom @param {PlacementItem} item */
function mark(dom, item) {
  const el = dom.createElement('span');
  el.className = 'placement-mark';
  el.setAttribute('contenteditable', 'false');
  el.setAttribute('aria-label', `${PLACEMENT_LABEL} ${item.index + 1}`);
  el.dataset.placement = String(item.index);
  el.title = `${PLACEMENT_LABEL}, score ${fmt(item.score)} (not in the text)`;
  el.textContent = '◆';
  return el;
}

/**
 * @param {import('@milkdown/prose/model').Node} doc @param {PlacementItem[]} items @param {number | null} outlined
 */
function decorate(doc, items, outlined) {
  const decos = [];
  for (const item of items) {
    decos.push(Decoration.inline(item.from, item.to,
      { class: 'placement-suggestion', 'data-placement': String(item.index) }, { item }));
    decos.push(Decoration.widget(blockStart(doc, item.block) + 1, (view) => mark(view.dom.ownerDocument, item),
      { side: -1, ignoreSelection: true, key: `placement-${item.index}`, item }));
  }
  if (outlined !== null && outlined < doc.childCount) {
    const at = blockStart(doc, outlined);
    decos.push(Decoration.node(at, at + doc.child(outlined).nodeSize, { class: 'placement-other' }));
  }
  return DecorationSet.create(doc, decos);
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
  const hit = ps.decos.find(head, head, (/** @type {any} */ spec) => !!spec.item && !spec.ignoreSelection);
  return hit.length ? hit[0].spec.item : null;
}

/**
 * @param {PlacementItem[]} items
 * @param {{ onSelect?: (item: PlacementItem | null) => void }} [opts]
 */
export function placementPlugin(items, opts = {}) {
  return new Plugin({
    key: placementKey,
    state: {
      init: (_config, state) => ({ outlined: null, decos: decorate(state.doc, items, null) }),
      apply: (tr, value, _old, state) => {
        const meta = tr.getMeta(placementKey);
        if (meta && 'outlined' in meta) return { outlined: meta.outlined, decos: decorate(state.doc, items, meta.outlined) };
        return tr.docChanged ? { outlined: value.outlined, decos: value.decos.map(tr.mapping, tr.doc) } : value;
      },
    },
    props: {
      decorations: (state) => placementKey.getState(state)?.decos,
      handleDOMEvents: {
        mousedown: (view, event) => {
          const el = /** @type {HTMLElement | null} */ (/** @type {any} */ (event.target)?.closest?.('.placement-mark'));
          if (!el) return false;
          const item = items.find((i) => String(i.index) === el.dataset.placement);
          if (!item) return false;
          event.preventDefault();
          view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, item.from)));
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
      return { update: tell };
    },
  });
}

/**
 * Select the start of the paragraph the suggestion points to, scroll to it and outline it.
 * Changes no text: a selection and plugin state only.
 * @param {import('@milkdown/prose/view').EditorView} view @param {PlacementItem} item
 * @param {(tr: import('@milkdown/prose/state').Transaction) => void} [dispatch]
 */
export function showOtherParagraph(view, item, dispatch = (tr) => view.dispatch(tr)) {
  const { doc } = view.state;
  if (item.otherBlock >= doc.childCount) return;
  const at = blockStart(doc, item.otherBlock);
  const tr = view.state.tr.setSelection(Selection.near(doc.resolve(at + 1)))
    .setMeta(placementKey, { outlined: item.otherBlock }).scrollIntoView();
  dispatch(tr);
}

/**
 * The inspector for one suggestion: the fixed wording, the score and the action.
 * @param {Document} dom @param {PlacementItem} item @param {PlacementWording} wording @param {() => void} onShow
 */
export function renderPlacementInspector(dom, item, wording, onShow) {
  const box = dom.createElement('div');
  box.className = 'placement-inspector';
  const label = dom.createElement('p');
  label.className = 'placement-label';
  label.textContent = wording.label;
  const score = dom.createElement('p');
  score.textContent = `Score ${fmt(item.score)} on the neighbour list ${item.list ?? 'N'}: how much nearer this `
    + 'sentence sits to the neighbouring paragraph than to the rest of its own paragraph, computed from sentence vectors.';
  const limits = dom.createElement('p');
  limits.className = 'placement-note';
  limits.textContent = 'Machine-computed: no person has judged it, and many machine suggestions will be wrong.';
  const button = dom.createElement('button');
  button.type = 'button';
  button.textContent = ACTION_TEXT;
  button.addEventListener('click', onShow);
  box.append(label, score, limits, button);
  return box;
}
