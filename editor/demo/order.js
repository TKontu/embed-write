// @ts-check
// DE-19 (D-050): a quiet margin mark on a paragraph whose stored zone runs back against the forward
// order frame -> grounding -> method -> findings -> reasoning -> verdict (ZP-04's order, the flag
// ZP-05 tested). The flags are computed by experiments/demo_order.py (zone_flag's own function) into
// `<report>.order.json`; this module only draws them. Shown for engineering and social-science only.
// Widgets are not part of the doc and do not serialize. Production caller: demo/app.js load().
import { Decoration, DecorationSet } from '@milkdown/prose/view';
import { Plugin, PluginKey } from '@milkdown/prose/state';

export const orderKey = new PluginKey('demoOrderMarks');

const ZONES = ['frame', 'grounding', 'method', 'findings', 'reasoning', 'verdict', 'other'];
const ORDER = ZONES.slice(0, 6).join(' → ');
export const ORDER_NOT_SHOWN = 'Order not shown for this kind of report.';
export const MARK_TEXT = 'out of the usual order';

const LATER = 'Later tests found it uses the direction of the order, not only which zones sit side by side';
/** ZP-05's figures and no other (DE-21: fuller measure = main table, 0.5700 / 0.6762 with intervals; rank step = rank-only AUC
 * 0.5819 / 0.6610 in "Beside, deciding nothing", docs/discovery/zone-flag-r313.md; no interval recorded for it); later caveats from ZP-09, ZP-11 and ZP-12 (record: docs/discovery/demo-order-flag-de19-r313.md). */
// DE-22: ZP-14 read the flag as noise on real text; the line keeps its figures but makes no usefulness claim.
const ZP14 = 'A test figure only: ZP-14 found it noise on real paragraphs.';
/** The words a test-switch page shows above the strength line (DE-22). */
export const ORDER_TEST_WORDS = 'Test only: on real text this mark was not shown to point at paragraphs a reader would move (ZP-14).';

/** DE-22: the served page shows order marks only with the query flag `order-test=1`. @param {string} search */
export function orderTestOn(search) {
  return new URLSearchParams(search).get('order-test') === '1';
}

const STRENGTH = {
  engineering: 'How strong this mark is: weak for engineering reports. In a test on paragraphs moved by machine, '
    + 'the measure behind it told a moved paragraph from one in place only a little better than chance '
    + '(AUC 0.57, interval 0.53 to 0.60, for the fuller measure). The mark uses its simpler rank step, which on its own scored AUC 0.58; '
    + 'no interval was computed for it. The zones are LLM-built and agreed by two readers; no expert has judged them. '
    + `${LATER} (less settled for engineering); it says nothing about a missing paragraph. ${ZP14}`,
  'social-science': 'How strong this mark is: moderate for social-science reports. In a test on paragraphs moved by machine, '
    + 'the measure behind it told a moved paragraph from one in place moderately well '
    + '(AUC 0.68, interval 0.61 to 0.74, for the fuller measure). The mark uses its simpler rank step, which on its own scored AUC 0.66; '
    + 'no interval was computed for it. The zones are LLM-built and agreed by two readers; no expert has judged them. '
    + `${LATER}; it says nothing about a missing paragraph. ${ZP14}`,
};

/** @param {string} kind @returns {string | null} the strength line, or null for a kind with no shown order */
export function strengthLine(kind) {
  return Object.hasOwn(STRENGTH, kind) ? STRENGTH[/** @type {keyof typeof STRENGTH} */ (kind)] : null;
}

/**
 * Validate an order sidecar (experiments/demo_order.py output).
 * @param {unknown} data
 * @returns {{ kind: string, paragraphs: Array<{ paragraph: number, zone: string, flagged: boolean, against: string[] }> }}
 */
export function checkOrder(data) {
  const d = /** @type {any} */ (data);
  if (!d || typeof d !== 'object' || typeof d.kind !== 'string' || !Array.isArray(d.paragraphs)) throw new Error('order sidecar must be {kind, paragraphs}');
  const paragraphs = d.paragraphs.map((/** @type {any} */ p) => {
    if (!p || !Number.isInteger(p.paragraph) || p.paragraph < 0) throw new Error(`bad paragraph: ${p && p.paragraph}`);
    if (!ZONES.includes(p.zone)) throw new Error(`bad zone: ${p.zone}`);
    if (typeof p.flagged !== 'boolean' || !Array.isArray(p.against) || !p.against.every((/** @type {any} */ z) => ZONES.includes(z))) {
      throw new Error(`bad flag at paragraph ${p.paragraph}`);
    }
    return { paragraph: p.paragraph, zone: p.zone, flagged: p.flagged, against: [...p.against] };
  });
  return { kind: d.kind, paragraphs };
}

/**
 * What the page shows: marks and the strength line for the two kinds, else no mark and one line.
 * @param {unknown} data  the sidecar, or null when the report has no stored zones
 * @returns {{ shown: boolean, kind: string | null, line: string, marks: Array<{ paragraph: number, zone: string, against: string[] }> }}
 */
export function orderView(data) {
  if (data === null || data === undefined) return { shown: false, kind: null, line: ORDER_NOT_SHOWN, marks: [] };
  const d = checkOrder(data);
  const line = strengthLine(d.kind);
  if (line === null) return { shown: false, kind: d.kind, line: ORDER_NOT_SHOWN, marks: [] };
  const marks = d.paragraphs.filter((p) => p.flagged).map((p) => ({ paragraph: p.paragraph, zone: p.zone, against: p.against }));
  return { shown: true, kind: d.kind, line, marks };
}

/** @param {string[]} xs */
const listed = (xs) => xs.length < 2 ? xs.join('') : `${xs.slice(0, -1).join(', ')} and ${xs[xs.length - 1]}`;

/** @param {{ zone: string, against: string[] }} m @returns {string} */
export function explanation(m) {
  return `This paragraph reads as ${m.zone}, but ${listed(m.against)} came before it in its section. `
    + `The usual order here runs ${ORDER}. Machine-read zones: a hint, not a verdict.`;
}

/** @param {Document} doc @param {{ paragraph: number, zone: string, against: string[] }} m */
function markElement(doc, m) {
  const el = doc.createElement('span');
  el.className = 'order-mark';
  el.setAttribute('contenteditable', 'false');
  el.dataset.paragraph = String(m.paragraph);
  const button = doc.createElement('button');
  button.type = 'button';
  button.textContent = MARK_TEXT;
  button.setAttribute('aria-expanded', 'false');
  const note = doc.createElement('span');
  note.className = 'order-note';
  note.setAttribute('role', 'note');
  note.textContent = explanation(m);
  note.hidden = true;
  button.addEventListener('click', () => {
    note.hidden = !note.hidden;
    button.setAttribute('aria-expanded', String(!note.hidden));
  });
  el.append(button, note);
  return el;
}

/**
 * Widgets at the start of the n-th top-level paragraph (the builder's numbering).
 * @param {import('@milkdown/prose/model').Node} doc
 * @param {Array<{ paragraph: number, zone: string, against: string[] }>} marks
 */
export function orderDecorations(doc, marks) {
  const starts = [];
  doc.forEach((node, offset) => { if (node.type.name === 'paragraph') starts.push(offset + 1); });
  const decos = marks.filter((m) => m.paragraph < starts.length).map((m) => Decoration.widget(
    starts[m.paragraph], (view) => markElement(view.dom.ownerDocument, m),
    { side: -1, ignoreSelection: true, stopEvent: () => true, key: `order-${m.paragraph}-${m.zone}-${m.against.join('.')}` }));
  return DecorationSet.create(doc, decos);
}

/** @param {Array<{ paragraph: number, zone: string, against: string[] }>} marks */
export function orderPlugin(marks) {
  return new Plugin({
    key: orderKey,
    state: {
      init: (_config, state) => orderDecorations(state.doc, marks),
      apply: (tr, set) => set.map(tr.mapping, tr.doc),
    },
    props: { decorations: (state) => orderKey.getState(state) },
  });
}

/**
 * DE-20: how many marks name a paragraph at or beyond the document's top-level paragraph count (not drawn).
 * Production caller: orderPlacement (DE-21), called by demo/app.js load().
 * @param {import('@milkdown/prose/model').Node} doc @param {Array<{ paragraph: number }>} marks
 */
export function unplacedMarks(doc, marks) {
  let n = 0;
  doc.forEach((node) => { if (node.type.name === 'paragraph') n += 1; });
  return marks.filter((m) => m.paragraph >= n).length;
}

/**
 * DE-21: what a load draws — marks placed, marks beyond the text, and whether the zone legend may name order
 * (only when at least one mark is drawn). `doc` is null when the report did not parse. Production caller: demo/app.js load().
 * @param {import('@milkdown/prose/model').Node | null} doc @param {{ shown: boolean, marks: Array<{ paragraph: number }> }} view
 * @returns {{ placed: number, unplaced: number, orderShown: boolean }}
 */
export function orderPlacement(doc, view) {
  if (!doc || !view.shown) return { placed: 0, unplaced: 0, orderShown: false };
  const unplaced = unplacedMarks(doc, view.marks);
  const placed = view.marks.length - unplaced;
  return { placed, unplaced, orderShown: placed > 0 };
}

/**
 * One line: the strength line, or why none is shown; DE-20: a second plain line when marks could not be placed.
 * @param {HTMLElement} el @param {{ line: string, shown?: boolean }} view @param {number} [unplaced]
 */
export function renderOrderPanel(el, view, unplaced = 0) {
  const p = el.ownerDocument.createElement('p');
  p.className = 'order-line';
  p.textContent = view.line;
  el.replaceChildren(p);
  if (view.shown) {
    const t = el.ownerDocument.createElement('p');
    t.className = 'order-line order-test';
    t.textContent = ORDER_TEST_WORDS;
    el.prepend(t);
  }
  if (unplaced > 0) {
    const q = el.ownerDocument.createElement('p');
    q.className = 'order-line order-unplaced';
    q.textContent = `${unplaced} order mark${unplaced === 1 ? '' : 's'} could not be placed in the text as shown.`;
    el.append(q);
  }
}
