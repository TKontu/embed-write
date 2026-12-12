// @ts-check
// OV-01, OV-04 and the demo half of OV-03: the judging code of the overview check (overview-browser.js), free of
// the browser: the made-up document and labels, the frozen lines of docs/todo-05-visualization.md and the
// controls' stylesheets. Each judge returns its faults and takes an empty or missing reading as a fault.
// Boxes are [left, top, right, bottom] in CSS pixels, which are screenshot pixels at scale 1.
import { TOLERANCE } from './state-rule.js';
import { THEMES } from './provenance-rule.js';
import { parseColour } from './ribbon-rule.js';

/** @typedef {number[]} Rgb @typedef {number[]} Box @typedef {Array<{ fault: string, [figure: string]: any }>} Faults */
/** @typedef {{ label: string, expanded: string | null, strip_boxes: number | null }} Toggle */
/** @typedef {{ move: string, start: number, count: number, left: number, width: number, pixel?: Rgb | null }} Piece */
/** @typedef {{ kind: string, text: string, button: boolean, block: number | null }} Entry */
/** @typedef {{ selection: number[], focus: boolean, line: Box | null, viewport: number[], inside: boolean, at_point: string | null }} Arrival */

export const SAMPLE = 'overview.md';
export const BLOCKS = 40;
/** The runs of the fixture, which are the pieces of the strip. @type {Array<[string, number]>} */
export const RUNS = [['context', 6], ['unlabeled', 3], ['method', 12], ['context', 1], ['finding', 12], ['unlabeled', 2], ['finding', 4]];
/** The entries of the list. @type {Entry[]} */
export const ENTRIES = [
  { kind: 'missing-move', text: 'Missing move: Gap', button: false, block: null },
  { kind: 'unlabeled', text: 'Unlabeled passage', button: true, block: 6 },
  { kind: 'unlabeled', text: 'Unlabeled passage', button: true, block: 34 }];
/** Largest allowed differences, in px. */
export const WIDTH_PX = 1;
export const PLACE_PX = 0.01;
export const PARTS = ['closed', 'open: toggle', 'pieces', 'widths', 'colours', 'closed again', 'list', 'go to last', 'go to second', 'go up', 'document'];
export const CONTROLS = ['open', 'widths', 'cover', 'colours'];
export const PASS = 'all parts pass';
export const SAYS_NOTHING = 'a control was missed: the check says nothing';

const WORDS = ('the of model text block signal draft section evidence claim method result reader argument structure ' +
  'paragraph review revision analysis measure overlay editor writing context support topic register sample').split(' ');
/** Deterministic synthetic text: a heading of five words and 39 paragraphs of 60 words. */
export function markdown() {
  let seed = 248;
  const words = (/** @type {number} */ n) => Array.from({ length: n }, () => {
    seed = (seed * 1103515245 + 12345) % 2147483648;
    return WORDS[Math.floor((seed / 2147483648) * WORDS.length)];
  }).join(' ');
  return [`# ${words(5)}`, ...Array.from({ length: BLOCKS - 1 }, () => words(60))].join('\n\n') + '\n';
}
/** The sidecar: made-up labels, an entry per labelled block. */
export function moves() {
  return RUNS.flatMap(([move, n]) => Array(n).fill(move)).flatMap((move, block) => (move === 'unlabeled' ? [] : [{ block, move }]));
}

const distance = (/** @type {number[]} */ a, /** @type {number[]} */ b) => Math.max(...a.map((v, i) => Math.abs(v - b[i])));
const same = (/** @type {unknown} */ a, /** @type {unknown} */ b) => JSON.stringify(a) === JSON.stringify(b);
const NOTHING = { fault: 'nothing read' };

/** @param {Toggle | null} t @param {string} label @param {string} expanded @returns {Faults} */
function judgeToggle(t, label, expanded) {
  if (!t) return [NOTHING];
  /** @type {Faults} */
  const faults = [];
  if (t.label !== label) faults.push({ fault: 'toggle label', read: t.label });
  if (t.expanded !== expanded) faults.push({ fault: 'toggle state', read: t.expanded });
  if (t.strip_boxes === null) faults.push({ fault: 'no strip' });
  return faults;
}
/** @param {Toggle | null} t @returns {Faults} */
export const judgeClosed = (t) => [...judgeToggle(t, 'Show minimap', 'false'), ...(t?.strip_boxes ? [{ fault: 'the strip has a box' }] : [])];
/** @param {Toggle | null} t @returns {Faults} */
export const judgeOpen = (t) => [...judgeToggle(t, 'Hide minimap', 'true'), ...(t?.strip_boxes === 0 ? [{ fault: 'the strip has no box' }] : [])];

/** Number, kind, count and order of the pieces, in the page and on the screen. @param {Piece[]} pieces @returns {Faults} */
export function judgePieces(pieces) {
  /** @type {Faults} */
  const faults = [];
  if (pieces.length !== RUNS.length) faults.push({ fault: 'number of pieces', read: pieces.length });
  let start = 0;
  RUNS.forEach(([move, count], piece) => {
    const p = pieces[piece];
    if (p && p.move !== move) faults.push({ fault: 'another piece', piece, read: p.move });
    if (p && p.count !== count) faults.push({ fault: 'count', piece, read: p.count });
    if (p && p.start !== start) faults.push({ fault: 'first block', piece, read: p.start });
    start += count;
  });
  if (pieces.some((p, i) => i > 0 && !(p.left > pieces[i - 1].left))) faults.push({ fault: 'out of order', read: pieces.map((p) => p.left) });
  return faults;
}

/** The stated width of piece i in a strip `inner` px wide between its borders. @param {number} inner @param {number} i */
export const share = (inner, i) => (inner * RUNS[i][1]) / BLOCKS;

/** @param {{ inner: number, pieces: Piece[] }} strip @returns {Faults} */
export function judgeWidths({ inner, pieces }) {
  if (!pieces.length || !(inner > 0)) return [NOTHING];
  return RUNS.flatMap((_, piece) => {
    if (!pieces[piece]) return [{ fault: 'no piece', piece }];
    const { width } = pieces[piece];
    return Math.abs(width - share(inner, piece)) <= WIDTH_PX ? [] : [{ fault: 'width', piece, read: width, stated: share(inner, piece) }];
  });
}

/** @param {{ beside: Rgb | null, pieces: Piece[] }} strip @param {Record<string, string>} colours of genre.json @returns {Faults} */
export function judgeColours({ beside, pieces }, colours) {
  if (!pieces.length || !beside) return [NOTHING];
  return RUNS.flatMap(([move], piece) => {
    if (!pieces[piece]) return [{ fault: 'no piece', piece }];
    const { pixel } = pieces[piece];
    if (!pixel) return [{ fault: 'no pixel read', piece }];
    const stated = move === 'unlabeled' ? beside : parseColour(colours[move]);
    return distance(pixel, stated) <= TOLERANCE ? [] : [{ fault: 'colour', piece, read: pixel, stated }];
  });
}

/** Largest movement of any block's box, in px. @param {Box[]} before @param {Box[]} after */
export const largestMove = (before, after) => Math.max(0, ...before.map((b, i) => (after[i] ? distance(b, after[i]) : 0)));

/** @param {Box[]} before @param {Box[]} after @returns {Faults} */
export function judgeReturn(before, after) {
  /** @type {Faults} */
  const faults = before.length === BLOCKS && after.length === BLOCKS ? [] : [{ fault: 'number of blocks', read: [before.length, after.length] }];
  before.forEach((b, block) => {
    if (after[block] && !(distance(b, after[block]) <= PLACE_PX)) faults.push({ fault: 'block moved', block, before: b, after: after[block] });
  });
  return faults;
}

/** @param {Entry[]} entries @returns {Faults} */
export function judgeList(entries) {
  /** @type {Faults} */
  const faults = entries.length === ENTRIES.length ? [] : [{ fault: 'number of entries', read: entries.length }];
  ENTRIES.forEach(({ kind, text, button, block }, entry) => {
    const e = entries[entry];
    if (e && !same([e.kind, e.text, e.button, e.block], [kind, text, button, block])) faults.push({ fault: 'another entry', entry, read: e });
  });
  return faults;
}

/** Where a click in the list led; the four readings do not depend on one another. @param {number} block @param {Arrival | null} a @returns {Faults} */
export function judgeGoTo(block, a) {
  if (!a) return [NOTHING];
  /** @type {Faults} */
  const faults = [];
  if (!same(a.selection, [block, block])) faults.push({ fault: 'selection', read: a.selection });
  if (a.focus !== true) faults.push({ fault: 'focus' });
  const l = a.line;
  if (!l || !(l[2] > l[0] && l[3] > l[1] && l[0] >= 0 && l[1] >= 0 && l[2] <= a.viewport[0] && l[3] <= a.viewport[1])) faults.push({ fault: 'place', read: l });
  if (a.inside !== true) faults.push({ fault: 'cover', read: a.at_point });
  return faults;
}

/** @param {string} before @param {string} after @param {number[]} steps per transaction since loading @returns {Faults} */
export function judgeDocument(before, after, steps) {
  /** @type {Faults} */
  const faults = steps.flatMap((n, transaction) => (n === 0 ? [] : [{ fault: 'a transaction with a step', transaction, steps: n }]));
  if (!steps.length) faults.push({ fault: 'no transaction seen' });
  if (!before || !after) faults.push(NOTHING);
  else if (before !== after) faults.push({ fault: 'Markdown changed' });
  return faults;
}

/** The controls' stylesheets, appended last. @type {Record<string, string>} */
export const controlCss = {
  open: '.minimap[hidden] { display: flex }',
  widths: '.minimap-segment { flex-grow: 1 !important }',
  cover: 'body::after { content: ""; position: fixed; inset: 0; z-index: 99999 }',
  colours: '.minimap-segment { background: #000 !important }\n.minimap-unlabeled { background: #f0f !important }',
};
/** Every piece was reported with this fault. @param {Faults} faults @param {string} fault */
const every = (faults, fault) => RUNS.every((_, piece) => faults.some((f) => f.fault === fault && f.piece === piece));
/** Whether the reading a control is meant for failed because of it; no piece keeps its share when all are equally wide. */
export const caught = {
  open: (/** @type {Faults} */ closed) => closed.some((f) => f.fault === 'the strip has a box'),
  widths: (/** @type {Faults} */ widths) => every(widths, 'width'),
  /** The cover is seen, and the other three readings are those of the run proper. @param {number} block @param {Arrival | null} was @param {Arrival | null} covered */
  cover: (block, was, covered) => !!was?.line && !!covered?.line && judgeGoTo(block, covered).some((f) => f.fault === 'cover') &&
    same(was.selection, covered.selection) && was.focus === covered.focus && distance(was.line, covered.line) <= PLACE_PX,
  colours: (/** @type {Faults} */ colours) => every(colours, 'colour'),
};

/**
 * The sentence of the whole run. Throws when the run did not judge what it has to: that is no reading.
 * @param {Array<{ theme: string, page: Rgb, parts: Record<string, Faults>, controls: Record<string, boolean> }>} runs
 */
export function reading(runs) {
  if (!same(runs.map((r) => r.theme).sort(), [...THEMES].sort())) throw new Error('not both themes, once each');
  if (same(runs[0].page, runs[1].page)) throw new Error('the page has the same background in both themes');
  for (const r of runs) for (const p of PARTS) if (!Array.isArray(r.parts[p])) throw new Error(`not judged: ${r.theme}: ${p}`);
  if (runs.some((r) => CONTROLS.some((c) => r.controls[c] !== true))) return SAYS_NOTHING;
  const failed = runs.flatMap((r) => PARTS.filter((p) => r.parts[p].length).map((p) => `${r.theme}: ${p}`));
  return failed.length ? `failed: ${failed.join(', ')}` : PASS;
}

/** The fixture has no such files, so the demo's server answers 404 and Chromium logs it. @param {string} error */
export const expected404 = (error) => new RegExp(`^log: Failed to load resource: the server responded with a status of 404 .*/api/(sections|support|register|placement)/${SAMPLE.replace('.', '\\.')}$`).test(error);
