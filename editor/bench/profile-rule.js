// @ts-check
// FP-03: plan, effect checks, figures and reading rule of the browser profile (profile-browser.js), as
// frozen in docs/todo-05-visualization.md before any browser figure. Pure, except that the checks read a DOM.
import { median, p95 } from './typing-stats.js';

/** @typedef {{ times: Record<string, number[]>, faults: string[] }} Load times in ms by kind, in order */

export const KINDS = ['open', 'on', 'off', 'granularity', 'jump'];
/** ms; the planner's, not a standard of the project. A figure equal to its limit is within it. @type {Record<string, number>} */
export const LIMITS = { open: 5000, on: 200, off: 200, granularity: 200, jump: 100 };
export const LOADS = 5;
/** The control load's busy loop in the first frame after the call; `open` has no control. */
export const CONTROL_MS = 300;
const CONTROLLED = KINDS.filter((k) => k !== 'open');
const CANNOT_SEE = 'cannot tell: the bench does not see a slow frame';

/** One load, in order. @type {{ kind?: string, untimed?: string, level?: string, j?: number }[]} */
export const PLAN = [
  { kind: 'open' },
  { untimed: 'signals' },
  ...Array.from({ length: 20 }, (_, i) => ({ kind: i % 2 ? 'off' : 'on' })),
  { untimed: 'on' },
  ...Array.from({ length: 10 }, (_, i) => ({ kind: 'granularity', level: i % 2 ? 'paragraph' : 'sentence' })),
  ...Array.from({ length: 20 }, (_, i) => ({ kind: 'jump', j: i + 1 })),
];

/** @param {number} j 1 to 20 @param {number} scrollHeight @param {number} innerHeight */
export const jumpTop = (j, scrollHeight, innerHeight) => Math.round(((7 * j) % 20) / 19 * (scrollHeight - innerHeight));

/** The signals of fp03-profile.js. @param {any} doc */
export function madeUpSignals(doc) {
  /** @type {string[]} */
  const ids = [];
  doc.forEach((/** @type {any} */ node) => ids.push(node.attrs.id));
  return ids.filter((_, i) => i % 3 === 0).map((id, k) => ({ node_id: id, kind: `m${k % 5}`,
    confidence: (k % 10) / 10, layer: k % 2 ? 'confirmed' : 'provisional', level: k % 2 ? 'sentence' : 'paragraph' }));
}

/** Blocks of a synthetic text, counted in the text itself: they are parted by blank lines. @param {string} markdown */
export const blockCount = (markdown) => markdown.trimEnd().split('\n\n').length;

// Each check returns null, or what is wrong.
/** @param {any} doc @param {number} blocks */
export function openFault(doc, blocks) {
  if (doc.childCount !== blocks) return `open: ${doc.childCount} blocks, the text has ${blocks}`;
  let bare = 0;
  doc.forEach((/** @type {any} */ node) => { if (typeof node.attrs.id !== 'string' || !node.attrs.id) bare += 1; });
  return bare ? `open: ${bare} blocks without an id` : null;
}

/** @param {ParentNode} root */
export function offFault(root) {
  const n = root.querySelectorAll('.signal').length;
  return n ? `off: ${n} elements still show .signal` : null;
}

/** A block is known by its position among the editor's top-level children. @param {Element} dom @param {any[]} signals @param {any} doc @param {string} level */
export function shownFault(dom, signals, doc, level) {
  const want = new Set(signals.filter((s) => s.level === level).map((s) => s.node_id));
  if (dom.children.length !== doc.childCount) return `${dom.children.length} elements for ${doc.childCount} blocks`;
  let wrong = 0;
  let shown = 0;
  [...dom.children].forEach((el, i) => {
    const is = el.classList.contains('signal');
    shown += Number(is);
    if (is !== want.has(doc.child(i).attrs.id) || (is && el.getAttribute('data-signal-level') !== level)) wrong += 1;
  });
  const inner = dom.querySelectorAll('.signal').length - shown;
  return wrong || inner || shown !== want.size
    ? `${level}: ${wrong} blocks wrongly shown, ${inner} marks inside blocks, ${shown} shown of ${want.size}` : null;
}

/** @param {number} at @param {number} top */
export const jumpFault = (at, top) => (Math.abs(at - top) <= 2 ? null : `jump: at ${at}, not ${top}`);

/** Nearest-rank 95th percentile; for a single time, that time. @param {number[]} times */
export const loadFigure = (times) => p95(times);

/** Why a load is void; empty for a good one. @param {Load | undefined} load @returns {string[]} */
export function voidReasons(load) {
  if (!load) return ['the load is missing'];
  const out = [...load.faults];
  for (const kind of KINDS) {
    const want = PLAN.filter((s) => s.kind === kind).length;
    const got = (load.times[kind] ?? []).filter(Number.isFinite).length;
    if (got !== want || load.times[kind].length !== want) out.push(`${kind}: ${got} of ${want} actions measured`);
  }
  return out;
}

/**
 * The frozen rule. A void run has no reading and no figures.
 * @param {(Load | undefined)[]} loads the five loads @param {Load | undefined} control
 * @returns {{ reading: string | null, kinds: Record<string, any>, void_reasons?: string[] }}
 */
export function readRun(loads, control) {
  const why = [...loads.flatMap((l, i) => voidReasons(l).map((w) => `load ${i + 1}: ${w}`)),
    ...voidReasons(control).map((w) => `control load: ${w}`)];
  if (loads.length !== LOADS) why.push(`${loads.length} of ${LOADS} loads`);
  if (why.length) return { reading: null, kinds: {}, void_reasons: why };
  const good = /** @type {Load[]} */ (loads);
  const kinds = Object.fromEntries(KINDS.map((kind) => {
    const figures = good.map((l) => loadFigure(l.times[kind]));
    const figure = median(figures);
    const over = figures.filter((f) => f > LIMITS[kind]).length;
    const state = figure > LIMITS[kind] ? 'over' : over >= 2 ? 'unstable' : 'within';
    return [kind, { state, figure_ms: figure, limit_ms: LIMITS[kind], loads_over: over, load_figures_ms: figures }];
  }));
  const named = (/** @type {string} */ state) => KINDS.filter((k) => kinds[k].state === state).join(', ');
  const unstable = named('unstable');
  let reading = 'within the limits';
  if (CONTROLLED.some((k) => /** @type {Load} */ (control).times[k].some((t) => t < CONTROL_MS))) reading = CANNOT_SEE;
  else if (named('over')) reading = `over the limit: ${named('over')}${unstable ? `; unstable: ${unstable}` : ''}`;
  else if (unstable) reading = `cannot tell: the loads differ too much: ${unstable}`;
  return { reading, kinds };
}
