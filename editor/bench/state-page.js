// @ts-check
// RE-06/RE-07: the page side of the provisional/confirmed check (state-browser.js serves and drives it).
// `?plant=` adds a control's stylesheet. Reports boxes, node numbers and states; state-rule.js judges them.
import { createEditor, setSignals, signalDecorationsPlugin, updateSignalOverlay } from '../src/index.js';

const planted = { // three class selectors and up, so that they win over signals.css
  border: '.signal.signal[data-signal-layer="provisional"] { border: 1px solid; }',
  same: '.signal.signal.signal[data-signal-layer] { background-color: color-mix(in srgb, var(--signal-color, transparent) 18%, transparent); outline: none; }',
};
const plant = new URLSearchParams(location.search).get('plant');
if (plant !== null) document.head.appendChild(document.createElement('style')).textContent = planted[/** @type {keyof typeof planted} */ (plant)];

const root = /** @type {HTMLElement} */ (document.getElementById('editor'));
const { view } = await createEditor({ root, markdown: await (await fetch('/bench-document.md')).text() });
view.dispatch(view.state.tr); // settle docmodel block ids, as in FP-03
view.updateState(view.state.reconfigure({ plugins: [...view.state.plugins, signalDecorationsPlugin(() => [], { initiallyOn: false })] }));

/** @typedef {'provisional' | 'confirmed'} State */
/**
 * Made-up signals on every top-level block but each seventh: five kinds with a colour and m5 without one,
 * each fourth weak. @type {Array<{ block: number, node_id: string, kind: string, confidence: number }>}
 */
const marks = [];
view.state.doc.forEach((node, _pos, block) => {
  if (block % 7 === 6) return;
  const k = marks.length;
  marks.push({ block, node_id: node.attrs.id, kind: `m${k % 6}`, confidence: k % 4 === 3 ? 0.3 : 0.9 });
});
const third = (/** @type {number} */ k) => k % 3 === 0;
/** Which state each signal has after a change. @type {Record<string, (k: number) => State>} */
const CHANGES = { 'all to confirmed': () => 'confirmed', 'all back to provisional': () => 'provisional',
  'a third to confirmed': (k) => (third(k) ? 'confirmed' : 'provisional') };

const command = (/** @type {ReturnType<typeof setSignals>} */ fn) => { if (!fn(view.state, view.dispatch)) throw new Error('overlay command refused'); };
let level = '';
/** @type {State[]} */
let states = [];
const signals = () => marks.map(({ node_id, kind, confidence }, k) => ({ node_id, kind, confidence, layer: states[k], level }));

const frame = () => new Promise((resolve) => requestAnimationFrame(resolve));
const task = () => new Promise((resolve) => setTimeout(resolve, 0));
const blocks = () => /** @type {HTMLElement[]} */ ([...view.dom.children]);
const box = (/** @type {DOMRect} */ r) => [r.left, r.top, r.right, r.bottom];
/** @param {Node} top */
const nodesIn = (top) => {
  const out = [];
  const walker = document.createTreeWalker(top, NodeFilter.SHOW_ALL);
  while (walker.nextNode()) out.push(walker.currentNode);
  return out;
};
/** One box per line of every text node. @param {Node} top */
const linesIn = (top) => nodesIn(top).filter((n) => n.nodeType === Node.TEXT_NODE).flatMap((n) => {
  const range = document.createRange();
  range.selectNodeContents(n);
  return [...range.getClientRects()].map(box);
});
const measure = () => ({ blocks: blocks().map((b) => box(b.getBoundingClientRect())), lines: linesIn(view.dom) });
/** @type {WeakMap<Node, number>} */
const numbers = new WeakMap();
let next = 0;
const numbered = () => nodesIn(view.dom).map((n) => {
  if (!numbers.has(n)) numbers.set(n, ++next);
  return numbers.get(n);
});
const sample = (/** @type {string} */ at) => {
  const all = blocks();
  return { at, blocks: marks.flatMap(({ block }) => (all[block] ? [{ block, className: all[block].className, layer: all[block].getAttribute('data-signal-layer') }] : [])) };
};

/** @type {number[]} */
let shifts = [];
const take = (/** @type {PerformanceEntry[]} */ entries) => { for (const e of entries) shifts.push(/** @type {any} */ (e).value); };
const shiftObserver = new PerformanceObserver((list) => take(list.getEntries()));
shiftObserver.observe({ type: 'layout-shift' });
let updates = 0;
const { updateState } = view;
view.updateState = function counted(state) { updates += 1; return updateState.call(this, state); };
/** @type {any} */
let active;

/** @type {any} */ (window).bench = {
  info: () => ({ viewport: { width: innerWidth, height: innerHeight, scale: devicePixelRatio }, light: matchMedia('(prefers-color-scheme: light)').matches,
    blocks: blocks().length, scroll_height: document.documentElement.scrollHeight, signals: marks.length,
    weak: marks.filter((m) => m.confidence < 0.5).length, weak_in_the_third: marks.filter((m, k) => m.confidence < 0.5 && third(k)).length }),
  /** Every signal at `name` level in one state, the overlay on at that level. @param {string} name @param {State} state */
  async show(name, state) {
    level = name;
    states = marks.map(() => state);
    command(updateSignalOverlay({ on: true, granularity: level, signals: signals() }));
    scrollTo(0, 0);
    await frame();
    await frame();
  },
  /** Scrolls the first strong paragraph of `kind` into view; its box and lines there, and a place outside the text column. @param {string} kind */
  async locate(kind) {
    const mark = marks.find((m) => m.kind === kind && m.confidence >= 0.5 && view.state.doc.child(m.block).type.name === 'paragraph');
    if (!mark) throw new Error(`no strong paragraph of kind ${kind}`);
    const el = blocks()[mark.block];
    scrollTo(0, Math.round(scrollY + el.getBoundingClientRect().top - 200));
    await frame();
    await frame();
    const b = box(el.getBoundingClientRect());
    if (b[1] < 0 || b[3] > innerHeight) throw new Error(`the block of kind ${kind} is not wholly in view`);
    return { block: mark.block, box: b, lines: linesIn(el), background: [3, Math.round((b[1] + b[3]) / 2)],
      shown: { level: el.getAttribute('data-signal-level'), layer: el.getAttribute('data-signal-layer'), opacity: getComputedStyle(el).opacity } };
  },
  /** All that is read before a change; forces the layout, so that the change's own count starts clean. */
  async begin() {
    scrollTo(0, 0);
    await frame();
    await frame();
    await task();
    take(shiftObserver.takeRecords());
    shifts = [];
    updates = 0;
    /** @type {MutationRecord[]} */
    const records = [];
    const observer = new MutationObserver((list) => records.push(...list));
    active = { before: measure(), nodesBefore: numbered(), wantBefore: states.slice(), samples: [sample('before')], observer, records };
    observer.observe(view.dom, { subtree: true, attributes: true, attributeFilter: ['class'], attributeOldValue: true });
  },
  /** The change in one setSignals, then two frames; nothing here asks for a layout. @param {string} name */
  async change(name) {
    states = marks.map((_, k) => CHANGES[name](k));
    command(setSignals(signals()));
    active.samples.push(sample('after the call'));
    await frame();
    active.samples.push(sample('frame 1'));
    await frame();
    active.samples.push(sample('frame 2'));
  },
  async end() {
    await frame(); // layout-shift entries of the second frame are queued after it
    await task();
    take(shiftObserver.takeRecords());
    const { observer, records, ...s } = active;
    records.push(...observer.takeRecords());
    observer.disconnect();
    const all = blocks();
    const written = marks.flatMap(({ block }) => {
      const own = records.filter((/** @type {MutationRecord} */ r) => r.target === all[block]);
      return own.length ? [{ block, classes: [...own.map((/** @type {MutationRecord} */ r) => r.oldValue ?? ''), all[block].className] }] : [];
    });
    return { judged: { ...s, after: measure(), nodesAfter: numbered(), wantAfter: states.slice(), shifts: shifts.slice(), written }, updates };
  },
  /** Whether a layout-shift entry arrives when something does move (a block put above the editor). */
  async shiftObserverAlive() {
    scrollTo(0, 0);
    await frame();
    await frame();
    await task();
    take(shiftObserver.takeRecords());
    shifts = [];
    root.before(Object.assign(document.createElement('div'), { style: 'height: 100px' }));
    for (let i = 0; i < 3; i += 1) await frame();
    await task();
    take(shiftObserver.takeRecords());
    return shifts.length > 0;
  },
};
