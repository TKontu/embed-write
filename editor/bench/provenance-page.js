// @ts-check
// RE-12: the page side of the provenance-mark check (provenance-browser.js serves and drives it). Reports boxes,
// lines, node numbers and shown values; provenance-rule.js judges them. The box reading, node numbering and
// layout-shift observer are copied from fit-page.js, which exports nothing.
import { TextSelection } from '@milkdown/prose/state';
import { currentProvenance, provenanceKey, provenancePlugin } from 'docmodel';
import { FITS, areProvenanceMarksOn, createEditor, provenanceMarksPlugin, signalDecorationsPlugin, toggleProvenanceMarks, updateSignalOverlay } from '../src/index.js';

const root = /** @type {HTMLElement} */ (document.getElementById('editor'));
const { view, getMarkdown } = await createEditor({ root, markdown: await (await fetch(`/bench-document.md${location.search}`)).text() });
view.dispatch(view.state.tr); // settle docmodel block ids, as in FP-03
view.updateState(view.state.reconfigure({ plugins: [...view.state.plugins, signalDecorationsPlugin(() => [], { initiallyOn: false }), provenancePlugin(), provenanceMarksPlugin()] }));

/** The textblocks in document order; every three of them are human, machine, machine-edited. */
const textblocks = () => {
  /** @type {Array<{ id: string, pos: number, el: HTMLElement }>} */
  const out = [];
  view.state.doc.descendants((node, pos) => {
    if (node.isTextblock) out.push({ id: node.attrs.id, pos, el: /** @type {HTMLElement} */ (view.nodeDOM(pos)) });
    return !node.isTextblock;
  });
  return out;
};
const KINDS = [null, 'machine', 'machine-edited'];
const entries = textblocks().flatMap(({ id }, k) => (KINDS[k % 3] ? [{ node: id, kind: KINDS[k % 3], run: 'made-up-run' }] : []));
view.dispatch(view.state.tr.setMeta(provenanceKey, { restore: entries }));
if (currentProvenance(view.state).length !== entries.length) throw new Error('the made-up provenance was not taken');

const frame = () => new Promise((resolve) => requestAnimationFrame(resolve));
const task = () => new Promise((resolve) => setTimeout(resolve, 0));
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
/** @type {WeakMap<Node, number>} */
const numbers = new WeakMap();
let next = 0;
const numbered = () => nodesIn(view.dom).map((n) => {
  if (!numbers.has(n)) numbers.set(n, ++next);
  return numbers.get(n);
});
/** The boxes are those of every element of the document (blocks, containers, marks), the lines per textblock. */
const measure = () => ({ boxes: [view.dom, ...view.dom.querySelectorAll('*')].map((e) => box(e.getBoundingClientRect())), lines: textblocks().map((b) => linesIn(b.el)),
  nodes: numbered(), scroll: [document.documentElement.scrollWidth, document.documentElement.scrollHeight] });

/** @type {number[]} */
let shifts = [];
const take = (/** @type {PerformanceEntry[]} */ list) => { for (const e of list) shifts.push(/** @type {any} */ (e).value); };
const shiftObserver = new PerformanceObserver((list) => take(list.getEntries()));
shiftObserver.observe({ type: 'layout-shift' });
const settle = async () => {
  scrollTo(0, 0);
  await frame();
  await frame();
  await task();
  take(shiftObserver.takeRecords());
  shifts = [];
};
const command = (/** @type {typeof toggleProvenanceMarks} */ fn) => { if (!fn(view.state, view.dispatch)) throw new Error('a command was refused'); };

/** @type {any} */ (window).bench = {
  info: () => ({ viewport: { width: innerWidth, height: innerHeight, scale: devicePixelRatio }, theme: matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light',
    textblocks: textblocks().length, entries: entries.length }),
  /** Whether the marks are on, the attribute of each textblock, and how many elements of the page have it. */
  state: () => ({ on: areProvenanceMarksOn(view.state), shown: textblocks().map((b) => b.el.getAttribute('data-provenance')),
    elements: document.querySelectorAll('[data-provenance]').length, markdown: getMarkdown(), provenance: currentProvenance(view.state).map((e) => e.kind).sort() }),
  async measure() {
    await settle();
    return { ...measure(), shifts: [] };
  },
  /** Toggles the marks at the top of the page; what is there two frames later, and the layout shifts on the way. */
  async toggle() {
    await settle();
    command(toggleProvenanceMarks);
    await frame();
    await frame();
    await frame(); // layout-shift entries of the second frame are queued after it
    await task();
    take(shiftObserver.takeRecords());
    return { ...measure(), shifts: shifts.slice() };
  },
  /** Scrolls the textblocks `from` to `from + 2` into view; their boxes and shown values there. @param {number} from */
  async group(from) {
    const own = textblocks().slice(from, from + 3);
    scrollTo(0, Math.round(scrollY + own[0].el.getBoundingClientRect().top - 30));
    await frame();
    await frame();
    const read = own.map(({ el }) => ({ box: box(el.getBoundingClientRect()), lines: linesIn(el).length, text_colour: getComputedStyle(el).color, shown: el.getAttribute('data-provenance'),
      signal: Object.fromEntries(['layer', 'strength', 'fit'].map((n) => [n, el.getAttribute(`data-signal-${n}`)])) }));
    if (read[0].box[1] < 0 || read[read.length - 1].box[3] > innerHeight) throw new Error(`the blocks from ${from} are not wholly in view`);
    return { blocks: read, page: [3, Math.round(read[0].box[1] + 5)] };
  },
  /** A signal on every textblock: each kind of provenance gets both states at both strengths; a fit on the first three forms. @param {boolean} on */
  async signals(on) {
    const signals = textblocks().map(({ id }, k) => ({ node_id: id, kind: `m${k % 5}`, layer: k % 2 ? 'provisional' : 'confirmed', confidence: k % 4 < 2 ? 0.9 : 0.3,
      ...(FITS[Math.floor(k / 3)] ? { fit: FITS[Math.floor(k / 3)] } : {}) }));
    command(updateSignalOverlay({ on, signals: on ? signals : [] }));
    await frame();
    await frame();
  },
  /** Puts the cursor five letters into a textblock. @param {number} k */
  async cursor(k) {
    view.focus();
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, textblocks()[k].pos + 6)));
    await frame();
    await frame();
    return document.hasFocus() && view.hasFocus();
  },
  /** Whether a layout-shift entry arrives when something does move (a block put above the editor). */
  async shiftObserverAlive() {
    await settle();
    root.before(Object.assign(document.createElement('div'), { style: 'height: 100px' }));
    for (let i = 0; i < 3; i += 1) await frame();
    await task();
    take(shiftObserver.takeRecords());
    return shifts.length > 0;
  },
};
