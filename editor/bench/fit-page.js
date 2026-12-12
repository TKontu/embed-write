// @ts-check
// RE-05: the page side of the fit-underline check (fit-browser.js serves and drives it). Reports boxes, node
// numbers and shown values; fit-rule.js judges them. The box reading, node numbering and layout-shift
// observer are copied from state-page.js, which exports nothing.
import { FITS, createEditor, setSignals, signalDecorationsPlugin, updateSignalOverlay } from '../src/index.js';

const root = /** @type {HTMLElement} */ (document.getElementById('editor'));
const { view } = await createEditor({ root, markdown: await (await fetch('/bench-document.md')).text() });
view.dispatch(view.state.tr); // settle docmodel block ids, as in FP-03
view.updateState(view.state.reconfigure({ plugins: [...view.state.plugins, signalDecorationsPlugin(() => [], { initiallyOn: false })] }));

/** Per kind and state one group of neighbours: two blocks without fit, then one per fit value. */
const GROUP = [undefined, undefined, ...FITS];
const marks = ['m0', 'm4'].flatMap((kind) => ['provisional', 'confirmed'].flatMap((layer) => GROUP.map((fit) => ({ kind, layer, fit }))));
if (view.state.doc.childCount !== marks.length) throw new Error(`${view.state.doc.childCount} blocks, not ${marks.length}`);
const ids = marks.map((_, k) => view.state.doc.child(k).attrs.id);
/** Which fit each signal has after a change. @type {Record<string, (k: number) => string | undefined>} */
const CHANGES = { 'all get a fit': (k) => FITS[k % 3], 'all lose it': () => undefined,
  'every third one gets a fit': (k) => (k % 3 === 0 ? FITS[(k / 3) % 3] : undefined) };

const command = (/** @type {ReturnType<typeof setSignals>} */ fn) => { if (!fn(view.state, view.dispatch)) throw new Error('overlay command refused'); };
let level = '';
/** @type {Array<string | undefined>} */
let fits = [];
const signals = () => marks.map(({ kind, layer }, k) => ({ node_id: ids[k], kind, layer, confidence: 0.9, level, ...(fits[k] === undefined ? {} : { fit: fits[k] }) }));
const wanted = () => fits.map((f) => f ?? null);

const frame = () => new Promise((resolve) => requestAnimationFrame(resolve));
const task = () => new Promise((resolve) => setTimeout(resolve, 0));
const blocks = () => /** @type {HTMLElement[]} */ ([...view.dom.children]);
const shown = () => blocks().map((b) => b.getAttribute('data-signal-fit'));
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

/** @type {number[]} */
let shifts = [];
const take = (/** @type {PerformanceEntry[]} */ entries) => { for (const e of entries) shifts.push(/** @type {any} */ (e).value); };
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
let updates = 0;
const { updateState } = view;
view.updateState = function counted(state) { updates += 1; return updateState.call(this, state); };
/** @type {any} */
let active;

/** @type {any} */ (window).bench = {
  info: () => ({ viewport: { width: innerWidth, height: innerHeight, scale: devicePixelRatio }, light: matchMedia('(prefers-color-scheme: light)').matches,
    blocks: blocks().length, one_text: new Set(blocks().map((b) => b.textContent)).size === 1, smallest_gap_px: Math.min(...blocks().slice(1).map((b, i) =>
      b.getBoundingClientRect().top - blocks()[i].getBoundingClientRect().bottom)) }),
  /** Every signal at `name` level, with the groups' fits or with none. @param {string} name @param {boolean} withFits */
  async show(name, withFits) {
    level = name;
    fits = marks.map((m) => (withFits ? m.fit : undefined));
    command(updateSignalOverlay({ on: true, granularity: level, signals: signals() }));
    scrollTo(0, 0);
    await frame();
    await frame();
  },
  /** Scrolls one group into view; its blocks' boxes, lines and shown values there. @param {string} kind @param {string} layer */
  async group(kind, layer) {
    const own = blocks().filter((_, k) => marks[k].kind === kind && marks[k].layer === layer);
    scrollTo(0, Math.round(scrollY + own[0].getBoundingClientRect().top - 30));
    await frame();
    await frame();
    const read = own.map((el) => ({ box: box(el.getBoundingClientRect()), lines: linesIn(el), fit: el.getAttribute('data-signal-fit'),
      kind: el.getAttribute('data-signal-kind'), layer: el.getAttribute('data-signal-layer'), level: el.getAttribute('data-signal-level'), opacity: getComputedStyle(el).opacity }));
    if (read[0].box[1] < 0 || read[read.length - 1].box[3] + 10 > innerHeight) throw new Error(`the group ${kind} ${layer} is not wholly in view`);
    return { blocks: read, background: [3, Math.round(read[0].box[1] + 5)] };
  },
  /** All that is read before a change. */
  async begin() {
    await settle();
    updates = 0;
    active = { before: measure(), nodesBefore: numbered(), wantBefore: wanted(), shownBefore: shown() };
  },
  /** The change in one setSignals, then two frames. @param {string} name */
  async change(name) {
    fits = marks.map((_, k) => CHANGES[name](k));
    command(setSignals(signals()));
    await frame();
    await frame();
  },
  async end() {
    await frame(); // layout-shift entries of the second frame are queued after it
    await task();
    take(shiftObserver.takeRecords());
    return { judged: { ...active, after: measure(), nodesAfter: numbered(), wantAfter: wanted(), shownAfter: shown(), shifts: shifts.slice() }, updates };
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
