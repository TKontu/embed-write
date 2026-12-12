// @ts-check
// RE-03, first part: the page side of the ribbon check (ribbon-browser.js serves and drives it). Reports attributes,
// boxes, lines and node numbers; ribbon-rule.js judges them. The box reading, node numbering, grouping and
// layout-shift observer are copied from select-page.js and provenance-page.js, which export nothing.
import { currentProvenance, provenanceKey, provenancePlugin } from 'docmodel';
import { areProvenanceMarksOn, createEditor, isSignalOverlayOn, provenanceMarksPlugin, selectedSignalGranularity, selectedSignalOverlay,
  signalDecorationsPlugin, toggleProvenanceMarks, updateSignalOverlay } from '../src/index.js';

const root = /** @type {HTMLElement} */ (document.getElementById('editor'));
const { view, getMarkdown } = await createEditor({ root, markdown: await (await fetch('/bench-document.md')).text() });
view.dispatch(view.state.tr); // settle docmodel block ids, as in FP-03
view.updateState(view.state.reconfigure({ plugins: [...view.state.plugins,
  signalDecorationsPlugin(() => [], { initiallyOn: false, initialGranularity: 'section' }), provenancePlugin(), provenanceMarksPlugin()] }));
const blocks = () => /** @type {HTMLElement[]} */ ([...view.dom.children]);
const ids = blocks().map((_, i) => view.state.doc.child(i).attrs.id);
view.dispatch(view.state.tr.setMeta(provenanceKey, { restore: ids.map((node) => ({ node, kind: 'machine', run: 'made-up-run' })) }));
if (new Set(ids).size !== ids.length || currentProvenance(view.state).length !== ids.length) throw new Error('not one id and one provenance entry per block');

/** The number of steps of every transaction since the last reading. @type {number[]} */
const sent = [];
const { dispatchTransaction } = view.props;
view.setProps({ dispatchTransaction(tr) {
  sent.push(tr.steps.length);
  if (dispatchTransaction) dispatchTransaction.call(view, tr);
  else view.updateState(view.state.apply(tr));
} });
const command = (/** @type {typeof toggleProvenanceMarks} */ fn) => { if (!fn(view.state, view.dispatch)) throw new Error('a command was refused'); };

const frame = () => new Promise((resolve) => requestAnimationFrame(resolve));
const settle = async () => {
  for (let i = 0; i < 3; i += 1) await frame(); // layout-shift entries of the second frame are queued after it
  await new Promise((resolve) => setTimeout(resolve, 0));
};
const box = (/** @type {DOMRect} */ r) => [r.left, r.top, r.right, r.bottom];
/** One box per line of every text node. @param {Node} top */
const linesIn = (top) => {
  const out = [];
  const walker = document.createTreeWalker(top, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const range = document.createRange();
    range.selectNodeContents(/** @type {Node} */ (walker.currentNode));
    out.push(...[...range.getClientRects()].map(box));
  }
  return out;
};
/** @type {WeakMap<Node, number>} */
const numbers = new WeakMap();
let next = 0;
const numberOf = (/** @type {Node} */ n) => {
  if (!numbers.has(n)) numbers.set(n, ++next);
  return numbers.get(n);
};
/** @type {number[]} */
const shifts = [];
const take = (/** @type {PerformanceEntry[]} */ list) => shifts.push(...list.map((e) => /** @type {any} */ (e).value));
const observer = new PerformanceObserver((list) => take(list.getEntries()));
observer.observe({ type: 'layout-shift' });
const measure = async () => {
  await settle();
  take(observer.takeRecords());
  return { blocks: blocks().map((el) => ({ node: numberOf(el), box: box(el.getBoundingClientRect()), lines: linesIn(el) })),
    shifts: shifts.splice(0), scroll: [document.documentElement.scrollWidth, document.documentElement.scrollHeight] };
};
const atTop = async () => {
  scrollTo(0, 0);
  await settle();
  if (scrollX || scrollY) throw new Error('the page is not at its top');
};

/** @type {any} */ (window).bench = {
  info: () => ({ viewport: { width: innerWidth, height: innerHeight, scale: devicePixelRatio }, theme: matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light',
    blocks: blocks().length, headings: blocks().flatMap((el, i) => (/^H\d$/.test(el.tagName) ? [i] : [])), lines: blocks().map((el) => linesIn(el).length) }),
  /** The row's premises as the page is, with the overlay off. */
  premises: () => ({ left: blocks().map((el) => el.getBoundingClientRect().left),
    blocks: [...new Set(blocks().map((el) => {
      const [s, before] = [getComputedStyle(el), getComputedStyle(el, '::before')];
      return JSON.stringify({ position: s.position, border_left: s.borderLeftWidth, padding_left: s.paddingLeft, before: before.content });
    }))].map((s) => JSON.parse(s)),
    overflow: (() => { const out = []; for (let e = /** @type {Element | null} */ (blocks()[0]); e; e = e.parentElement) out.push(getComputedStyle(e).overflow); return [...new Set(out)]; })() }),
  /** Stores the signals; the overlay stays off. @param {Array<{ block: number }>} signals */
  async store(signals) {
    command(updateSignalOverlay({ signals: /** @type {any} */ (signals.map(({ block, ...s }) => ({ ...s, node_id: ids[block] }))) }));
    await settle();
  },
  markdown: () => getMarkdown(),
  selected: () => ({ on: isSignalOverlayOn(view.state), overlay: selectedSignalOverlay(view.state), level: selectedSignalGranularity(view.state) }),
  /** What is there at the top of the page, before any selection. */
  async start() { await atTop(); take(observer.takeRecords()); shifts.length = 0; return measure(); },
  /** One selection at the top of the page; what is there after it, and the transactions it sent. @param {boolean} on @param {string} granularity */
  async select(on, granularity) {
    await atTop();
    take(observer.takeRecords());
    shifts.length = 0;
    sent.length = 0;
    command(updateSignalOverlay({ on, overlay: 'moves', granularity }));
    const place = await measure();
    return { place, sent: sent.slice() };
  },
  /** RE-12's marks. @param {boolean} on */
  async marks(on) {
    if (areProvenanceMarksOn(view.state) !== on) command(toggleProvenanceMarks);
    await settle();
    return blocks().filter((el) => el.getAttribute('data-provenance') === 'machine').length;
  },
  /** Scrolls the block `from` up; the blocks from it on that are wholly in view, and what they show. @param {number} from */
  async group(from) {
    const own = blocks().slice(from);
    scrollTo(0, Math.round(scrollY + own[0].getBoundingClientRect().top - 30));
    await settle();
    const read = [];
    for (const el of own) {
      const rect = el.getBoundingClientRect();
      if (rect.top < 0 || rect.bottom > innerHeight) break;
      const of = (/** @type {string} */ name) => el.getAttribute(`data-signal-${name}`);
      const s = getComputedStyle(el);
      read.push({ box: box(rect), text_colour: s.color, colour: s.getPropertyValue('--signal-color').trim(),
        shown: el.classList.contains('signal') || of('level') ? { kind: of('kind'), layer: of('layer'), strength: of('strength'), level: of('level') } : null });
    }
    if (!read.length) throw new Error(`block ${from} is not wholly in view`);
    return { blocks: read, page: [3, Math.round(read[0].box[1] + 5)] };
  },
  /** Whether a layout-shift entry arrives when something does move (a block put above the editor). */
  async shiftObserverAlive() {
    await atTop();
    take(observer.takeRecords());
    shifts.length = 0;
    root.before(Object.assign(document.createElement('div'), { style: 'height: 100px' }));
    await settle();
    take(observer.takeRecords());
    return shifts.length > 0;
  },
};
