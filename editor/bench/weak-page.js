// @ts-check
// RE-08: the page side of the weak-signal check (weak-browser.js serves and drives it). Reports boxes, lines
// and computed values; weak-rule.js judges them. The box reading is copied from state-page.js, which exports
// nothing. Blocks are sorted so that each weak one stands under its strong twin.
import { createEditor, signalDecorationsPlugin, updateSignalOverlay } from '../src/index.js';

const root = /** @type {HTMLElement} */ (document.getElementById('editor'));
const { view } = await createEditor({ root, markdown: await (await fetch('/bench-document.md')).text() });
view.dispatch(view.state.tr); // settle docmodel block ids, as in FP-03
view.updateState(view.state.reconfigure({ plugins: [...view.state.plugins, signalDecorationsPlugin(() => [], { initiallyOn: false })] }));

const marks = ['m0', 'm1', 'm2', 'm3', 'm4'].flatMap((kind) => ['confirmed', 'provisional'].flatMap((layer) =>
  [0.9, 0.3].map((confidence) => ({ kind, layer, confidence }))));
/** The last block carries no signal. */
const PLAIN = marks.length;
if (view.state.doc.childCount !== marks.length + 1) throw new Error(`${view.state.doc.childCount} blocks, not ${marks.length + 1}`);

const frame = () => new Promise((resolve) => requestAnimationFrame(resolve));
const blocks = () => /** @type {HTMLElement[]} */ ([...view.dom.children]);
const box = (/** @type {DOMRect} */ r) => [r.left, r.top, r.right, r.bottom];
/** One box per line of every text node. @param {Node} top */
const linesIn = (top) => {
  const out = [];
  const walker = document.createTreeWalker(top, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const range = document.createRange();
    range.selectNodeContents(walker.currentNode);
    out.push(...[...range.getClientRects()].map(box));
  }
  return out;
};
/** @param {HTMLElement} el */
const opacityOf = (el) => {
  const around = [];
  for (let e = el.parentElement; e; e = e.parentElement) around.push(e);
  return { own: getComputedStyle(el).opacity, other: [...around, ...el.querySelectorAll('*')].map((e) => getComputedStyle(e).opacity).filter((o) => o !== '1') };
};

/** @type {any} */ (window).bench = {
  info: () => ({ viewport: { width: innerWidth, height: innerHeight, scale: devicePixelRatio }, theme: matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light',
    blocks: blocks().length, one_text: new Set(blocks().map((b) => b.textContent)).size === 1 }),
  /** The overlay on, every signal at `level`. @param {string} level */
  async show(level) {
    const signals = marks.map((m, k) => ({ ...m, node_id: view.state.doc.child(k).attrs.id, level }));
    if (!updateSignalOverlay({ on: true, granularity: level, signals })(view.state, view.dispatch)) throw new Error('overlay command refused');
    await frame();
    await frame();
  },
  /** Scrolls the four blocks of a kind, or the one without a signal (null), into view; what they show there. @param {string | null} kind */
  async group(kind) {
    const own = blocks().filter((_, k) => (kind === null ? k === PLAIN : marks[k]?.kind === kind));
    scrollTo(0, Math.round(scrollY + own[0].getBoundingClientRect().top - 30));
    await frame();
    await frame();
    const read = own.map((el) => ({ box: box(el.getBoundingClientRect()), lines: linesIn(el), opacity: opacityOf(el), text_colour: getComputedStyle(el).color,
      shown: Object.fromEntries(['kind', 'layer', 'strength', 'level'].map((n) => [n, el.getAttribute(`data-signal-${n}`)])) }));
    if (read[0].box[1] < 0 || read[read.length - 1].box[3] > innerHeight) throw new Error(`the group ${kind} is not wholly in view`);
    return { blocks: read, background: [3, Math.round(read[0].box[1] + 5)] };
  },
};
