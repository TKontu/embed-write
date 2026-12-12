// RE-11 observations in the editor. Geometry, grouping, cursor and observer follow provenance-page.js.
import { TextSelection } from '@milkdown/prose/state';
import { createEditor, GRANULARITIES, OVERLAYS, isSignalOverlayOn, selectedSignalGranularity,
  selectedSignalOverlay, setSignalGranularity, setSignalOverlay, signalDecorationsPlugin,
  updateSignalOverlay } from '../src/index.js';

const root = document.querySelector('#editor');
const { view, getMarkdown } = await createEditor({ root, markdown: await (await fetch('/bench-document.md')).text() });
view.dispatch(view.state.tr); // settle the docmodel ids
view.updateState(view.state.reconfigure({ plugins: [...view.state.plugins, signalDecorationsPlugin(() => [])] }));

const blocks = () => [...view.dom.children];
const ids = blocks().map((_, i) => view.state.doc.child(i).attrs.id);
if (ids.length !== 16 || ids.some(id => !id) || new Set(ids).size !== 16) throw Error('expected 16 distinct block ids');
const signals = OVERLAYS.flatMap((overlay, i) => GRANULARITIES.map((level, j) => ({
  node_id: ids[i * 3 + j], overlay, level, kind: 'm' + i, confidence: 0.9, layer: 'confirmed',
})));
if (location.search === '?duplicate') {
  signals.push({ ...signals.find(s => s.overlay === 'moves' && s.level === 'paragraph'), node_id: ids[15] });
}

const steps = [];
const dispatch = view.props.dispatchTransaction;
view.setProps({ dispatchTransaction(tr) {
  steps.push(tr.steps.length);
  if (dispatch) dispatch.call(view, tr);
  else view.updateState(view.state.apply(tr));
} });
function command(fn) {
  if (!fn(view.state, view.dispatch)) throw Error('overlay command refused');
}
const marked = el => el.classList.contains('signal') || el.getAttributeNames().some(a => a.startsWith('data-signal-'));
function state() {
  const elements = blocks();
  const marks = elements.flatMap((el, i) => marked(el) ? [{
    id: view.state.doc.child(i).attrs.id, overlay: el.dataset.signalOverlay ?? null, level: el.dataset.signalLevel ?? null,
  }] : []);
  const all = [view.dom, ...view.dom.querySelectorAll('*')].filter(marked);
  return { on: isSignalOverlayOn(view.state), overlay: selectedSignalOverlay(view.state),
    level: selectedSignalGranularity(view.state), marks, other: all.length - marks.length, markdown: getMarkdown() };
}

const frame = () => new Promise(resolve => requestAnimationFrame(resolve));
async function settle() {
  await frame();
  await frame();
  await frame();
  await new Promise(resolve => setTimeout(resolve, 0));
}
const box = r => [r.left, r.top, r.right, r.bottom];
function linesIn(el) {
  const lines = [];
  const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const range = document.createRange();
    range.selectNodeContents(walker.currentNode);
    lines.push(...[...range.getClientRects()].map(box));
  }
  return lines;
}
const numbers = new WeakMap();
let next = 0;
const shifts = [];
const take = entries => shifts.push(...entries.map(e => e.value));
const observer = new PerformanceObserver(list => take(list.getEntries()));
observer.observe({ type: 'layout-shift' });
async function atTop() {
  scrollTo(0, 0);
  await settle();
  if (scrollX || scrollY) throw Error('measurement away from origin');
}
async function measure() {
  await atTop();
  take(observer.takeRecords());
  return {
    blocks: blocks().map(el => {
      if (!numbers.has(el)) numbers.set(el, ++next);
      return { node: numbers.get(el), box: box(el.getBoundingClientRect()), lines: linesIn(el) };
    }),
    shifts: shifts.splice(0), scroll: [document.documentElement.scrollWidth, document.documentElement.scrollHeight],
  };
}

window.bench = {
  info: () => ({ ids, theme: matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light',
    viewport: [innerWidth, innerHeight, devicePixelRatio], identical: new Set(blocks().map(el => el.textContent)).size === 1,
    lines: blocks().map(el => linesIn(el).length) }),
  state, measure, atTop, steps: () => steps.splice(0),
  store: () => command(updateSignalOverlay({ signals })),
  pair: (overlay, granularity) => command(updateSignalOverlay({ overlay, granularity })),
  overlay: name => command(setSignalOverlay(name)),
  level: name => command(setSignalGranularity(name)),
  cursor(i) {
    let pos = 0;
    for (let k = 0; k < i; k++) pos += view.state.doc.child(k).nodeSize;
    view.focus();
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, pos + 6)));
    if (!document.hasFocus() || !view.hasFocus() || view.state.selection.from !== pos + 6) throw Error('cursor placement failed');
  },
  async group(from) {
    const elements = blocks().slice(from);
    scrollTo(0, Math.round(scrollY + elements[0].getBoundingClientRect().top - 30));
    await settle();
    const group = [];
    for (const el of elements) {
      const rect = el.getBoundingClientRect();
      if (rect.left < 0 || rect.top < 0 || rect.right > innerWidth || rect.bottom > innerHeight) break;
      group.push({ box: box(rect), lines: linesIn(el) });
    }
    if (!group.length) throw Error('block ' + from + ' is not wholly in view');
    return { blocks: group, page: [3, Math.round(group[0].box[1] + 5)] };
  },
  async observerAlive() {
    await measure();
    root.before(Object.assign(document.createElement('div'), { style: 'height: 100px' }));
    await settle();
    take(observer.takeRecords());
    return shifts.splice(0);
  },
};
