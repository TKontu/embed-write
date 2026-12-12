// EP-03: the page side of the memory bench (memory-browser.js serves and drives it) in typing-page.html.
// `?arm=` is base, signals or planted (memory-stats.js). typing-page.js exports nothing and runs on import,
// so its overlay set-up (every third block, kinds and levels as there) is restated here.
import { TextSelection } from '@milkdown/prose/state';
import { createEditor, setSignals, signalDecorationsPlugin, signalOverlayKey, updateSignalOverlay } from '../src/index.js';
import { ARMS } from './memory-stats.js';

const arm = new URLSearchParams(location.search).get('arm');
if (!ARMS.includes(arm)) throw new Error(`unknown arm: ${arm}`);
const root = document.getElementById('editor');
const { view } = await createEditor({ root, markdown: await (await fetch('/bench-document.md')).text() });
view.dispatch(view.state.tr); // settle docmodel block ids, as in FP-03
view.updateState(view.state.reconfigure({
  plugins: [...view.state.plugins, signalDecorationsPlugin(() => [], { initiallyOn: false })] }));

const signalled = [];
view.state.doc.forEach((node, _pos, i) => { if (i % 3 === 0) signalled.push(node.attrs.id); });
/** The `n`-th set: new objects on the same blocks at the same levels (so as many are shown), other values. */
const signalSet = (n) => signalled.map((id, k) => ({ node_id: id, kind: `m${(k + n) % 5}`, confidence: ((k + n) % 10) / 10,
  layer: (k + n) % 2 ? 'confirmed' : 'provisional', level: k % 2 ? 'sentence' : 'paragraph' }));
if (arm !== 'base') updateSignalOverlay({ on: true, signals: signalSet(0) })(view.state, view.dispatch);

/**
 * Start, middle and end: the paragraph nearest to each that the overlay tints, as in typing-page.js; the
 * trial's short document has too few of those, so there any paragraph.
 */
const blocks = view.state.doc.childCount;
const pick = (ok) => {
  const found = [];
  view.state.doc.forEach((node, _pos, i) => { if (ok(i) && node.type.name === 'paragraph') found.push(i); });
  return [0, blocks / 2, blocks - 1].map((want) =>
    found.reduce((a, b) => (Math.abs(b - want) < Math.abs(a - want) ? b : a)));
};
let places = pick((i) => i % 12 === 6);
if (new Set(places).size !== places.length) places = pick(() => true);
if (new Set(places).size !== places.length) throw new Error('the document is too short for three places');

const texts = () => { const out = []; view.state.doc.forEach((node) => out.push(node.textContent)); return out; };
const opened = texts();
const size = view.state.doc.content.size;
/** planted only: every decoration set that a new set of signals replaced. */
const kept = [];
let sets = 0;
let place = 0;
let offset = 0;

window.bench = {
  info: () => ({ arm, blocks, places, signals_per_set: arm === 'base' ? 0 : signalled.length, plugins: view.state.plugins.length }),
  /** Caret in the middle of place `p`'s paragraph, in view. */
  place(p) {
    place = places[p];
    let pos = 0;
    for (let i = 0; i < place; i += 1) pos += view.state.doc.child(i).nodeSize;
    offset = view.state.doc.child(place).content.size >> 1;
    view.focus();
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, pos + 1 + offset)).scrollIntoView());
    return document.hasFocus() && view.hasFocus();
  },
  frame: () => new Promise((done) => { requestAnimationFrame(() => done(true)); }),
  /** True when the place's paragraph is the opened one plus exactly `typed`, and nothing else changed size. */
  holds(typed) {
    const was = opened[place];
    return view.state.doc.content.size === size + typed.length
      && view.state.doc.child(place).textContent === was.slice(0, offset) + typed + was.slice(offset);
  },
  /** A new set of analysis results arrives (signals and planted). */
  analysis() {
    if (arm === 'base') return;
    if (arm === 'planted') kept.push(signalOverlayKey.getState(view.state).decorations);
    sets += 1;
    if (!setSignals(signalSet(sets))(view.state, view.dispatch)) throw new Error('setSignals was refused');
  },
  /** For a checkpoint: what is on the page, and whether the text is the opened one. */
  state: () => ({ decorations: root.querySelectorAll('.signal').length, signal_sets_applied: sets, sets_kept: kept.length,
    text_as_opened: texts().every((t, i) => t === opened[i]) && view.state.doc.childCount === blocks }),
};
