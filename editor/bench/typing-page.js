// EP-01: the page side of the typing bench (typing-latency.js serves and drives it). `?arm=` is one of
// plain (a bare EditorView), off and on (createEditor with the signal plugin); IA-03 adds base (the same
// as on) and, with analysisRequestPlugin too, answering, slow, erroring and stopped. Keeps numbers only.
import { EditorState, TextSelection } from '@milkdown/prose/state';
import { EditorView } from '@milkdown/prose/view';
import { keymap } from '@milkdown/prose/keymap';
import { baseKeymap } from '@milkdown/prose/commands';
import { assignIds, openMarkdown } from 'docmodel';
import { analysisRequestPlugin, createEditor, setSignals, signalDecorationsPlugin, signalOverlayKey, updateSignalOverlay } from '../src/index.js';
import { views } from '../src/render.js';
import { ANALYSIS_ARMS, ANALYSIS_PATH } from './typing-analysis.js';

const query = new URLSearchParams(location.search);
const arm = query.get('arm');
const root = document.getElementById('editor');

/** The same parsed document, schema and node/mark views as createEditor; no plugin but the base keymap. */
function plainView(markdown) {
  const { nodeViews, markViews } = views(document);
  return new EditorView(root, {
    state: EditorState.create({ doc: assignIds(openMarkdown(markdown).doc), plugins: [keymap(baseKeymap)] }),
    nodeViews: Object.fromEntries(nodeViews), markViews: Object.fromEntries(markViews),
  });
}

/** createEditor plus the overlay on every third top-level block, the signals as fp03-profile.js builds them. */
async function overlayView(markdown, on, extra = []) {
  const { view } = await createEditor({ root, markdown });
  view.dispatch(view.state.tr); // settle docmodel block ids, as in FP-03
  const ids = [];
  view.state.doc.forEach((node) => ids.push(node.attrs.id));
  const signals = ids.filter((_, i) => i % 3 === 0).map((id, k) => ({ node_id: id, kind: `m${k % 5}`,
    confidence: (k % 10) / 10, layer: k % 2 ? 'confirmed' : 'provisional', level: k % 2 ? 'sentence' : 'paragraph' }));
  view.updateState(view.state.reconfigure({
    plugins: [...view.state.plugins, signalDecorationsPlugin(() => [], { initiallyOn: false }), ...extra] }));
  updateSignalOverlay({ on, signals })(view.state, view.dispatch);
  return view;
}

// IA-03: what the analysis arms did, as times (performance.now()) and counts.
const did = { requests: [], applied: [], dispatch: [], errors: 0, rejections: 0 };
window.addEventListener('unhandledrejection', () => { did.rejections += 1; });

/** POSTs the dirty ids to the arm's service; an answer replaces those blocks' signals and keeps the others. */
function analysisPlugin() {
  const port = arm === 'stopped' ? query.get('stopped') : location.port; // nothing listens on `stopped`
  const url = `http://${location.hostname}:${port}${ANALYSIS_PATH}?arm=${arm}`;
  return analysisRequestPlugin({
    delayMs: 50,
    onRequest: async ({ ids }) => {
      did.requests.push(performance.now());
      const answer = await fetch(url, { method: 'POST', body: JSON.stringify({ ids: [...ids] }) });
      const { signals } = await answer.json();
      if (!answer.ok) throw new Error(`HTTP ${answer.status}`);
      const fresh = new Set(signals.map((s) => s.node_id));
      const all = signalOverlayKey.getState(view.state).signals.filter((s) => !fresh.has(s.node_id)).concat(signals);
      const start = performance.now();
      setSignals(all)(view.state, view.dispatch);
      did.applied.push(start);
      did.dispatch.push(performance.now() - start);
    },
    onError: () => { did.errors += 1; },
  });
}

const markdown = await (await fetch('/bench-document.md')).text();
if (!['plain', 'off', 'on', ...ANALYSIS_ARMS].includes(arm)) throw new Error(`unknown arm: ${arm}`);
const view = arm === 'plain' ? plainView(markdown) : await overlayView(markdown, arm !== 'off',
  ['plain', 'off', 'on', 'base'].includes(arm) ? [] : [analysisPlugin()]);

/**
 * Start, middle and end: the paragraph nearest to each whose index is 6 mod 12, i.e. one the overlay
 * tints at the default granularity (index divisible by 6) and not a heading (divisible by 12).
 */
const blocks = view.state.doc.childCount;
const candidates = [];
view.state.doc.forEach((node, pos, i) => { if (i % 12 === 6 && node.type.name === 'paragraph') candidates.push({ i, pos }); });
const nearest = (want) => candidates.reduce((a, b) => (Math.abs(b.i - want) < Math.abs(a.i - want) ? b : a));
const places = [0, blocks / 2, blocks - 1].map((want) => nearest(want).i);
if (new Set(places).size !== places.length) throw new Error('the document is too short for three places');

const size0 = view.state.doc.content.size;
/** Text of every block before typing, to prove at the end that only the sent keys were added. */
const before = [];
view.state.doc.forEach((node) => before.push(node.textContent));
const typed = new Map();

// Per key: latency, script time, and whether the letter was in the document when each was taken.
let keys = [];
/** First and last keydown of each place typed so far (IA-03). */
const spans = [];
const endSpan = () => { if (keys.length) spans.push([keys[0].stamp, keys[keys.length - 1].stamp]); };
const frame = new MessageChannel();
frame.port1.onmessage = ({ data: key }) => {
  const k = keys[key];
  k.latency = performance.now() - k.stamp;
  k.shown = view.state.doc.content.size > k.size;
};
let current = null;
window.addEventListener('keydown', (e) => {
  const key = keys.length;
  current = { stamp: e.timeStamp, start: performance.now(), size: view.state.doc.content.size, latency: NaN, script: NaN, shown: false, applied: false };
  keys.push(current);
  requestAnimationFrame(() => frame.port2.postMessage(key));
}, true);
// ProseMirror reads the DOM change in a mutation-observer microtask, which runs when a listener returns:
// this empty first listener lets it run before the last one, on the way up (`applied` counts that it did).
window.addEventListener('input', () => {}, true);
window.addEventListener('input', () => {
  if (!current) return;
  current.script = performance.now() - current.start;
  current.applied = view.state.doc.content.size > current.size;
});

window.bench = {
  info: () => ({ arm, blocks, places, signals_shown: root.querySelectorAll('.signal').length, plugins: view.state.plugins.length }),
  /** Caret in the middle of place `p`'s paragraph, in view; forgets the keys before. */
  place(p) {
    let pos = 0;
    for (let i = 0; i < places[p]; i += 1) pos += view.state.doc.child(i).nodeSize;
    const offset = view.state.doc.child(places[p]).content.size >> 1;
    view.focus();
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, pos + 1 + offset)).scrollIntoView());
    typed.set(places[p], offset);
    endSpan();
    keys = [];
    current = null;
    return document.hasFocus() && view.hasFocus();
  },
  done: () => keys.filter((k) => Number.isFinite(k.latency)).length,
  keys: () => keys,
  /** IA-03, read once, after the last key: what the arm did. `during`: between a place's first and last keydown. */
  analysis() {
    endSpan();
    const during = (times) => times.filter((t) => spans.some(([a, b]) => t >= a && t <= b)).length;
    return { dispatch: did.dispatch, counts: { requests: did.requests.length, requests_during_keys: during(did.requests),
      answers_applied: did.applied.length, answers_applied_during_keys: during(did.applied),
      on_error: did.errors, unhandled_rejections: did.rejections } };
  },
  /** True when the document is the opened one plus exactly `text` at each place. */
  check(text) {
    const after = [];
    view.state.doc.forEach((node) => after.push(node.textContent));
    return view.state.doc.content.size === size0 + typed.size * text.length && after.length === before.length
      && after.every((t, i) => t === (typed.has(i) ? before[i].slice(0, typed.get(i)) + text + before[i].slice(typed.get(i)) : before[i]));
  },
};
