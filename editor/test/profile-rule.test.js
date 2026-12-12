// FP-03: the browser profile's plan, effect checks, figures and frozen reading rule, on synthetic numbers and
// a small jsdom editor (no browser here; `npm run bench:profile` is the browser run).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { setupDom } from './dom.js';
import * as rule from '../bench/profile-rule.js';
import { syntheticMarkdown } from '../bench/fp03-profile.js';

setupDom();
const { createEditor, signalDecorationsPlugin, updateSignalOverlay } = await import('../src/index.js');
const { KINDS, LIMITS, PLAN } = rule;

const count = { open: 1, on: 10, off: 10, granularity: 10, jump: 20 };
/** A good load in which every action of a kind takes `times[kind]`, or 40 ms. */
const load = (times = {}) => ({ faults: [], times: Object.fromEntries(KINDS.map((k) =>
  [k, Array.isArray(times[k]) ? times[k] : Array(count[k]).fill(times[k] ?? 40)])) });
const slow = () => load({ on: 340, off: 340, granularity: 340, jump: 340 });
/** Five loads; `over` gives per kind how many of them are one step over its limit. */
const five = (over = {}) => Array.from({ length: 5 }, (_, i) =>
  load(Object.fromEntries(Object.entries(over).map(([k, n]) => [k, i < n ? LIMITS[k] + 0.1 : LIMITS[k]]))));
const read = (over, control = slow()) => rule.readRun(five(over), control);

test('limits and counts are the row\'s', () => {
  assert.deepEqual(LIMITS, { open: 5000, on: 200, off: 200, granularity: 200, jump: 100 });
  assert.deepEqual(KINDS, ['open', 'on', 'off', 'granularity', 'jump']);
  assert.deepEqual(Object.fromEntries(KINDS.map((k) => [k, PLAN.filter((s) => s.kind === k).length])), count);
});

test('the plan is the row\'s order: open, signals, on/off, on, granularity, jump', () => {
  const pairs = Array.from({ length: 10 }, () => ['on', 'off']).flat();
  const levels = Array.from({ length: 5 }, () => ['sentence', 'paragraph']).flat();
  assert.deepEqual(PLAN.map((s) => s.untimed ? `untimed ${s.untimed}` : s.level ?? s.j ?? s.kind),
    ['open', 'untimed signals', ...pairs, 'untimed on', ...levels, ...Array.from({ length: 20 }, (_, i) => i + 1)]);
});

test('the jump places: round(((7j) mod 20) / 19 of the scrollable height), each twentieth once, ending at the top', () => {
  const tops = Array.from({ length: 20 }, (_, i) => rule.jumpTop(i + 1, 2668, 768));
  assert.deepEqual(tops, [700, 1400, 100, 800, 1500, 200, 900, 1600, 300, 1000, 1700, 400, 1100, 1800, 500, 1200, 1900, 600, 1300, 0]);
  assert.equal(rule.jumpTop(1, 1000, 768), 85); // 232 * 7 / 19 = 85.47
  assert.equal(rule.jumpTop(3, 1000, 768), 12); // 232 / 19 = 12.2
});

test('figure of a load: open its one time, 10 values the largest, 20 the second largest, the first action counts', () => {
  assert.equal(rule.loadFigure([4321]), 4321);
  assert.equal(rule.loadFigure([99, 1, 2, 3, 4, 5, 6, 7, 8, 9]), 99);
  assert.equal(rule.loadFigure([50, 99, ...Array(18).fill(1)]), 50);
});

test('figure of a kind is the median of the five loads, not their mean or worst', () => {
  const loads = [10, 190, 30, 20, 180].map((on) => load({ on }));
  const { on } = rule.readRun(loads, slow()).kinds;
  assert.deepEqual([on.figure_ms, on.load_figures_ms, on.state], [30, [10, 190, 30, 20, 180], 'within']);
});

for (const kind of ['open', 'on', 'off', 'granularity', 'jump']) test(`${kind}: every state is reachable; equal to the limit is within`, () => {
  const state = (n) => read({ [kind]: n }).kinds[kind];
  assert.deepEqual([0, 1, 2, 3, 5].map((n) => state(n).state), ['within', 'within', 'unstable', 'over', 'over']);
  assert.equal(state(0).figure_ms, LIMITS[kind]);
  assert.equal(state(2).loads_over, 2);
});

test('readings in the row\'s order', () => {
  assert.equal(read().reading, 'within the limits');
  assert.equal(read({ on: 1, jump: 1 }).reading, 'within the limits');
  assert.equal(read({ off: 2, jump: 2 }).reading, 'cannot tell: the loads differ too much: off, jump');
  assert.equal(read({ open: 3, jump: 5 }).reading, 'over the limit: open, jump');
  assert.equal(read({ on: 3, off: 2 }).reading, 'over the limit: on; unstable: off');
});

for (const kind of ['on', 'off', 'granularity', 'jump']) test(`one control ${kind} under 300 ms comes before every other reading`, () => {
  const control = slow();
  control.times[kind][3] = 299.9;
  for (const over of [{}, { open: 5 }, { on: 2 }]) {
    const r = read(over, control);
    assert.equal(r.reading, 'cannot tell: the bench does not see a slow frame');
    assert.equal(r.kinds.open.state, over.open ? 'over' : 'within'); // states are still reported
  }
  control.times[kind][3] = 300;
  assert.equal(read({}, control).reading, 'within the limits');
});

test('the control\'s open has no control, and its slow times stay out of the figures', () => {
  const r = read({}, { ...slow(), times: { ...slow().times, open: [1] } });
  assert.equal(r.reading, 'within the limits');
  assert.equal(r.kinds.on.load_figures_ms.length, 5);
});

test('a void load is not read: a fault, a missing or unmeasured action, a missing load, in a main or the control load', () => {
  const broken = [{ ...load(), faults: ['off: 3 elements still show .signal'] }, load({ jump: Array(19).fill(40) }),
    load({ on: [...Array(9).fill(40), NaN] }), undefined];
  for (const bad of broken) {
    assert.ok(rule.voidReasons(bad).length > 0);
    assert.deepEqual(rule.readRun([...five().slice(1), bad], slow()).reading, null);
    assert.deepEqual(rule.readRun(five(), bad).reading, null);
  }
  assert.equal(rule.readRun(five().slice(1), slow()).reading, null);
  assert.deepEqual(rule.voidReasons(load()), []);
});

async function mounted() {
  const { markdown } = syntheticMarkdown(1500);
  const root = document.body.appendChild(document.createElement('div'));
  const { view, destroy } = await createEditor({ root, markdown });
  view.dispatch(view.state.tr);
  const signals = rule.madeUpSignals(view.state.doc);
  view.updateState(view.state.reconfigure({ plugins: [...view.state.plugins, signalDecorationsPlugin(() => [], { initiallyOn: false })] }));
  const set = (patch) => updateSignalOverlay(patch)(view.state, view.dispatch);
  set({ on: false, granularity: 'paragraph', signals });
  return { markdown, root, view, signals, set, done: async () => { await destroy(); root.remove(); } };
}

test('made-up signals: every third top-level block, alternately paragraph and sentence, as fp03-profile.js', async () => {
  const m = await mounted();
  try {
    const third = [];
    m.view.state.doc.forEach((n, _p, i) => { if (i % 3 === 0) third.push(n.attrs.id); });
    assert.deepEqual(m.signals.map((s) => s.node_id), third);
    assert.deepEqual(m.signals.slice(0, 2), [
      { node_id: third[0], kind: 'm0', confidence: 0, layer: 'provisional', level: 'paragraph' },
      { node_id: third[1], kind: 'm1', confidence: 0.1, layer: 'confirmed', level: 'sentence' }]);
  } finally { await m.done(); }
});

test('open: fails on a missing block and on a block without an id', async () => {
  const m = await mounted();
  try {
    const blocks = rule.blockCount(m.markdown);
    const { doc } = m.view.state;
    assert.equal(rule.openFault(doc, blocks), null);
    assert.match(rule.openFault(doc, blocks + 1), /blocks/);
    const first = doc.child(0);
    const bare = first.type.create({ ...first.attrs, id: null }, first.content);
    assert.match(rule.openFault(doc.copy(doc.content.replaceChild(0, bare)), blocks), /without an id/);
  } finally { await m.done(); }
});

test('off, on and granularity: each check passes on the true state and fails on planted wrong ones', async () => {
  const m = await mounted();
  const shown = (level) => rule.shownFault(m.view.dom, m.signals, m.view.state.doc, level);
  try {
    assert.equal(rule.offFault(m.root), null);
    assert.ok(shown('paragraph')); // off is not on
    for (const level of ['paragraph', 'sentence']) {
      m.set({ on: true, granularity: level });
      assert.equal(shown(level), null);
      assert.ok(shown(level === 'paragraph' ? 'sentence' : 'paragraph')); // the other level's blocks
      assert.ok(rule.offFault(m.root));
    }
    m.set({ on: true, granularity: 'paragraph' });
    const [a] = m.view.dom.querySelectorAll('.signal');
    const plain = m.view.dom.children[1];
    const plant = (label, put, undo) => { put(); assert.ok(shown('paragraph'), label); undo(); assert.equal(shown('paragraph'), null, label); };
    plant('wrong level attribute', () => { a.dataset.signalLevel = 'sentence'; }, () => { a.dataset.signalLevel = 'paragraph'; });
    plant('one block lost', () => a.classList.remove('signal'), () => a.classList.add('signal'));
    plant('one block too many', () => { plain.classList.add('signal'); plain.dataset.signalLevel = 'paragraph'; },
      () => { plain.classList.remove('signal'); delete plain.dataset.signalLevel; });
    plant('a mark inside a block', () => { plain.append(Object.assign(document.createElement('i'), { className: 'signal' })); },
      () => plain.lastChild.remove());
  } finally { await m.done(); }
});

test('jump: within 2 px of the place', () => {
  for (const at of [998, 1000, 1002]) assert.equal(rule.jumpFault(at, 1000), null);
  for (const at of [997.9, 1002.1, 0]) assert.ok(rule.jumpFault(at, 1000));
});
