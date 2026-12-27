// RE-02: viewport-scoped signal decorations (visible nodes + margin, O(visible nodes)).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { performance } from 'node:perf_hooks';
import { setupDom } from './dom.js';

setupDom();
const {
  signalDecorations, signalDecorationsPlugin, signalOverlayKey,
  updateSignalOverlay, setSignals, setSignalOverlay,
  DEFAULT_VIEWPORT_MARGIN, normalizeViewport, setSignalViewport, selectedSignalViewport,
} = await import('../src/index.js');
const { EditorState } = await import('@milkdown/prose/state');
const { schema } = await import('docmodel');

// LLM-built synthetic multi-paragraph document (30 paragraphs).
const makeSyntheticDoc = (count, wordsPerPara = 12) => {
  const paragraphs = [];
  for (let i = 0; i < count; i += 1) {
    const words = Array.from({ length: wordsPerPara }, (_, j) => `w${(i * 7 + j) % 97}`).join(' ');
    paragraphs.push(schema.node('paragraph', { id: `p-${i}` }, [schema.text(`Para ${i} ${words}.`)]));
  }
  return schema.node('doc', null, paragraphs);
};

const collectBlocks = (d) => {
  const out = [];
  d.descendants((node, pos) => {
    if (typeof node.attrs.id === 'string') out.push({ id: node.attrs.id, pos, size: node.nodeSize, end: pos + node.nodeSize });
  });
  return out;
};

const sig = (node_id, over = {}) => ({
  node_id,
  level: 'paragraph',
  kind: 'm0',
  confidence: 0.8,
  layer: 'confirmed',
  ...over,
});

const runCmd = (state, cmd) => {
  let next = state;
  assert.equal(cmd(state, (tr) => { next = state.apply(tr); }), true);
  return next;
};

const pluginDecos = (state) => signalOverlayKey.get(state).props.decorations.call(signalOverlayKey.get(state), state).find();

const doc30 = makeSyntheticDoc(30);
const blocks30 = collectBlocks(doc30);
const signals30 = blocks30.map((b, i) => sig(b.id, {
  kind: `m${i % 5}`,
  confidence: i % 3 === 0 ? 0.3 : 0.85,
  layer: i % 2 === 0 ? 'provisional' : 'confirmed',
}));

test('RE-02 exports DEFAULT_VIEWPORT_MARGIN, normalizeViewport, setSignalViewport, selectedSignalViewport', () => {
  assert.equal(typeof DEFAULT_VIEWPORT_MARGIN, 'number');
  assert.ok(Number.isInteger(DEFAULT_VIEWPORT_MARGIN) && DEFAULT_VIEWPORT_MARGIN >= 0);
  assert.equal(typeof normalizeViewport, 'function');
  assert.equal(typeof setSignalViewport, 'function');
  assert.equal(typeof selectedSignalViewport, 'function');
  assert.equal(selectedSignalViewport(EditorState.create({ doc: doc30 })), undefined);
});

test('normalizeViewport expands by margin and clamps cleanly to [0, doc.content.size]', () => {
  const size = doc30.content.size;
  assert.deepEqual(normalizeViewport(doc30, { from: 100, to: 300, margin: 50 }), { from: 50, to: 350, margin: 50 });
  assert.deepEqual(normalizeViewport(doc30, { from: 10, to: 50, margin: 100 }), { from: 0, to: 150, margin: 100 });
  assert.deepEqual(normalizeViewport(doc30, { from: size - 20, to: size, margin: 100 }), { from: size - 120, to: size, margin: 100 });
  assert.deepEqual(normalizeViewport(doc30, { from: 0, to: 10 }), {
    from: 0,
    to: Math.min(size, 10 + DEFAULT_VIEWPORT_MARGIN),
    margin: DEFAULT_VIEWPORT_MARGIN,
  });
  assert.deepEqual(normalizeViewport(doc30, { from: size + 500, to: size + 900, margin: 0 }), {
    from: size,
    to: size,
    margin: 0,
  });
});

test('invalid viewports throw descriptive errors across all entry points', () => {
  const bads = [
    undefined,
    '0..10',
    123,
    [],
    {},
    { from: -1, to: 10 },
    { from: 0, to: -1 },
    { from: 20, to: 10 },
    { from: 0.5, to: 10 },
    { from: 0, to: 10.5 },
    { from: NaN, to: 10 },
    { from: 0, to: Infinity },
    { from: 0, to: 10, margin: -1 },
    { from: 0, to: 10, margin: 1.5 },
    { from: 0, to: 10, margin: NaN },
    { from: 0, to: 10, margin: '10' },
  ];
  for (const bad of bads) {
    assert.throws(() => normalizeViewport(doc30, /** @type {any} */ (bad)), Error, `normalizeViewport(${JSON.stringify(bad)})`);
    assert.throws(() => setSignalViewport(/** @type {any} */ (bad)), Error, `setSignalViewport(${JSON.stringify(bad)})`);
    if (bad !== undefined) {
      assert.throws(() => signalDecorations(doc30, signals30, { viewport: /** @type {any} */ (bad) }), Error);
      assert.throws(() => updateSignalOverlay({ viewport: /** @type {any} */ (bad) }), Error);
      assert.throws(() => signalDecorationsPlugin(() => [], { initialViewport: /** @type {any} */ (bad) }), Error);
    }
  }
  assert.throws(() => normalizeViewport(doc30, /** @type {any} */ (null)), Error);
});

test('viewport filtering decorates only visible nodes plus margin and preserves attributes (no colours, I3)', () => {
  const b10 = blocks30[10];
  const b14 = blocks30[14];
  const exact = signalDecorations(doc30, signals30, { viewport: { from: b10.pos, to: b14.end, margin: 0 } }).find();
  assert.equal(exact.length, 5);
  assert.deepEqual(exact.map((d) => d.from), blocks30.slice(10, 15).map((b) => b.pos));

  // Verify exact attribute parity with whole-doc mode and no colour/style attributes (I3).
  const full = signalDecorations(doc30, signals30).find();
  const fullByPos = new Map(full.map((d) => [d.from, d.type.attrs]));
  for (const d of exact) {
    assert.deepEqual(d.type.attrs, fullByPos.get(d.from));
    assert.equal('style' in d.type.attrs, false);
  }

  // Margin expands window to include neighboring blocks.
  const margin = blocks30[9].size;
  const withMargin = signalDecorations(doc30, signals30, { viewport: { from: b10.pos, to: b14.end, margin } }).find();
  assert.ok(withMargin.length > exact.length, 'margin should include adjacent blocks');
  assert.ok(withMargin.length < full.length, 'margin should still omit distant blocks');
  assert.ok(withMargin.some((d) => d.from === blocks30[9].pos));
  assert.ok(withMargin.some((d) => d.from === blocks30[15].pos));
  assert.equal(withMargin.some((d) => d.from === blocks30[0].pos), false);
  assert.equal(withMargin.some((d) => d.from === blocks30[29].pos), false);
});

test('viewport omitted or null preserves exact whole-document behavior', () => {
  const base = signalDecorations(doc30, signals30).find();
  const withNull = signalDecorations(doc30, signals30, { viewport: null }).find();
  assert.equal(withNull.length, base.length);
  assert.deepEqual(
    withNull.map((d) => [d.from, d.to, d.type.attrs]),
    base.map((d) => [d.from, d.to, d.type.attrs]),
  );
});

test('setSignalViewport scopes decorations and setSignalViewport(null) restores full doc', () => {
  const b5 = blocks30[5];
  const b8 = blocks30[8];
  let st = EditorState.create({
    doc: doc30,
    plugins: [signalDecorationsPlugin(() => signals30, { initialViewport: { from: b5.pos, to: b8.end, margin: 0 } })],
  });
  assert.deepEqual(selectedSignalViewport(st), { from: b5.pos, to: b8.end, margin: 0 });
  assert.equal(pluginDecos(st).length, 4);

  st = runCmd(st, setSignalViewport({ from: blocks30[20].pos, to: blocks30[22].end, margin: 0 }));
  assert.deepEqual(selectedSignalViewport(st), { from: blocks30[20].pos, to: blocks30[22].end, margin: 0 });
  assert.deepEqual(pluginDecos(st).map((d) => d.from), blocks30.slice(20, 23).map((b) => b.pos));

  st = runCmd(st, setSignalViewport(null));
  assert.equal(selectedSignalViewport(st), null);
  assert.equal(pluginDecos(st).length, 30);

  // Command returns false when plugin is not installed.
  assert.equal(setSignalViewport(null)(EditorState.create({ doc: doc30 })), false);
});

test('O(visible nodes): viewport mode uses nodesBetween, never doc.descendants, and plugin caches signalIndex', () => {
  const bigDoc = makeSyntheticDoc(500);
  const bigBlocks = collectBlocks(bigDoc);
  const bigSignals = bigBlocks.map((b) => sig(b.id));

  let descendantsCalled = 0;
  let nodesBetweenCalled = 0;
  let visitedBlocks = 0;
  const origDescendants = bigDoc.descendants.bind(bigDoc);
  const origNodesBetween = bigDoc.nodesBetween.bind(bigDoc);
  bigDoc.descendants = (...args) => { descendantsCalled += 1; return origDescendants(...args); };
  bigDoc.nodesBetween = (from, to, fn, ...rest) => {
    nodesBetweenCalled += 1;
    return origNodesBetween(from, to, (node, pos, parent, idx) => {
      if (node.attrs && typeof node.attrs.id === 'string') visitedBlocks += 1;
      return fn(node, pos, parent, idx);
    }, ...rest);
  };

  const vp = { from: bigBlocks[250].pos, to: bigBlocks[255].end, margin: 0 };
  const decos = signalDecorations(bigDoc, bigSignals, { viewport: vp }).find();
  assert.equal(descendantsCalled, 0, 'viewport mode must not call doc.descendants');
  assert.equal(nodesBetweenCalled, 1, 'viewport mode must call doc.nodesBetween');
  assert.equal(visitedBlocks, 6, 'must visit only blocks overlapping viewport');
  assert.equal(decos.length, 6);

  // Plugin caches signalIndex so setSignalViewport neither calls getSignals nor rescans signals.
  let getSignalsCalls = 0;
  let signalIndexReads = 0;
  const trackedSignals = new Proxy(bigSignals, {
    get(target, prop, receiver) {
      if (typeof prop === 'string' && /^\d+$/.test(prop)) signalIndexReads += 1;
      return Reflect.get(target, prop, receiver);
    },
  });
  const plugin = signalDecorationsPlugin(() => { getSignalsCalls += 1; return trackedSignals; }, {
    initialViewport: vp,
  });
  let st = EditorState.create({ doc: bigDoc, plugins: [plugin] });
  assert.equal(getSignalsCalls, 1);
  const readsAfterInit = signalIndexReads;
  assert.ok(readsAfterInit >= 500, 'init builds signal index once');

  // Scroll 5 times via setSignalViewport: 0 extra getSignals calls, 0 extra scans of signals array!
  for (let k = 0; k < 5; k += 1) {
    const start = 50 + k * 80;
    st = runCmd(st, setSignalViewport({ from: bigBlocks[start].pos, to: bigBlocks[start + 5].end, margin: 0 }));
    assert.equal(pluginDecos(st).length, 6);
  }
  assert.equal(getSignalsCalls, 1, 'setSignalViewport must not re-call getSignals');
  assert.equal(signalIndexReads, readsAfterInit, 'setSignalViewport must use cached signalIndex without scanning signals');
});

test('doc edits map stored viewport and decorations cleanly through tr.mapping', () => {
  const b10 = blocks30[10];
  const b12 = blocks30[12];
  let calls = 0;
  let st = EditorState.create({
    doc: doc30,
    plugins: [signalDecorationsPlugin(() => { calls += 1; return signals30; }, {
      initialViewport: { from: b10.pos, to: b12.end, margin: 0 },
    })],
  });
  assert.equal(calls, 1);

  // Insert 5 chars before the viewport -> viewport and decorations shift by +5.
  st = st.apply(st.tr.insertText('HELLO', 1));
  assert.equal(calls, 1);
  assert.deepEqual(selectedSignalViewport(st), { from: b10.pos + 5, to: b12.end + 5, margin: 0 });
  assert.deepEqual(pluginDecos(st).map((d) => d.from), [b10.pos + 5, blocks30[11].pos + 5, b12.pos + 5]);

  // Delete a large chunk including the end of the doc -> viewport stays clamped within [0, doc.content.size].
  const next = st.apply(st.tr.delete(blocks30[5].pos, st.doc.content.size));
  const vp = selectedSignalViewport(next);
  assert.ok(vp !== null);
  assert.ok(0 <= vp.from && vp.from <= vp.to && vp.to <= next.doc.content.size);
});

test('updateSignalOverlay applies combined patch with viewport in a single transaction', () => {
  const b2 = blocks30[2];
  const b4 = blocks30[4];
  let st = EditorState.create({
    doc: doc30,
    plugins: [signalDecorationsPlugin(() => [], { initiallyOn: false })],
  });
  const trs = [];
  const custom = blocks30.map((b) => sig(b.id, { overlay: 'register', level: 'sentence' }));
  const ok = updateSignalOverlay({
    on: true,
    overlay: 'register',
    granularity: 'sentence',
    signals: custom,
    viewport: { from: b2.pos, to: b4.end, margin: 0 },
  })(st, (tr) => { trs.push(tr); });
  assert.equal(ok, true);
  assert.equal(trs.length, 1);
  st = st.apply(trs[0]);
  assert.deepEqual(selectedSignalViewport(st), { from: b2.pos, to: b4.end, margin: 0 });
  assert.deepEqual(pluginDecos(st).map((d) => d.from), [b2.pos, blocks30[3].pos, b4.pos]);

  // Changing overlay preserves viewport.
  st = runCmd(st, setSignalOverlay('moves'));
  assert.deepEqual(selectedSignalViewport(st), { from: b2.pos, to: b4.end, margin: 0 });
  assert.equal(pluginDecos(st).length, 0);
});

test('viewport rebuild stays under 16 ms p95 on a synthetic ~100,000-word (~4,000-block) document', () => {
  // 4,000 paragraphs x ~25 words = ~100,000 words (LLM-built synthetic text).
  const bigDoc = makeSyntheticDoc(4000, 24);
  const bigBlocks = collectBlocks(bigDoc);
  const bigSignals = bigBlocks.map((b, i) => sig(b.id, {
    kind: `m${i % 5}`,
    confidence: (i % 10) / 10,
    layer: i % 2 === 0 ? 'provisional' : 'confirmed',
  }));
  let st = EditorState.create({
    doc: bigDoc,
    plugins: [signalDecorationsPlugin(() => [], { initialViewport: { from: 0, to: bigBlocks[40].end } })],
  });
  st = runCmd(st, setSignals(bigSignals));

  // Warm up V8.
  for (let i = 0; i < 10; i += 1) {
    const idx = (i * 300) % 3900;
    st = runCmd(st, setSignalViewport({ from: bigBlocks[idx].pos, to: bigBlocks[idx + 40].end }));
  }

  // Measure 30 scroll rebuilds across top, middle, end.
  const times = [];
  for (let i = 0; i < 30; i += 1) {
    const idx = Math.floor((i / 29) * 3940);
    const t0 = performance.now();
    st = runCmd(st, setSignalViewport({ from: bigBlocks[idx].pos, to: bigBlocks[idx + 40].end }));
    times.push(performance.now() - t0);
    assert.ok(pluginDecos(st).length > 0 && pluginDecos(st).length < 400);
  }
  times.sort((a, b) => a - b);
  const p95 = times[Math.min(times.length - 1, Math.ceil(times.length * 0.95) - 1)];
  assert.ok(p95 < 16, `expected viewport rebuild p95 < 16 ms, got ${p95.toFixed(2)} ms`);
});

test('opts.signalIndex validates Map instance (throws TypeError on non-Map, allows undefined/null)', () => {
  const vp = { from: blocks30[2].pos, to: blocks30[4].end, margin: 0 };
  const badIndices = [{}, [], 'not-a-map', 42, true, new Set()];
  for (const bad of badIndices) {
    assert.throws(
      () => signalDecorations(doc30, signals30, { viewport: vp, signalIndex: /** @type {any} */ (bad) }),
      TypeError,
      `viewport mode should throw TypeError for signalIndex=${JSON.stringify(bad)}`,
    );
    assert.throws(
      () => signalDecorations(doc30, signals30, { signalIndex: /** @type {any} */ (bad) }),
      TypeError,
      `whole-doc mode should throw TypeError for signalIndex=${JSON.stringify(bad)}`,
    );
  }

  // undefined and null omit signalIndex cleanly and fall back to indexing signals.
  const expected = signalDecorations(doc30, signals30, { viewport: vp }).find();
  const withUndef = signalDecorations(doc30, signals30, { viewport: vp, signalIndex: undefined }).find();
  const withNull = signalDecorations(doc30, signals30, { viewport: vp, signalIndex: /** @type {any} */ (null) }).find();
  assert.equal(withUndef.length, expected.length);
  assert.equal(withNull.length, expected.length);

  // Valid Map is accepted and used directly.
  const customIndex = new Map([[blocks30[3].id, [sig(blocks30[3].id, { kind: 'm9' })]]]);
  const withMap = signalDecorations(doc30, [], { viewport: vp, signalIndex: customIndex }).find();
  assert.equal(withMap.length, 1);
  assert.equal(withMap[0].from, blocks30[3].pos);
  assert.equal(withMap[0].type.attrs['data-signal-kind'], 'm9');
});

test('empty doc, zero-width viewport (from === to), and nested block decorations', () => {
  // 1. Empty doc (single empty paragraph without id, plus zero-content empty doc if schema allows)
  const emptyParaDoc = schema.node('doc', null, [schema.node('paragraph')]);
  assert.deepEqual(normalizeViewport(emptyParaDoc, { from: 0, to: 0, margin: 0 }), { from: 0, to: 0, margin: 0 });
  assert.deepEqual(normalizeViewport(emptyParaDoc, { from: 0, to: 0, margin: 100 }), {
    from: 0,
    to: emptyParaDoc.content.size,
    margin: 100,
  });
  assert.equal(signalDecorations(emptyParaDoc, [], { viewport: { from: 0, to: 0, margin: 0 } }).find().length, 0);
  assert.equal(signalDecorations(emptyParaDoc, signals30, { viewport: { from: 0, to: 0, margin: 100 } }).find().length, 0);

  // 2. Zero-width viewport (from === to)
  const b10 = blocks30[10];
  assert.deepEqual(normalizeViewport(doc30, { from: b10.pos, to: b10.pos, margin: 0 }), {
    from: b10.pos,
    to: b10.pos,
    margin: 0,
  });
  // Inside a block at pos + 2 with margin 0: ProseMirror nodesBetween(p, p) visits enclosing nodes
  // covering p; must not throw and must only ever include blocks overlapping that point.
  const zeroInside = signalDecorations(doc30, signals30, { viewport: { from: b10.pos + 2, to: b10.pos + 2, margin: 0 } }).find();
  assert.ok(zeroInside.length <= 1);
  for (const d of zeroInside) {
    assert.equal(d.from, b10.pos);
  }
  // At doc boundaries (0, 0) and (size, size) with margin 0: never throws.
  assert.doesNotThrow(() => signalDecorations(doc30, signals30, { viewport: { from: 0, to: 0, margin: 0 } }));
  assert.doesNotThrow(() => signalDecorations(doc30, signals30, {
    viewport: { from: doc30.content.size, to: doc30.content.size, margin: 0 },
  }));

  // 3. Nested block decorations (blockquote containing paragraphs with ids, surrounded by top-level paragraphs)
  const nestedDoc = schema.node('doc', null, [
    schema.node('paragraph', { id: 'top-before' }, [schema.text('Before nested block.')]),
    schema.node('blockquote', { id: 'bq-outer' }, [
      schema.node('paragraph', { id: 'bq-p1' }, [schema.text('First nested paragraph inside quote.')]),
      schema.node('paragraph', { id: 'bq-p2' }, [schema.text('Second nested paragraph inside quote.')]),
    ]),
    schema.node('paragraph', { id: 'top-after' }, [schema.text('After nested block.')]),
  ]);
  const nestedBlocks = collectBlocks(nestedDoc);
  const byId = new Map(nestedBlocks.map((b) => [b.id, b]));
  const nestedSignals = [
    sig('top-before', { kind: 'm0' }),
    sig('bq-outer', { kind: 'm1' }),
    sig('bq-p1', { kind: 'm2' }),
    sig('bq-p2', { kind: 'm3' }),
    sig('top-after', { kind: 'm4' }),
  ];

  // Viewport covering only the blockquote: decorates outer blockquote AND both inner paragraphs, omits top-before/top-after.
  const bq = byId.get('bq-outer');
  const bqDecos = signalDecorations(nestedDoc, nestedSignals, {
    viewport: { from: bq.pos + 1, to: bq.end - 1, margin: 0 },
  }).find();
  const bqKinds = bqDecos.map((d) => d.type.attrs['data-signal-kind']).sort();
  assert.deepEqual(bqKinds, ['m1', 'm2', 'm3']);

  // Viewport covering only bq-p2: decorates outer blockquote (enclosing) and bq-p2, omits bq-p1, top-before, top-after.
  const p2 = byId.get('bq-p2');
  const p2Decos = signalDecorations(nestedDoc, nestedSignals, {
    viewport: { from: p2.pos + 1, to: p2.end - 1, margin: 0 },
  }).find();
  const p2Kinds = p2Decos.map((d) => d.type.attrs['data-signal-kind']).sort();
  assert.deepEqual(p2Kinds, ['m1', 'm3']);
});
