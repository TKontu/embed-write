// IA-04: Selection hook — selecting a passage enables "propose rewrite" and shows its signals.
// Non-blocking (IA-03), no document mutation or auto-proposal (UX-03), no combined quality score
// (I8), zero network calls (I9).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import { EditorState, TextSelection } from '@milkdown/prose/state';
import { parseMarkdown, serializeMarkdown, assignIds, idPlugin } from 'docmodel';
import {
  selectionHookKey,
  selectionSnapshot,
  selectionHookPlugin,
  signalDecorationsPlugin,
  setSignals,
} from '../src/index.js';

const MARKDOWN = '# Title\n\nFirst paragraph text.\n\nSecond paragraph text.\n\n   \t  \n';

const baseDoc = () => assignIds(parseMarkdown(MARKDOWN));

const findBlock = (doc, substring) => {
  let found = null;
  doc.descendants((node, pos) => {
    if (!found && node.isTextblock && node.textContent.includes(substring)) {
      found = { id: node.attrs.id, pos, node };
    }
  });
  return found;
};

const hashDoc = (doc) => {
  const payload = JSON.stringify({ json: doc.toJSON(), md: serializeMarkdown(doc) });
  return crypto.createHash('sha256').update(payload).digest('hex');
};

function makeHarness(opts = {}) {
  const events = [];
  const errors = [];
  const doc = opts.doc ?? baseDoc();
  const includeOverlay = opts.includeOverlay !== false;
  const initialSignals = opts.initialSignals ?? [];

  const hookOpts = {
    onSelectionChange: opts.onSelectionChange ?? ((snap) => { events.push(snap); }),
    onError: opts.onError !== undefined ? opts.onError : ((err) => { errors.push(err); }),
    ...(opts.getSignals !== undefined ? { getSignals: opts.getSignals } : {}),
    ...(opts.isReadOnly !== undefined ? { isReadOnly: opts.isReadOnly } : {}),
    ...(opts.isSourceView !== undefined ? { isSourceView: opts.isSourceView } : {}),
  };

  const plugins = [
    idPlugin(),
    ...(includeOverlay ? [signalDecorationsPlugin(() => initialSignals)] : []),
    selectionHookPlugin(hookOpts),
  ];

  let state = EditorState.create({ doc, plugins });

  const apply = (tr) => {
    state = state.apply(tr);
    return state;
  };

  const select = (from, to = from) => apply(
    state.tr.setSelection(TextSelection.create(state.doc, from, to)),
  );

  const runCmd = (command) => {
    let next = null;
    const ok = command(state, (tr) => { next = state.apply(tr); });
    assert.equal(ok, true);
    state = next;
    return state;
  };

  return { get state() { return state; }, events, errors, apply, select, runCmd };
}

test('1. exports and option validation: selectionHookKey, selectionSnapshot, selectionHookPlugin', () => {
  assert.ok(selectionHookKey);
  assert.equal(typeof selectionSnapshot, 'function');
  assert.equal(typeof selectionHookPlugin, 'function');

  for (const bad of [undefined, null, {}, { onSelectionChange: null }, { onSelectionChange: 'fn' }, { onSelectionChange: 42 }]) {
    assert.throws(() => selectionHookPlugin(bad), /onSelectionChange/);
  }
  assert.throws(() => selectionHookPlugin({ onSelectionChange: () => {}, getSignals: 'bad' }), /getSignals/);
  assert.throws(() => selectionHookPlugin({ onSelectionChange: () => {}, isReadOnly: true }), /isReadOnly/);
  assert.throws(() => selectionHookPlugin({ onSelectionChange: () => {}, isSourceView: false }), /isSourceView/);
  assert.throws(() => selectionHookPlugin({ onSelectionChange: () => {}, onError: 123 }), /onError/);
});

test('2. collapsed cursor sets canProposeRewrite false and reports enclosing block nodeIds and signals', () => {
  const doc = baseDoc();
  const first = findBlock(doc, 'First paragraph text.');
  const second = findBlock(doc, 'Second paragraph text.');
  const sig1 = { node_id: first.id, kind: 'claim', confidence: 0.9, layer: 'confirmed' };
  const sig2 = { node_id: second.id, kind: 'evidence', confidence: 0.7, layer: 'provisional' };

  const h = makeHarness({ doc });
  h.runCmd(setSignals([sig1, sig2]));
  h.events.length = 0;

  // Place collapsed cursor inside first paragraph
  const cursorPos = first.pos + 3;
  h.select(cursorPos, cursorPos);

  assert.equal(h.events.length, 1);
  const snap = h.events[0];
  assert.equal(snap.empty, true);
  assert.equal(snap.from, cursorPos);
  assert.equal(snap.to, cursorPos);
  assert.equal(snap.text, '');
  assert.equal(snap.canProposeRewrite, false);
  assert.deepEqual(snap.nodeIds, [first.id]);
  assert.deepEqual(snap.signals, [sig1]);
  assert.equal(Object.isFrozen(snap), true);
  assert.equal(Object.isFrozen(snap.nodeIds), true);
  assert.equal(Object.isFrozen(snap.signals), true);
  assert.equal(h.errors.length, 0);
});

test('3. non-empty passage selection sets canProposeRewrite true, exact bounds/text, and collects signals', () => {
  const doc = baseDoc();
  const first = findBlock(doc, 'First paragraph text.');
  const second = findBlock(doc, 'Second paragraph text.');
  const sig1 = { node_id: first.id, kind: 'claim', confidence: 0.85, layer: 'confirmed' };
  const sig2 = { node_id: second.id, kind: 'background', confidence: 0.6, layer: 'provisional' };

  const h = makeHarness({ doc });
  h.runCmd(setSignals([sig1, sig2]));
  h.events.length = 0;

  // Select "paragraph" inside "First paragraph text."
  const from = first.pos + 1 + 'First '.length;
  const to = from + 'paragraph'.length;
  h.select(from, to);

  assert.equal(h.events.length, 1);
  const snap = h.events[0];
  assert.equal(snap.empty, false);
  assert.equal(snap.from, from);
  assert.equal(snap.to, to);
  assert.equal(snap.text, 'paragraph');
  assert.equal(snap.canProposeRewrite, true);
  assert.deepEqual(snap.nodeIds, [first.id]);
  assert.deepEqual(snap.signals, [sig1]);
  assert.equal(h.errors.length, 0);
});

test('4. multi-paragraph selection collects deduplicated nodeIds and matching signals in source order', () => {
  const doc = baseDoc();
  const first = findBlock(doc, 'First paragraph text.');
  const second = findBlock(doc, 'Second paragraph text.');
  const title = findBlock(doc, 'Title');
  const sigSecond = { node_id: second.id, kind: 'evidence', confidence: 0.8, layer: 'confirmed' };
  const sigTitle = { node_id: title.id, kind: 'heading', confidence: 0.95, layer: 'confirmed' };
  const sigFirstA = { node_id: first.id, kind: 'claim', confidence: 0.9, layer: 'confirmed' };
  const sigFirstB = { node_id: first.id, kind: 'support', confidence: 0.4, layer: 'provisional' };

  const h = makeHarness({ doc });
  h.runCmd(setSignals([sigSecond, sigTitle, sigFirstA, sigFirstB]));
  h.events.length = 0;

  const from = first.pos + 1 + 'First '.length;
  const to = second.pos + 1 + 'Second'.length;
  h.select(from, to);

  assert.equal(h.events.length, 1);
  const snap = h.events[0];
  assert.equal(snap.empty, false);
  assert.equal(snap.canProposeRewrite, true);
  assert.equal(snap.text, 'paragraph text.\nSecond');
  assert.deepEqual(snap.nodeIds, [first.id, second.id]);
  // Preserves source order of signals matching nodeIds, excludes title signal
  assert.deepEqual(snap.signals, [sigSecond, sigFirstA, sigFirstB]);
});

test('5. whitespace-only selection sets canProposeRewrite false', () => {
  const doc = assignIds(parseMarkdown('Hello     world.\n'));
  const para = findBlock(doc, 'Hello');
  const h = makeHarness({ doc });

  // Select only spaces between "Hello" and "world."
  const from = para.pos + 1 + 'Hello'.length;
  const to = from + 5;
  h.select(from, to);

  assert.equal(h.events.length, 1);
  const snap = h.events[0];
  assert.equal(snap.empty, false);
  assert.equal(snap.text, '     ');
  assert.equal(snap.canProposeRewrite, false);
  assert.deepEqual(snap.nodeIds, [para.id]);
});

test('6. read-only and source view force canProposeRewrite false even on non-empty selection', () => {
  const doc = baseDoc();
  const first = findBlock(doc, 'First paragraph text.');
  const from = first.pos + 1;
  const to = from + 'First'.length;

  let readOnly = true;
  let sourceView = false;
  const h = makeHarness({
    doc,
    isReadOnly: () => readOnly,
    isSourceView: () => sourceView,
  });

  h.select(from, to);
  assert.equal(h.events.length, 1);
  assert.equal(h.events[0].empty, false);
  assert.equal(h.events[0].text, 'First');
  assert.equal(h.events[0].canProposeRewrite, false);

  // Flip readOnly off, sourceView on -> still false (no change -> no duplicate event)
  readOnly = false;
  sourceView = true;
  h.apply(h.state.tr.setMeta('toggle-view', true));
  assert.equal(h.events.length, 1);
  assert.equal(selectionSnapshot(h.state, { isReadOnly: () => readOnly, isSourceView: () => sourceView }).canProposeRewrite, false);

  // Flip sourceView off -> transitions to true and emits event
  sourceView = false;
  h.apply(h.state.tr.setMeta('toggle-view', false));
  assert.equal(h.events.length, 2);
  assert.equal(h.events[1].canProposeRewrite, true);
});

test('7. arriving setSignals meta transaction while passage is selected triggers onSelectionChange without mutating doc', () => {
  const doc = baseDoc();
  const beforeHash = hashDoc(doc);
  const first = findBlock(doc, 'First paragraph text.');
  const h = makeHarness({ doc });

  const from = first.pos + 1;
  const to = from + 'First paragraph'.length;
  h.select(from, to);
  assert.equal(h.events.length, 1);
  assert.deepEqual(h.events[0].signals, []);
  assert.equal(h.events[0].canProposeRewrite, true);

  const arrived = [{ node_id: first.id, kind: 'claim', confidence: 0.88, layer: 'confirmed' }];
  h.runCmd(setSignals(arrived));

  assert.equal(h.events.length, 2);
  assert.deepEqual(h.events[1].signals, arrived);
  assert.equal(h.events[1].canProposeRewrite, true);
  assert.equal(h.events[1].from, from);
  assert.equal(h.events[1].to, to);
  assert.equal(hashDoc(h.state.doc), beforeHash);
});

test('8. unrelated no-op meta transactions do NOT fire duplicate onSelectionChange callbacks', () => {
  const doc = baseDoc();
  const first = findBlock(doc, 'First paragraph text.');
  const sig = { node_id: first.id, kind: 'claim', confidence: 0.9, layer: 'confirmed' };
  const h = makeHarness({ doc });
  h.runCmd(setSignals([sig]));
  h.events.length = 0;

  const from = first.pos + 1;
  const to = from + 'First'.length;
  h.select(from, to);
  assert.equal(h.events.length, 1);

  // Dispatch several unrelated no-op meta transactions
  h.apply(h.state.tr.setMeta('unrelated-1', { tick: 1 }));
  h.apply(h.state.tr.setMeta('unrelated-2', { tick: 2 }));
  h.apply(h.state.tr);
  assert.equal(h.events.length, 1);
});

test('9. works gracefully without signalDecorationsPlugin installed and with custom getSignals', () => {
  const doc = baseDoc();
  const first = findBlock(doc, 'First paragraph text.');
  const from = first.pos + 1;
  const to = from + 'First'.length;

  // Without signalDecorationsPlugin and without getSignals
  const hNoOverlay = makeHarness({ doc, includeOverlay: false });
  hNoOverlay.select(from, to);
  assert.equal(hNoOverlay.events.length, 1);
  assert.deepEqual(hNoOverlay.events[0].signals, []);
  assert.equal(hNoOverlay.events[0].canProposeRewrite, true);
  assert.deepEqual(hNoOverlay.events[0].nodeIds, [first.id]);

  // With custom getSignals returning non-array -> gracefully []
  const snapBad = selectionSnapshot(hNoOverlay.state, { getSignals: () => /** @type {any} */ ('not-an-array') });
  assert.deepEqual(snapBad.signals, []);

  // With custom getSignals returning signals including optional from/to offsets
  const blockWide = { node_id: first.id, kind: 'claim', confidence: 0.9, layer: 'confirmed' };
  const overlapping = { node_id: first.id, kind: 'hedge', confidence: 0.7, layer: 'provisional', from: 0, to: 5 };
  const nonOverlapping = { node_id: first.id, kind: 'citation', confidence: 0.8, layer: 'confirmed', from: 15, to: 20 };
  const hCustom = makeHarness({
    doc,
    includeOverlay: false,
    getSignals: () => [blockWide, overlapping, nonOverlapping],
  });
  hCustom.select(from, to);
  assert.equal(hCustom.events.length, 1);
  assert.deepEqual(hCustom.events[0].signals, [blockWide, overlapping]);

  // Collapsed cursor keeps all signals on enclosing block even with offsets
  hCustom.select(from, from);
  assert.equal(hCustom.events.length, 2);
  assert.deepEqual(hCustom.events[1].signals, [blockWide, overlapping, nonOverlapping]);
});

test('10. throwing or rejecting onSelectionChange routes to onError and never blocks dispatch (IA-03)', async () => {
  const doc = baseDoc();
  const first = findBlock(doc, 'First paragraph text.');
  const from = first.pos + 1;
  const to = from + 'First'.length;

  // Synchronous throw
  const syncErrors = [];
  const hSync = makeHarness({
    doc,
    onSelectionChange: () => { throw new Error('sync boom'); },
    onError: (err) => { syncErrors.push(err); },
  });
  assert.doesNotThrow(() => hSync.select(from, to));
  assert.equal(syncErrors.length, 1);
  assert.match(syncErrors[0].message, /sync boom/);
  // Selection still applied normally
  assert.equal(hSync.state.selection.from, from);
  assert.equal(hSync.state.selection.to, to);

  // Async rejection
  const asyncErrors = [];
  const hAsync = makeHarness({
    doc,
    onSelectionChange: () => Promise.reject(new Error('async boom')),
    onError: (err) => { asyncErrors.push(err); },
  });
  assert.doesNotThrow(() => hAsync.select(from, to));
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(asyncErrors.length, 1);
  assert.match(asyncErrors[0].message, /async boom/);

  // Omitted onError swallows safely without throwing
  const hSwallow = makeHarness({
    doc,
    onSelectionChange: () => { throw new Error('swallowed'); },
    onError: undefined,
  });
  assert.doesNotThrow(() => hSwallow.select(from, to));
});

test('11. selectionHookKey.getState(state) exposes current snapshot and document hash is unchanged', () => {
  const doc = baseDoc();
  const beforeHash = hashDoc(doc);
  const first = findBlock(doc, 'First paragraph text.');
  const second = findBlock(doc, 'Second paragraph text.');
  const sig = { node_id: first.id, kind: 'claim', confidence: 0.92, layer: 'confirmed' };

  const h = makeHarness({ doc });
  const initialSnap = selectionHookKey.getState(h.state);
  assert.ok(initialSnap);
  assert.equal(initialSnap.empty, true);
  assert.equal(initialSnap.canProposeRewrite, false);

  h.runCmd(setSignals([sig]));
  const from = first.pos + 1;
  const to = second.pos + 1 + 'Second'.length;
  h.select(from, to);

  const currentSnap = selectionHookKey.getState(h.state);
  assert.deepEqual(currentSnap, h.events[h.events.length - 1]);
  assert.equal(currentSnap.from, from);
  assert.equal(currentSnap.to, to);
  assert.equal(currentSnap.canProposeRewrite, true);
  assert.deepEqual(currentSnap.nodeIds, [first.id, second.id]);
  assert.deepEqual(currentSnap.signals, [sig]);

  // Document JSON and Markdown hash completely unchanged across all selection & signal updates
  assert.equal(hashDoc(h.state.doc), beforeHash);
});
