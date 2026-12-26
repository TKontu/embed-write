// IN-01 (demo): hover or selection inside a move mark shows signal, value, confidence, layer and a
// Method link to the genre definition; no mark shows "No signal here".
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { setupDom } from './dom.js';

setupDom();
const { createEditor } = await import('../src/index.js');
const { moveOverlayPlugin } = await import('../demo/overlay.js');
const { inspectSignal, inspectorPlugin, mountInspector, renderInspector, renderMethodTexts, signalAttrs } =
  await import('../src/inspector.js');
const { Plugin, TextSelection } = await import('@milkdown/prose/state');

const dir = fileURLToPath(new URL('../../examples/demo/', import.meta.url));
const name = 'synthetic-sample-1.md';
const source = readFileSync(join(dir, name), 'utf8');
const moves = JSON.parse(readFileSync(join(dir, name.replace(/\.md$/, '.moves.json')), 'utf8'));
const genre = JSON.parse(readFileSync(join(dir, 'genre.json'), 'utf8'));
const contextDef = genre.moves.find((m) => m.id === 'context').definition;

const overlayAttrs = (kind) => ({
  'data-signal-kind': kind, 'data-signal-layer': 'provisional', 'data-signal-confidence': '1',
  'data-signal-strength': 'strong', 'data-signal-overlay': 'moves', 'data-signal-level': 'paragraph',
  'data-move': kind,
});

test('(a) inspectSignal on overlay attrs for context', () => {
  assert.deepEqual(inspectSignal(overlayAttrs('context'), genre), {
    signal: 'Move', value: 'Context', confidence: '1', layer: 'provisional',
    methodId: 'context', methodText: contextDef,
  });
});

test('(b) unknown move id does not throw', () => {
  const info = inspectSignal(overlayAttrs('nosuch'), genre);
  assert.equal(info.value, 'nosuch');
  assert.equal(info.methodText, 'No method text for this signal');
  assert.equal(inspectSignal(null, genre), null);
  assert.equal(inspectSignal({}, genre), null);
  assert.doesNotThrow(() => inspectSignal(overlayAttrs('context'), null));
});

test('(c) renderInspector shows the four fields and a link to a method anchor', () => {
  const el = renderInspector(document, inspectSignal(overlayAttrs('context'), genre));
  assert.equal(el.tagName, 'ASIDE');
  assert.equal(el.getAttribute('aria-live'), 'polite');
  const field = (k) => el.querySelector(`dd[data-field="${k}"]`).textContent;
  assert.equal(field('signal'), 'Move');
  assert.equal(field('value'), 'Context');
  assert.equal(field('confidence'), '1');
  assert.equal(field('layer'), 'provisional');
  assert.doesNotMatch(el.textContent, /\bcorrect\b/i);
  assert.match(el.textContent, /Pattern fit, not a verdict/);
  const href = el.querySelector('a').getAttribute('href');
  const methods = renderMethodTexts(document, genre);
  const anchor = methods.querySelector(href);
  assert.ok(anchor, `no anchor for ${href}`);
  assert.equal(anchor.nextElementSibling.textContent, contextDef);
  assert.equal(methods.querySelectorAll('dt[id^="method-"]').length, genre.moves.length);
});

test('(d) null renders "No signal here"', () => {
  const el = renderInspector(document, null);
  assert.equal(el.textContent, 'No signal here');
  assert.equal(el.querySelector('a'), null);
});

test('(e) demo wiring: mouseover on a decorated block and selection update the panel', async () => {
  const root = document.body.appendChild(document.createElement('div'));
  const mount = document.body.appendChild(document.createElement('div'));
  const editor = await createEditor({ root, markdown: source });
  try {
    const view = editor.view;
    const inspector = mountInspector(view.dom, mount, () => genre);
    view.updateState(view.state.reconfigure({ plugins: [...view.state.plugins,
      moveOverlayPlugin(() => moves, () => genre), inspectorPlugin(Plugin, () => inspector)] }));
    view.dispatch(view.state.tr.setMeta('demo:loaded', true));
    const block = root.querySelector('[data-signal-kind]');
    assert.ok(block);
    assert.deepEqual(inspectSignal(signalAttrs(block), genre)?.layer, 'provisional');
    const target = block.firstChild && block.firstChild.nodeType === 1 ? block.firstChild : block;
    target.dispatchEvent(new window.MouseEvent('mouseover', { bubbles: true }));
    const kind = block.getAttribute('data-signal-kind');
    const expected = genre.moves.find((m) => m.id === kind).name;
    assert.equal(mount.querySelector('dd[data-field="value"]').textContent, expected);
    assert.equal(mount.querySelector('a').getAttribute('href'), `#method-${kind}`);

    view.dom.dispatchEvent(new window.MouseEvent('mouseleave'));
    // Selection inside the first decorated block shows it too.
    let pos = 0; let i = 0;
    for (; i < view.state.doc.childCount; i += 1) {
      const dom = view.nodeDOM(pos);
      if (dom && dom.nodeType === 1 && dom.closest('[data-signal-kind]')) break;
      pos += view.state.doc.child(i).nodeSize;
    }
    view.dispatch(view.state.tr.setSelection(TextSelection.near(view.state.doc.resolve(pos + 1))));
    assert.ok(mount.querySelector('dd[data-field="signal"]'), mount.textContent);
    inspector.destroy();
  } finally {
    await editor.destroy();
    root.remove();
    mount.remove();
  }
});

/** A view whose selection starts in the element `find` returns at the time of the lookup. */
const viewAt = (find) => ({ domAtPos: () => ({ node: find(), offset: 0 }), state: { selection: { from: 1 } } });

/** IN-08: the panel after selecting (IN-10) and pointing at one mark of the given level (null: no level attribute), with onCorrect given unless `correct` is false. */
function pointedAt(level, correct = true) {
  const dom = document.createElement('div');
  const mount = document.createElement('div');
  const mark = dom.appendChild(document.createElement('p'));
  for (const [k, v] of Object.entries(overlayAttrs('context'))) mark.setAttribute(k, v);
  if (level === null) mark.removeAttribute('data-signal-level');
  else mark.setAttribute('data-signal-level', level);
  const calls = [];
  const inspector = mountInspector(dom, mount, () => genre, undefined, undefined, undefined,
    correct ? (el, id) => calls.push([el, id]) : undefined);
  inspector.update(viewAt(() => mark));
  mark.dispatchEvent(new window.MouseEvent('mouseover', { bubbles: true }));
  return { mark, calls, panel: mount.querySelector('.inspector') };
}

const facts = (panel) => ['signal', 'value', 'confidence', 'layer'].map((k) => panel.querySelector(`dd[data-field="${k}"]`)?.textContent);

test('IN-08 (6) a sentence-level or section-level mark shows its facts without a correction control', () => {
  const controls = {};
  for (const level of ['sentence', 'section']) {
    const { panel } = pointedAt(level);
    assert.deepEqual(facts(panel), ['Move', 'Context', '1', 'provisional'], level);
    assert.equal(panel.querySelector('a').getAttribute('href'), '#method-context', level);
    controls[level] = panel.querySelectorAll('.inspector-correct, .inspector-correct-save').length;
  }
  // Both levels in one comparison, so that a failure shows each.
  assert.deepEqual(controls, { sentence: 0, section: 0 });
});

test('IN-08 (7) guard: a paragraph-level mark, or one without a level, shows the control and Save names the mark', () => {
  for (const level of ['paragraph', null]) {
    const { panel, mark, calls } = pointedAt(level);
    assert.deepEqual(facts(panel), ['Move', 'Context', '1', 'provisional'], String(level));
    const select = panel.querySelector('.inspector-correct .inspector-correct-select');
    assert.ok(select, `no control for level ${level}`);
    assert.equal(select.value, 'context');
    select.value = 'finding';
    panel.querySelector('.inspector-correct-save').click();
    assert.equal(calls.length, 1);
    assert.equal(calls[0][0], mark);
    assert.equal(calls[0][1], 'finding');
  }
});

test('IN-09 (5) a sentence-level or section-level mark says where labels are corrected, after the Method link', () => {
  const seen = {};
  for (const level of ['sentence', 'section']) {
    const { panel } = pointedAt(level);
    const hints = [...panel.querySelectorAll('.inspector-correct-hint')];
    seen[level] = {
      hints: hints.map((p) => [p.tagName, p.textContent]),
      afterMethod: hints.length > 0 && panel.querySelector(':scope > a').nextElementSibling === hints[0],
      controls: panel.querySelectorAll('.inspector-correct, .inspector-correct-save').length,
    };
  }
  const want = { hints: [['P', 'Labels are corrected at the paragraph level.']], afterMethod: true, controls: 0 };
  // Both levels in one comparison, so that a failure shows each.
  assert.deepEqual(seen, { sentence: want, section: want });
});

test('IN-09 (6) guard: no hint beside the control, and neither without onCorrect', () => {
  const count = (panel) => ['.inspector-correct', '.inspector-correct-hint'].map((s) => panel.querySelectorAll(s).length);
  for (const level of ['paragraph', null]) assert.deepEqual(count(pointedAt(level).panel), [1, 0], String(level));
  for (const level of ['paragraph', null, 'sentence', 'section']) {
    const { panel } = pointedAt(level, false);
    assert.deepEqual(facts(panel), ['Move', 'Context', '1', 'provisional'], String(level));
    assert.deepEqual(count(panel), [0, 0], String(level));
  }
});

// IN-10: the control stands on the selected passage only; one only pointed at says to click it first.
const CLICK_FIRST = 'Click the passage to correct its label.';
const PARAGRAPH_ONLY = 'Labels are corrected at the paragraph level.';

/** Marks of the given [kind, level] pairs in one editor element, with the recorded calls of onCorrect. */
function marksOf(pairs, correct = true) {
  const dom = document.createElement('div');
  const mount = document.createElement('div');
  for (const [kind, level] of pairs) {
    const mark = dom.appendChild(document.createElement('p'));
    for (const [k, v] of Object.entries(overlayAttrs(kind))) mark.setAttribute(k, v);
    if (level === null) mark.removeAttribute('data-signal-level');
    else mark.setAttribute('data-signal-level', level);
  }
  const calls = [];
  const inspector = mountInspector(dom, mount, () => genre, undefined, undefined, undefined,
    correct ? (el, id) => calls.push([el, id]) : undefined);
  return { dom, mount, calls, inspector, select: (i) => inspector.update(viewAt(() => dom.children[i])) };
}

const point = (el) => el.dispatchEvent(new window.MouseEvent('mouseover', { bubbles: true }));
const leave = (dom) => dom.dispatchEvent(new window.MouseEvent('mouseleave'));
/** What stands in the control's place: the lines, the number of controls, the label chosen, whether it follows the link. */
const offered = (mount) => {
  const things = [...mount.querySelectorAll('.inspector-correct-hint, .inspector-correct')];
  return {
    value: mount.querySelector('dd[data-field="value"]')?.textContent ?? null,
    lines: things.filter((el) => el.matches('p.inspector-correct-hint')).map((el) => el.textContent),
    controls: things.filter((el) => el.matches('.inspector-correct')).length,
    chosen: mount.querySelector('.inspector-correct-select')?.value ?? null,
    afterMethod: things.length > 0 && mount.querySelector('.inspector > a')?.nextElementSibling === things[0],
  };
};
const line = (value, text = CLICK_FIRST) => ({ value, lines: [text], controls: 0, chosen: null, afterMethod: true });
const control = (value, chosen) => ({ value, lines: [], controls: 1, chosen, afterMethod: true });
const save = (mount, label) => {
  mount.querySelector('.inspector-correct-select').value = label;
  mount.querySelector('.inspector-correct-save').click();
};

test('IN-10 (1) a paragraph-level mark only pointed at says to click it first and has no control', () => {
  const seen = {};
  for (const level of ['paragraph', null]) {
    const { dom, mount, select } = marksOf([['context', level], ['method', level]]);
    select(0);
    point(dom.children[1]);
    seen[String(level)] = offered(mount);
  }
  assert.deepEqual(seen, { paragraph: line('Method'), null: line('Method') });
});

test('IN-10 (2) guard: after the mouseleave the selected mark has its control and Save names it', () => {
  const { dom, mount, calls, select } = marksOf([['context', 'paragraph'], ['method', 'paragraph']]);
  select(0);
  point(dom.children[1]);
  leave(dom);
  assert.deepEqual(offered(mount), control('Context', 'context'));
  save(mount, 'finding');
  assert.equal(calls.length, 1);
  assert.equal(calls[0][0], dom.children[0]);
  assert.equal(calls[0][1], 'finding');
});

test('IN-10 (3) guard: pointing at the selected mark itself shows its control', () => {
  const { dom, mount, select } = marksOf([['context', 'paragraph'], ['method', 'paragraph']]);
  select(1);
  point(dom.children[1]);
  assert.deepEqual(offered(mount), control('Method', 'method'));
});

test('IN-10 (4) before any update a paragraph-level mark says to click it first', () => {
  const { dom, mount } = marksOf([['context', 'paragraph']]);
  point(dom.children[0]);
  assert.deepEqual(offered(mount), line('Context'));
});

/** The second mark selected, then its element replaced by an equal new one without an update. */
function redrawn() {
  const all = marksOf([['context', 'paragraph'], ['method', 'paragraph']]);
  all.select(1);
  const old = all.dom.children[1];
  const fresh = old.cloneNode(true);
  old.replaceWith(fresh);
  return { ...all, old, fresh };
}

test('IN-10 (5) guard: pointing at the redrawn element of the selected mark shows the control and Save names it', () => {
  const { mount, calls, fresh } = redrawn();
  point(fresh);
  assert.deepEqual(offered(mount), control('Method', 'method'));
  save(mount, 'finding');
  assert.equal(calls.length, 1);
  assert.equal(calls[0][0], fresh);
});

test('IN-10 (5b) a mouseleave after a redraw falls back to the new element, not the old one', () => {
  const { dom, mount, calls, old, fresh } = redrawn();
  leave(dom);
  assert.deepEqual(offered(mount), control('Method', 'method'));
  save(mount, 'finding');
  assert.equal(calls.length, 1);
  assert.notEqual(calls[0][0], old, 'Save names the element the editor has taken away');
  assert.equal(calls[0][0], fresh);
});

test('IN-10 (5c) a selection from one mark into the next counts as selecting the first', async () => {
  const root = document.body.appendChild(document.createElement('div'));
  const mount = document.body.appendChild(document.createElement('div'));
  const editor = await createEditor({ root, markdown: 'Cranes lift crates at dawn.\n\nEach crate was weighed twice.\n' });
  try {
    const { view } = editor;
    const calls = [];
    const inspector = mountInspector(view.dom, mount, () => genre, undefined, undefined, undefined, (el, id) => calls.push([el, id]));
    const two = [{ block: 0, move: 'context' }, { block: 1, move: 'method' }];
    view.updateState(view.state.reconfigure({ plugins: [...view.state.plugins,
      moveOverlayPlugin(() => two, () => genre), inspectorPlugin(Plugin, () => inspector)] }));
    view.dispatch(view.state.tr.setMeta('demo:loaded', true));
    const second = view.state.doc.child(0).nodeSize;
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, 3, second + 4)));
    const [a, b] = root.querySelectorAll('[data-signal-kind]');
    const seen = {};
    point(b);
    seen.pointed = offered(mount);
    leave(view.dom);
    seen.left = offered(mount);
    assert.deepEqual(seen, { pointed: line('Method'), left: control('Context', 'context') });
    save(mount, 'finding');
    assert.equal(calls.length, 1);
    assert.equal(calls[0][0], a);
    inspector.destroy();
  } finally {
    await editor.destroy();
    root.remove();
    mount.remove();
  }
});

test('IN-10 (6) guard: other levels keep their own line, selected or not, and without onCorrect nothing is offered', () => {
  for (const level of ['sentence', 'section']) {
    const { dom, mount, select } = marksOf([['context', 'paragraph'], ['method', level]]);
    select(0);
    point(dom.children[1]);
    assert.deepEqual(offered(mount), line('Method', PARAGRAPH_ONLY), `${level}, not selected`);
    select(1);
    assert.deepEqual(offered(mount), line('Method', PARAGRAPH_ONLY), `${level}, selected`);
    point(dom.children[1]);
    assert.deepEqual(offered(mount), line('Method', PARAGRAPH_ONLY), `${level}, selected and pointed at`);
  }
  const none = { value: 'Method', lines: [], controls: 0, chosen: null, afterMethod: false };
  for (const level of ['paragraph', null, 'sentence', 'section']) {
    const { dom, mount, select } = marksOf([['context', 'paragraph'], ['method', level]], false);
    point(dom.children[1]);
    assert.deepEqual(offered(mount), none, `${level}, before any update`);
    select(0);
    point(dom.children[1]);
    assert.deepEqual(offered(mount), none, `${level}, not selected`);
    select(1);
    assert.deepEqual(offered(mount), none, `${level}, selected`);
  }
});

// R313/A832 (IN-01, RE-10, D-197, I8): Non-move signal inspection (redundancy, support, register).
test('inspectSignal inspects non-move marks (redundancy -> Repetition, support -> Support, register -> Register fit)', () => {
  const red = inspectSignal({
    'data-signal-kind': 'redundancy',
    'data-signal-overlay': 'redundancy',
    'data-signal-confidence': '0.92',
    'data-signal-layer': 'provisional',
    'data-signal-level': 'paragraph',
  }, genre);
  assert.ok(red, 'redundancy mark must not return null');
  assert.equal(red.signal, 'Repetition');
  assert.equal(red.value, 'Repeated passage');
  assert.equal(red.confidence, '0.92');
  assert.equal(red.layer, 'provisional');
  assert.equal(red.methodId, 'redundancy');
  assert.ok(red.methodText.length > 0);

  const sup = inspectSignal({
    'data-signal-kind': 'support',
    'data-signal-overlay': 'support',
    'data-signal-confidence': '0.74',
    'data-signal-layer': 'provisional',
    'data-signal-fit': 'unsupported',
  }, genre);
  assert.ok(sup, 'support mark must not return null');
  assert.equal(sup.signal, 'Support');
  assert.equal(sup.value, 'Unsupported');
  assert.equal(sup.confidence, '0.74');
  assert.equal(sup.layer, 'provisional');
  assert.equal(sup.methodId, 'support');

  const reg = inspectSignal({
    'data-signal-kind': 'lexical_shift',
    'data-signal-overlay': 'register',
    'data-signal-confidence': '0.81',
    'data-signal-layer': 'confirmed',
  }, genre);
  assert.ok(reg, 'register mark must not return null');
  assert.equal(reg.signal, 'Register fit');
  assert.equal(reg.value, 'Lexical shift');
  assert.equal(reg.confidence, '0.81');
  assert.equal(reg.layer, 'confirmed');
  assert.equal(reg.methodId, 'register');

  // Unknown non-move overlay still returns null
  assert.equal(inspectSignal({
    'data-signal-kind': 'custom_unknown',
    'data-signal-overlay': 'unknown_overlay',
    'data-signal-confidence': '0.5',
    'data-signal-layer': 'provisional',
  }, genre), null);

  // Strictly non-directive (I8 + D-197): no banned vocabulary in rendered output
  for (const info of [red, sup, reg]) {
    const el = renderInspector(document, info);
    const text = el.textContent ?? '';
    assert.match(text, /Pattern fit, not a verdict/);
    assert.doesNotMatch(text, /\b(quality|score|coherence|correct|filler|fluff|cuttable|trim|keep|cut|delete|remove|rewrite|bloat|verbose|wordy)\b/i);
  }
});

test('mountInspector on non-move marks shows structured non-move signal without move-correction control', () => {
  const dom = document.createElement('div');
  const mount = document.createElement('div');
  const mark = dom.appendChild(document.createElement('p'));
  mark.setAttribute('data-signal-kind', 'redundancy');
  mark.setAttribute('data-signal-overlay', 'redundancy');
  mark.setAttribute('data-signal-confidence', '0.89');
  mark.setAttribute('data-signal-layer', 'provisional');
  mark.setAttribute('data-signal-level', 'paragraph');

  const inspector = mountInspector(dom, mount, () => genre, undefined, undefined, undefined, () => {});
  inspector.update(viewAt(() => mark));
  mark.dispatchEvent(new window.MouseEvent('mouseover', { bubbles: true }));

  assert.equal(mount.querySelector('dd[data-field="signal"]')?.textContent, 'Repetition');
  assert.equal(mount.querySelector('dd[data-field="value"]')?.textContent, 'Repeated passage');
  assert.equal(mount.querySelector('dd[data-field="confidence"]')?.textContent, '0.89');
  assert.equal(mount.querySelector('.inspector-correct'), null, 'non-move signal must not offer move correction dropdown');
  assert.equal(mount.querySelector('.inspector-correct-hint'), null, 'non-move signal must not show move correction hint');
  inspector.destroy();
});
