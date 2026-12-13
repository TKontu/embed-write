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

/** IN-08: the panel after pointing at one mark of the given level (null: no level attribute), with onCorrect given unless `correct` is false. */
function pointedAt(level, correct = true) {
  const dom = document.createElement('div');
  const mount = document.createElement('div');
  const mark = dom.appendChild(document.createElement('p'));
  for (const [k, v] of Object.entries(overlayAttrs('context'))) mark.setAttribute(k, v);
  if (level === null) mark.removeAttribute('data-signal-level');
  else mark.setAttribute('data-signal-level', level);
  const calls = [];
  mountInspector(dom, mount, () => genre, undefined, undefined, undefined,
    correct ? (el, id) => calls.push([el, id]) : undefined);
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
