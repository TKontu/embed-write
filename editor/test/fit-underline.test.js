// RE-05: a signal may carry a pattern fit, shown as an underline whose shape differs per value and which
// adds no colour (I3). The judging code is in fit-rule.test.js; the browser side is bench/fit-browser.js.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { setupDom } from './dom.js';

setupDom();
const { FITS, setSignals, signalDecorations, signalDecorationsPlugin, signalOverlayKey } = await import('../src/index.js');
const { EditorState } = await import('@milkdown/prose/state');
const { parseMarkdown, assignIds } = await import('docmodel');

const VALUES = ['out-of-place', 'off-register', 'unsupported'];
const doc = assignIds(parseMarkdown('First para.\n\nSecond para.\n'));
const id = doc.child(0).attrs.id;
const sig = (over = {}) => ({ node_id: id, kind: 'claim', confidence: 0.9, layer: 'provisional', ...over });
const attrs = (over) => signalDecorations(doc, [sig(over)]).find()[0].type.attrs;
const BAD = [null, '', 'misplaced', 'OUT-OF-PLACE', 'dashed', 1, true, ['unsupported'], {}];

// --- data ------------------------------------------------------------------------------------------
test('FITS is the frozen list of the three values', () => {
  assert.deepEqual([...FITS], VALUES);
  assert.ok(Object.isFrozen(FITS));
});

test('each value is written as data-signal-fit and changes nothing else on the block', () => {
  const plain = attrs();
  for (const fit of VALUES) assert.deepEqual(attrs({ fit }), { ...plain, 'data-signal-fit': fit });
});

test('an absent or undefined fit gives no attribute and no new class', () => {
  for (const a of [attrs(), attrs({ fit: undefined })]) {
    assert.ok(!('data-signal-fit' in a));
    assert.equal(a.class, 'signal signal-provisional signal-strong');
  }
});

test('any other fit throws in signalDecorations, also on a signal of another overlay or level', () => {
  for (const fit of BAD) {
    assert.throws(() => signalDecorations(doc, [sig({ fit })]), /signal fit must be one of out-of-place, off-register, unsupported/, String(fit));
    assert.throws(() => signalDecorations(doc, [sig({ fit })], { overlay: 'topic' }), /signal fit/);
    assert.throws(() => signalDecorations(doc, [sig({ fit })], { granularity: 'section' }), /signal fit/);
  }
});

test('setSignals refuses a bad fit before any dispatch and stores a good one', () => {
  for (const fit of BAD) assert.throws(() => setSignals([sig({ fit })]), /signal fit/, String(fit));
  let state = EditorState.create({ doc, plugins: [signalDecorationsPlugin(() => [])] });
  assert.ok(setSignals([sig({ fit: 'unsupported' })])(state, (tr) => { state = state.apply(tr); }));
  const [d] = signalOverlayKey.getState(state).decorations.find();
  assert.equal(d.type.attrs['data-signal-fit'], 'unsupported');
});

// --- stylesheet --------------------------------------------------------------------------------------
const code = readFileSync(new URL('../src/signals.css', import.meta.url), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '');
const rules = [...code.matchAll(/([^{}]+)\{([^}]*)\}/g)].map((m) => ({ sel: m[1].trim().split(',').map((s) => s.trim()),
  body: Object.fromEntries(m[2].split(';').map((d) => d.trim()).filter(Boolean).map((d) => d.split(/\s*:\s*/))) }));
const fitRules = rules.filter((r) => r.sel.some((s) => s.includes('data-signal-fit')));
const bodyOf = (sel) => fitRules.filter((r) => r.sel.includes(sel)).map((r) => r.body);

for (const level of ['paragraph', 'sentence']) {
  const base = `.signal[data-signal-level="${level}"]`;
  test(`${level}: a block with a fit gets the stated underline`, () => {
    assert.deepEqual(bodyOf(`${base}[data-signal-fit]`),
      [{ 'text-decoration-line': 'underline', 'text-decoration-thickness': '2px', 'text-underline-offset': '3px' }]);
  });
  test(`${level}: one line style per value`, () => {
    for (const [fit, style] of [['out-of-place', 'wavy'], ['off-register', 'dotted'], ['unsupported', 'dashed']]) {
      assert.deepEqual(bodyOf(`${base}[data-signal-fit="${fit}"]`), [{ 'text-decoration-style': style }], fit);
    }
  });
}

test('the fit rules add no colour, take no space, and cover the paragraph and sentence levels only', () => {
  const allowed = ['text-decoration-line', 'text-decoration-style', 'text-decoration-thickness', 'text-underline-offset'];
  assert.deepEqual([...new Set(fitRules.flatMap((r) => Object.keys(r.body)))].sort(), allowed);
  assert.ok(!/text-decoration-color|text-decoration\s*:/.test(code));
  assert.equal(fitRules.length, 4);
  for (const s of fitRules.flatMap((r) => r.sel)) assert.match(s, /^\.signal\[data-signal-level="(paragraph|sentence)"\]\[data-signal-fit(="[a-z-]+")?\]$/);
});
