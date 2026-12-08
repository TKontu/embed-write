// DE-18: a sentence over the threshold on several dimensions draws every one of them, each in its own
// equal horizontal band of the sentence's box (one linear-gradient with hard stops, top to bottom in the
// legend's order, colours the palette's custom properties), and the legend's checkbox adds or removes
// exactly its own band. jsdom does no painting: asserted on the DOM (classes, the style attribute) and the
// stylesheet text. Synthetic text only.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { loadPage } from './theme-page.js';
import { bandsBackground } from '../src/characterisation.js';

const { w, css } = await loadPage('http://127.0.0.1/p/demo-invented?noscroll=1&theme=dark', { bands: true });
const DIMS = ['general_particular', 'attribution_frame', 'prescriptive_descriptive', 'hedged_asserted'];
const S = {
  two: 'Harbour cranes lift crates at dawn over the quay.',
  four: 'Gulls circle the tall masts at noon.',
  three: 'Bakers knead rye dough in the old town.',
  one: 'Boats drift past the sleeping houses slowly.',
};
const tick = () => new Promise((r) => setTimeout(r, 0));
const el = (text) => {
  const els = [...document.querySelectorAll('#editor .ProseMirror .ep-hl')].filter((e) => e.textContent.includes(text));
  return els.length === 1 ? els[0] : null;
};
/** The band colours in order, parsed from the element's style attribute; [] when no gradient. */
const bands = (e) => {
  const m = /background-image:\s*linear-gradient\(to bottom,(.*)\)\s*;?\s*$/.exec(e?.getAttribute('style') ?? '');
  if (!m) return [];
  return [...m[1].matchAll(/var\(--hl-([a-z_]+)\) ([\d.]+)% ([\d.]+)%/g)].map((x) => ({ dim: x[1], from: Number(x[2]), to: Number(x[3]) }));
};
const want = { two: ['general_particular', 'hedged_asserted'], four: DIMS,
  three: ['general_particular', 'prescriptive_descriptive', 'hedged_asserted'] };

test('bandsBackground: equal hard-stop bands, top to bottom, the palette custom properties only', () => {
  assert.equal(bandsBackground(['general_particular', 'hedged_asserted']),
    'linear-gradient(to bottom, var(--hl-general_particular) 0% 50%, var(--hl-hedged_asserted) 50% 100%)');
  const g = bandsBackground(DIMS);
  assert.doesNotMatch(g, /#[0-9a-f]{3,8}\b|rgb/i);
  assert.match(g, /var\(--hl-attribution_frame\) 25% 50%/);
});

for (const k of ['two', 'three', 'four']) {
  test(`a sentence with ${k} dimensions is one element with ${want[k].length} equal bands in the legend's order`, () => {
    const e = el(S[k]);
    assert.ok(e, 'one highlight element');
    const b = bands(e);
    assert.deepEqual(b.map((x) => x.dim), want[k]);
    const n = want[k].length;
    for (const [i, x] of b.entries()) {
      assert.ok(Math.abs(x.from - (100 * i) / n) < 0.01 && Math.abs(x.to - (100 * (i + 1)) / n) < 0.01, `${k} band ${i}`);
    }
    assert.ok(e.classList.contains('ep-bands'));
    for (const d of DIMS) assert.equal(e.classList.contains(`ep-${d}`), want[k].includes(d), d);
  });
}

test('a one-dimension sentence is drawn as before: its class, no gradient, no ep-bands', () => {
  const e = el(S.one);
  assert.ok(e && e.classList.contains('ep-hedged_asserted'));
  assert.equal(e.classList.contains('ep-bands'), false);
  assert.deepEqual(bands(e), []);
  assert.equal(e.getAttribute('style'), null);
});

test('the band rule clears the single fill, so each pixel carries one fill', () => {
  const rules = [...css.matchAll(/([^{}]+)\{([^}]*)\}/g)].map((m) => ({ sel: m[1].trim(), body: m[2] }));
  const at = rules.findIndex((r) => r.sel === '.ep-hl.ep-bands');
  assert.ok(at >= 0, 'an .ep-hl.ep-bands rule');
  assert.match(rules[at].body, /background-color: transparent/);
  const last = Math.max(...DIMS.map((d) => rules.findIndex((r) => r.sel === `.ep-hl.ep-${d}`)));
  assert.ok(at > last, 'after the four fill rules (same specificity, so it wins)');
});

test('unticking a dimension removes only its band; ticking it again restores it', async () => {
  for (const d of DIMS) {
    const box = document.querySelector(`.char-toggle[data-dim="${d}"]`);
    box.checked = false; box.dispatchEvent(new w.Event('change')); await tick();
    for (const k of ['two', 'three', 'four']) {
      const left = want[k].filter((x) => x !== d);
      const e = el(S[k]);
      if (left.length >= 2) assert.deepEqual(bands(e).map((x) => x.dim), left, `${d} off: ${k}`);
      else {
        assert.ok(e && e.classList.contains(`ep-${left[0]}`) && !e.classList.contains('ep-bands'), `${d} off: ${k} single`);
        assert.ok(!e.getAttribute('style'), 'no gradient left (absent or empty style)');
      }
      assert.equal(e.classList.contains(`ep-${d}`), false);
    }
    assert.equal(el(S.one) === null, d === 'hedged_asserted', `${d} off: one`);
    box.checked = true; box.dispatchEvent(new w.Event('change')); await tick();
    for (const k of ['two', 'three', 'four']) assert.deepEqual(bands(el(S[k])).map((x) => x.dim), want[k], `${d} on: ${k}`);
  }
});

test('the legend says a sentence can carry several dimensions, each its own band', () => {
  assert.match(document.querySelector('.char-legend-scores').textContent, /several/i);
});
