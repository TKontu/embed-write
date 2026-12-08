// A148-r1 (DE-17 repair): pins what the placement page really draws under a highlighted sentence, so that
// the contrast rule (palette-contrast.test.js) can rely on it. A sentence over the threshold on several
// dimensions is ONE element carrying all its ep-* classes (ProseMirror merges the inline decorations of
// one range), and the four highlight rules are of equal specificity in the order general, attribution,
// prescriptive, hedged, so the last matching one wins: one fill per sentence, never a stack of four.
// DE-18: a sentence with several dimensions also carries `ep-bands` and a hard-stop gradient (one band per
// dimension); the `.ep-hl.ep-bands` rule, after the four, clears the single fill (demo-bands.test.js).
// What jsdom can assert: the DOM (elements and classes) and the stylesheet text (rule selectors and
// order). What it cannot: painting (jsdom does no layout and no compositing), so "only one fill shows"
// follows from the cascade, asserted here on the rule list, not on pixels. Synthetic text only.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { loadPage } from './theme-page.js';

const { css } = await loadPage('http://127.0.0.1/p/demo-invented?noscroll=1&theme=dark', { multi: true });
const DIMS = ['general_particular', 'attribution_frame', 'prescriptive_descriptive', 'hedged_asserted'];

test('a sentence over the threshold on four dimensions is one element with all four classes', () => {
  const els = [...document.querySelectorAll('#editor .ep-hl')].filter((e) => e.textContent.includes('Gulls circle'));
  assert.equal(els.length, 1, 'one element, no nested highlight elements');
  const el = els[0];
  assert.equal(el.textContent, 'Gulls circle the tall masts at noon.');
  for (const d of DIMS) assert.ok(el.classList.contains(`ep-${d}`), d);
  assert.equal(el.querySelector('.ep-hl'), null, 'no highlight nested inside');
  assert.equal(el.parentElement.closest('.ep-hl'), null, 'no highlight around it');
});

test('the highlight fill rules are of equal specificity, ordered general, attribution, prescriptive, hedged', () => {
  const rules = [...css.matchAll(/([^{}]+)\{([^}]*)\}/g)]
    .map((m) => ({ sel: m[1].trim(), body: m[2] }))
    .filter((r) => /\.ep-hl/.test(r.sel) && /background/.test(r.body) && !/char-swatch/.test(r.sel) && r.sel !== '.ep-hl.ep-bands');
  assert.deepEqual(rules.map((r) => r.sel), DIMS.map((d) => `.ep-hl.ep-${d}`),
    'exactly these four selectors (two classes each, specificity 0,2,0), in this order, no other fill rule on .ep-hl (DE-18: besides .ep-hl.ep-bands)');
  for (const [k, r] of rules.entries()) assert.match(r.body, new RegExp(`background-color: var\\(--hl-${DIMS[k]}\\)`));
});
