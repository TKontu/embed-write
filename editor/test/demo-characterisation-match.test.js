// DE-15: resolveCharacterisation places what the builder locates: (a) a repeat as the k-th of n
// occurrences (`occ`, `of`) only when the shown text holds n too; (b) a slice whose inline marks the
// page does not show; (c) a slice across one blank line, highlighted in both blocks, never the gap.
// An old sidecar without `occ`/`of` resolves as before. Synthetic, invented text only.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { setupDom } from './dom.js';

setupDom();
const { parseMarkdown } = await import('docmodel');
const { createEditor } = await import('../src/index.js');
const { resolveCharacterisation, characterisationPlugin } = await import('../src/characterisation.js');

const DIMS = ['general_particular', 'attribution_frame', 'prescriptive_descriptive', 'hedged_asserted'];
const car = (sentences, paragraphs = []) => ({ dimensions: DIMS.map((key) => ({ key, threshold: 0.5 })), sentences, paragraphs });
const lit = [1, -1, -1, -1];
/** The k-th (1-based) occurrence of s in md as a span. */
const nth = (md, s, k = 1) => { let i = -1; for (let j = 0; j < k; j += 1) i = md.indexOf(s, i + 1); assert.ok(i >= 0, s); return { start: i, end: i + s.length }; };
const textOf = (doc, h) => doc.textBetween(h.from, h.to, '|');

test('(a) the k-th of n is placed at the k-th occurrence in the shown text', () => {
  const md = 'Rain falls. Owls hoot.\n\nRain falls. Moles dig.\n';
  const doc = parseMarkdown(md);
  const r = resolveCharacterisation(md, car([{ ...nth(md, 'Rain falls.', 2), occ: 2, of: 2, scores: lit }]), doc);
  assert.equal(r.dropped.highlights, 0);
  assert.equal(r.highlights.length, 1);
  assert.equal(doc.resolve(r.highlights[0].from).index(0), 1, 'second block');
  assert.equal(textOf(doc, r.highlights[0]), 'Rain falls.');
});

test('(a) a repeat is dropped and counted when the shown text holds a different number', () => {
  const md = 'Rain falls. Owls hoot.\n\nRain falls. Moles dig. Rain falls.\n';
  const doc = parseMarkdown(md);
  const r = resolveCharacterisation(md, car([{ ...nth(md, 'Rain falls.', 2), occ: 2, of: 2, scores: lit }]), doc);
  assert.equal(r.highlights.length, 0);
  assert.equal(r.dropped.highlights, 1);
});

test('(b) a slice with inline marks is matched on the shown text, mapped to exact positions', () => {
  const md = 'Intro here.\n\nThe **tide** turns at `dusk`. End.\n';
  const doc = parseMarkdown(md);
  const r = resolveCharacterisation(md, car([{ ...nth(md, 'The **tide** turns at `dusk`.'), scores: lit }]), doc);
  assert.equal(r.dropped.highlights, 0);
  assert.equal(r.highlights.length, 1);
  assert.equal(textOf(doc, r.highlights[0]), 'The tide turns at dusk.');
});

test('(b) an escaped mark shows as itself: a backslash escape keeps the escaped character', () => {
  const md = 'Intro here.\n\nThe *tide* path is C:\\\\x and 2\\*3. End.\n';
  const doc = parseMarkdown(md);
  const r = resolveCharacterisation(md, car([{ ...nth(md, 'The *tide* path is C:\\\\x and 2\\*3.'), scores: lit }]), doc);
  assert.equal(r.dropped.highlights, 0);
  assert.equal(textOf(doc, r.highlights[0]), 'The tide path is C:\\x and 2*3.');
});

test('(c) a slice across one blank line is highlighted in both blocks and not between them', async () => {
  const md = 'Intro here. The tide\n\nturns at dusk. End here.\n';
  const root = document.body.appendChild(document.createElement('div'));
  const ed = await createEditor({ root, markdown: md });
  try {
    const doc = ed.view.state.doc;
    const r = resolveCharacterisation(md, car([{ ...nth(md, 'The tide\n\nturns at dusk.'), scores: lit }],
      [{ ...nth(md, 'The tide\n\nturns at dusk.'), zone: 'frame', source: 'agreed' }]), doc);
    assert.equal(r.dropped.highlights, 0);
    assert.equal(r.highlights.length, 2, 'one range per block');
    assert.deepEqual(r.highlights.map((h) => doc.resolve(h.from).index(0)), [0, 1]);
    assert.deepEqual(r.highlights.map((h) => textOf(doc, h)), ['The tide', 'turns at dusk.']);
    assert.equal(r.bands.length, 1);
    assert.equal(r.bands[0].block, 0, 'the band marks the block where the anchor starts');
    ed.view.updateState(ed.view.state.reconfigure({ plugins: [...ed.view.state.plugins, characterisationPlugin(r.bands, r.highlights)] }));
    const shown = [...root.querySelectorAll('.ep-general_particular')].map((e) => e.textContent);
    assert.deepEqual(shown, ['The tide', 'turns at dusk.']);
    const blocks = [...root.querySelectorAll('.ProseMirror > *')];
    assert.ok(blocks[0].querySelector('.zone-band') && !blocks[1].querySelector('.zone-band'));
  } finally { await ed.destroy(); }
});

test('an old sidecar without occ/of resolves as before: once is placed, a repeat dropped', () => {
  const md = 'Rain falls. Owls hoot.\n\nRain falls. Moles dig.\n';
  const doc = parseMarkdown(md);
  const r = resolveCharacterisation(md, car([{ ...nth(md, 'Owls hoot.'), scores: lit }, { ...nth(md, 'Rain falls.', 2), scores: lit }]), doc);
  assert.equal(r.highlights.length, 1);
  assert.equal(textOf(doc, r.highlights[0]), 'Owls hoot.');
  assert.equal(r.dropped.highlights, 1);
});

// DE-16 (2): one rule on both sides of the occurrence count. The builder (`page_safe`) counts `occ`/`of` in
// the mark-free form of the text, so the page counts and takes the occurrence in that form too, never in the
// raw slice, even when the raw slice occurs in the shown text (here inside a code span).
test('(DE-16) occ/of count the mark-free form: placed at the builder\'s occurrence though the raw slice occurs too', () => {
  const md = 'A `*owl*` q.\n\nB *owl* r.\n\nC owl s.\n';
  const doc = parseMarkdown(md);
  // The builder: "*owl*" of block B is, mark-free, the 2nd of 3 "owl"; the raw "*owl*" is shown once (block A).
  const r = resolveCharacterisation(md, car([{ ...nth(md, '*owl*', 2), occ: 2, of: 3, scores: lit }]), doc);
  assert.equal(r.dropped.highlights, 0);
  assert.equal(r.highlights.length, 1);
  assert.equal(doc.resolve(r.highlights[0].from).index(0), 1, 'block B, the builder\'s occurrence');
  assert.equal(textOf(doc, r.highlights[0]), 'owl');
});

test('(DE-16) a raw slice counted n times but the mark-free form not n times is dropped, never placed by the raw count', () => {
  const md = 'A `*owl*` q.\n\nB *owl* r.\n\nC `*owl*` s.\n';
  const doc = parseMarkdown(md);
  // Raw "*owl*" shown twice (A, C); the builder said 2 of 2 in a mark-free count the shown text does not hold (3).
  const r = resolveCharacterisation(md, car([{ ...nth(md, '*owl*', 2), occ: 2, of: 2, scores: lit }]), doc);
  assert.equal(r.highlights.length, 0, 'not block C');
  assert.equal(r.dropped.highlights, 1);
});

test('(DE-16) an old span without occ/of still tries the raw slice first', () => {
  const md = 'A `*owl*` q.\n\nB plain r.\n';
  const doc = parseMarkdown(md);
  const r = resolveCharacterisation(md, car([{ ...nth(md, '*owl*'), scores: lit }]), doc);
  assert.equal(r.dropped.highlights, 0);
  assert.equal(doc.resolve(r.highlights[0].from).index(0), 0);
  assert.equal(textOf(doc, r.highlights[0]), '*owl*');
});
