// DE-08 (demo page): with a placement sidecar the side panel lists the shown suggestions in
// document order ("machine suggestion k of n", the score, the first 8 words read from the open
// document), choosing an entry selects its sentence and opens its inspector, previous and next step
// through them, the list and the inspector say where the other paragraph is in fixed plain words,
// the inspector still names the suggestion after "show the other paragraph", the limits text is
// repeated above the list, and the move legend, the overlay and granularity controls and the
// provisional-label status line are not shown. The document is never changed.
// Synthetic, invented text and a synthetic sidecar only.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { setupDom } from './dom.js';

const w = setupDom();
const demoDir = fileURLToPath(new URL('../demo/', import.meta.url));
const dataDir = fileURLToPath(new URL('../../examples/demo/', import.meta.url));
const html = readFileSync(join(demoDir, 'index.html'), 'utf8');
document.head.innerHTML = '<style id="legend-css"></style>';
document.body.innerHTML = /<body>([\s\S]*)<\/body>/.exec(html)[1].replace(/<script[\s\S]*?<\/script>/g, '');

// The builder's rule sentence, read from service/demo_placement.py (the sidecar carries it in its limits text).
const py = readFileSync(fileURLToPath(new URL('../../service/demo_placement.py', import.meta.url)), 'utf8');
const RULE = /^RULE = \(([\s\S]*?)\)\n/m.exec(py)[1].match(/'([^']*)'/g).map((s) => s.slice(1, -1)).join('');
const LIMITS = `Each machine suggestion is computed from sentence vectors; no person has judged them, and many will be wrong. ${RULE} A suggestion may be no more than words shared with the other paragraph.`;

const source = [
  '# Invented heading',                                                                                    // block 0
  '',
  'Harbour cranes lift crates at dawn over the quay. Gulls circle the tall masts while old ropes creak and sway in the wind.', // 1
  '',
  'Bakers knead rye dough in the old town. Ovens warm the street long before sunrise.',                  // 2
  '',
  'Lanterns glow along the canal at night. Boats drift past the sleeping houses slowly.',                // 3
  '',
  'Millers grind oats by the river bend. Wheels turn while the water runs cold.',                        // 4
  '',
  '## Second invented heading',                                                                          // 5
  '',
  'Weavers dye wool in copper vats. Looms clatter in the long hall all day.',                            // 6
  '',
].join('\n');
const at = (s) => { const k = source.indexOf(s); assert.ok(k >= 0 && source.indexOf(s, k + 1) < 0, s); return { start: k, end: k + s.length }; };
const item = (score, s, p, o, q) => ({ list: 'N', score, sentence: { paragraph: p, ...at(s) }, other: { paragraph: q, ...at(o) } });
const GULLS = 'Gulls circle the tall masts while old ropes creak and sway in the wind.';
// Sidecar order is by score; document order is A (1), B (2), C (3), D (4), E (6).
const side = {
  schema: 1, row: 'DE-08', list: 'N', report_sha256: 'a'.repeat(64), wording: { label: 'machine suggestion', limits: LIMITS },
  items: [
    item(0.9, 'Looms clatter in the long hall all day.', 4, 'Millers grind oats by the river bend.', 3),        // E -> D, across a heading
    item(0.7, 'Wheels turn while the water runs cold.', 3, 'Harbour cranes lift crates at dawn over the quay.', 0), // D -> A, 2 between above
    item(0.5, 'Boats drift past the sleeping houses slowly.', 2, 'Bakers knead rye dough in the old town.', 1),     // C -> B, directly above
    item(0.41, GULLS, 0, 'Bakers knead rye dough in the old town.', 1),                                            // A -> B, directly below
    item(0.3, 'Ovens warm the street long before sunrise.', 1, 'Millers grind oats by the river bend.', 3),        // B -> D, 1 between below
  ],
};
// Document order of the items above, with the distance text each must show.
const WANT = [
  { sentence: GULLS, score: '0.410', distance: 'the paragraph directly below', other: 2 },
  { sentence: 'Ovens warm the street long before sunrise.', score: '0.300', distance: '1 block between, below', other: 4 },
  { sentence: 'Boats drift past the sleeping houses slowly.', score: '0.500', distance: 'the paragraph directly above', other: 2 },
  { sentence: 'Wheels turn while the water runs cold.', score: '0.700', distance: '2 blocks between, above', other: 1 },
  { sentence: 'Looms clatter in the long hall all day.', score: '0.900', distance: 'in another section, above', other: 4 },
];

const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
globalThis.fetch = async (url, init) => {
  const u = String(url);
  if (init?.method === 'PUT') return json({ saved: 'report.md', bytes: 1 });
  if (u === '/api/legend') return json(JSON.parse(readFileSync(join(dataDir, 'legend.json'), 'utf8')));
  if (u === '/api/genre') return json(JSON.parse(readFileSync(join(dataDir, 'genre.json'), 'utf8')));
  if (u === '/api/samples') return json({ mode: 'report', samples: ['report.md'] });
  if (u === '/api/sample/report.md') return new Response(source);
  if (u === '/api/placement/report.md') return json(side);
  if (u === '/api/corrections/report.md') return json([]);
  return json({ error: 'not found' }, 404);
};

const { demoState } = await import('../demo/app.js');
for (let i = 0; i < 300 && !(demoState.editor && document.querySelector('.placement-entry')); i += 1) {
  await new Promise((r) => setTimeout(r, 10));
}
const tick = () => new Promise((r) => setTimeout(r, 0));
const view = () => demoState.editor.view;
const docAtLoad = view().state.doc.toJSON();
const entries = () => [...document.querySelectorAll('.placement-list .placement-entry')];
const inspector = () => document.querySelector('.placement-inspector');
const words = (s) => s.split(/\s+/).filter(Boolean);
const visible = (el) => { for (let e = el; e; e = e.parentElement) if (e.hidden) return false; return true; };

test('one list entry per item, in document order, numbered, with the score, at most 8 words and the distance', () => {
  const list = entries();
  assert.equal(list.length, side.items.length);
  list.forEach((el, k) => {
    assert.equal(el.querySelector('.entry-label').textContent, `machine suggestion ${k + 1} of ${list.length}`);
    assert.equal(el.querySelector('.entry-score').textContent, `score ${WANT[k].score}`);
    const got = el.querySelector('.entry-words').textContent.replace(/…$/, '');
    assert.ok(words(got).length <= 8);
    assert.deepEqual(words(got), words(WANT[k].sentence).slice(0, 8));
    assert.equal(el.querySelector('.entry-distance').textContent, WANT[k].distance);
  });
  assert.match(list[0].querySelector('.entry-words').textContent, /…$/, 'a sentence longer than 8 words is cut');
});

test('the first words come from the open document, not from the sidecar', () => {
  assert.ok(!JSON.stringify(side).includes('Gulls circle'), 'the sidecar holds no text');
});

// DE-10: a choice leaves a collapsed cursor at the start of the sentence, never a range.
const atCursor = () => {
  const { empty, head, $head } = view().state.selection;
  assert.ok(empty, 'a collapsed cursor');
  return view().state.doc.textBetween(head, $head.end());
};
test('choosing an entry puts the cursor at its sentence and opens its inspector', async () => {
  for (const k of [3, 0, 4]) {
    entries()[k].click();
    await tick();
    assert.ok(atCursor().startsWith(WANT[k].sentence));
    const box = inspector();
    assert.ok(box);
    assert.equal(box.querySelector('.placement-label').textContent, `machine suggestion ${k + 1} of 5`);
    assert.equal(box.querySelector('.placement-distance').textContent, WANT[k].distance);
    assert.equal(entries()[k].getAttribute('aria-current'), 'true');
  }
});

test('previous and next step through the suggestions', async () => {
  const prev = document.querySelector('.placement-prev');
  const next = document.querySelector('.placement-next');
  entries()[1].click();
  await tick();
  next.click(); await tick();
  assert.ok(atCursor().startsWith(WANT[2].sentence));
  next.click(); await tick();
  next.click(); await tick();
  assert.equal(inspector().querySelector('.placement-label').textContent, 'machine suggestion 5 of 5');
  assert.ok(next.disabled, 'next is off at the last');
  prev.click(); await tick();
  assert.equal(inspector().querySelector('.placement-label').textContent, 'machine suggestion 4 of 5');
  entries()[0].click(); await tick();
  assert.ok(prev.disabled, 'previous is off at the first');
});

test('the distance text is the same in the entry and the inspector for every case', async () => {
  for (let k = 0; k < WANT.length; k += 1) {
    entries()[k].click();
    await tick();
    assert.equal(inspector().querySelector('.placement-distance').textContent, entries()[k].querySelector('.entry-distance').textContent);
  }
});

test('after "show the other paragraph" the outline is on its block and the inspector still names the suggestion', async () => {
  for (const k of [1, 4]) {
    entries()[k].click();
    await tick();
    inspector().querySelector('button.placement-show').click();
    await tick();
    const outlined = document.querySelectorAll('#editor .placement-other');
    assert.equal(outlined.length, 1);
    assert.equal([...document.querySelector('#editor .ProseMirror').children].indexOf(outlined[0]), WANT[k].other);
    assert.equal(view().state.selection.$from.index(0), WANT[k].other);
    assert.equal(inspector().querySelector('.placement-label').textContent, `machine suggestion ${k + 1} of 5`);
  }
});

test('the move legend, the overlay and granularity controls and the provisional-label status are not shown', () => {
  for (const id of ['overlay-btn', 'granularity-select', 'overlay-select', 'legend-panel']) {
    assert.ok(!visible(document.getElementById(id)), `${id} hidden`);
  }
  for (const sel of ['.legend > h2', '.legend > .provisional', '.legend > .note', '.inspector-mount']) {
    const el = document.querySelector(sel);
    assert.ok(!el || !visible(el), `${sel} hidden`);
  }
  const status = document.getElementById('status').textContent;
  assert.doesNotMatch(status, /provisional|label|overlay/i);
  assert.match(status, /5 machine suggestions shown/);
  assert.ok(visible(document.querySelector('.placement-list')));
});

test('the limits text with the rule sentence is above the editor and above the list', () => {
  const top = document.getElementById('placement-limits');
  assert.ok(visible(top) && top.textContent.includes(RULE));
  const side = document.querySelector('.placement-side-limits');
  assert.ok(side && visible(side) && side.textContent === LIMITS);
  assert.ok(side.compareDocumentPosition(document.querySelector('.placement-list')) & w.Node.DOCUMENT_POSITION_FOLLOWING);
});

test('the page\'s own wording does not say "neighbouring"', async () => {
  entries()[0].click();
  await tick();
  const own = document.body.textContent.split(LIMITS).join('');
  assert.doesNotMatch(own, /neighbour/i);
  assert.doesNotMatch(own.toLowerCase(), /misplaced|error|should/);
});

test('the document and its Markdown are unchanged by the list, the steps and the action', async () => {
  assert.deepEqual(view().state.doc.toJSON(), docAtLoad);
  assert.equal(demoState.editor.getMarkdown(), source);
  const { createEditor } = await import('../src/index.js');
  const root = document.createElement('div');
  const plain = await createEditor({ root, markdown: source });
  // A fresh open gives fresh block ids; everything else is equal.
  const noIds = (n) => JSON.parse(JSON.stringify(n, (k, v) => (k === 'id' ? undefined : v)));
  assert.deepEqual(noIds(plain.view.state.doc.toJSON()), noIds(docAtLoad));
  await plain.destroy();
});

// DE-09: the side panel in view (DE-08's audit limits).
test('DE-09: the margin marks\' labels use the list\'s numbers', () => {
  // Sidecar index of each list entry, in document order (A, B, C, D, E).
  const ORDER = [3, 4, 2, 1, 0];
  const marks = [...document.querySelectorAll('#editor .placement-mark')];
  assert.equal(marks.length, ORDER.length);
  ORDER.forEach((index, k) => {
    const mark = document.querySelector(`#editor .placement-mark[data-placement="${index}"]`);
    assert.equal(mark.getAttribute('aria-label'), `machine suggestion ${k + 1} of ${ORDER.length}`);
    assert.equal(mark.getAttribute('aria-label'), entries()[k].querySelector('.entry-label').textContent);
  });
});

test('DE-09: the list keeps the current entry in view after previous, next or a choice', async () => {
  // A fake layout: the list shows 2 entries of 50px from y=100; entry n sits at 100 + 50n - scrollTop.
  const list = document.querySelector('.placement-list');
  let scroll = 0;
  Object.defineProperty(list, 'scrollTop', { configurable: true, get: () => scroll, set: (v) => { scroll = Math.max(0, v); } });
  list.getBoundingClientRect = () => ({ top: 100, bottom: 200, left: 0, right: 100, height: 100, width: 100 });
  const proto = w.HTMLElement.prototype;
  const orig = proto.getBoundingClientRect;
  proto.getBoundingClientRect = function () {
    if (!this.classList?.contains('placement-entry')) return orig.call(this);
    const n = entries().indexOf(this);
    const top = 100 + 50 * n - scroll;
    return { top, bottom: top + 50, left: 0, right: 100, height: 50, width: 100 };
  };
  const inView = () => {
    const cur = document.querySelector('.placement-entry[aria-current="true"]');
    assert.ok(cur, 'a current entry');
    const r = cur.getBoundingClientRect();
    return r.top >= 100 && r.bottom <= 200;
  };
  try {
    entries()[0].click(); await tick();
    assert.ok(inView(), 'after choosing the first');
    const next = document.querySelector('.placement-next');
    const prev = document.querySelector('.placement-prev');
    for (let k = 1; k < 5; k += 1) { next.click(); await tick(); assert.ok(inView(), `after next to ${k + 1}`); }
    for (let k = 3; k >= 0; k -= 1) { prev.click(); await tick(); assert.ok(inView(), `after previous to ${k + 1}`); }
    entries()[4].click(); await tick();
    assert.ok(inView(), 'after choosing the last');
    entries()[1].click(); await tick();
    assert.ok(inView(), 'after choosing the second');
  } finally {
    proto.getBoundingClientRect = orig;
    delete list.scrollTop;
    delete list.getBoundingClientRect;
  }
});

test('DE-09: the panel\'s limits text is whole word for word, behind a control that opens it', async () => {
  const side = document.querySelector('.placement-side-limits');
  const toggle = document.querySelector('.placement-limits-toggle');
  assert.ok(toggle && visible(toggle), 'a control next to the short line');
  assert.equal(side.textContent, LIMITS);
  assert.equal(toggle.getAttribute('aria-expanded'), 'false');
  assert.equal(toggle.getAttribute('aria-controls'), side.id);
  toggle.click(); await tick();
  assert.equal(toggle.getAttribute('aria-expanded'), 'true');
  assert.ok(side.classList.contains('open'));
  assert.equal(side.textContent, LIMITS);
  toggle.click(); await tick();
  assert.equal(toggle.getAttribute('aria-expanded'), 'false');
  assert.ok(!side.classList.contains('open'));
  assert.doesNotMatch(toggle.textContent.toLowerCase(), /misplaced|error|should/);
});

test('DE-09: only the list scrolls inside the side panel when the limits text is shut, only the opened text when it is open', () => {
  const css = readFileSync(join(demoDir, 'demo.css'), 'utf8');
  const rule = (sel) => (new RegExp(`(^|\\n)${sel.replace(/[.[\]"]/g, '\\$&')} \\{([^}]*)\\}`).exec(css) ?? [])[2] ?? '';
  assert.doesNotMatch(rule('.legend.placement-side'), /overflow:\s*(auto|scroll)/);
  assert.doesNotMatch(rule('.placement-side-limits'), /overflow:\s*(auto|scroll)/);
  assert.match(rule('.placement-list'), /overflow:\s*auto/);
  // Open: the text scrolls inside itself, and the list it covers is not shown.
  assert.match(rule('.placement-side-limits.open'), /overflow:\s*auto/);
  assert.match(rule('.placement-upper.open .placement-list, .placement-upper.open .placement-nav'), /visibility:\s*hidden/);
});

const limitsToggle = () => document.querySelector('.placement-limits-toggle');
const limitsOpen = () => limitsToggle().getAttribute('aria-expanded') === 'true'
  && document.querySelector('.placement-side-limits').classList.contains('open');
const limitsShut = () => limitsToggle().getAttribute('aria-expanded') === 'false'
  && !document.querySelector('.placement-side-limits').classList.contains('open')
  && !document.querySelector('.placement-upper').classList.contains('open');

test('DE-09 (K1a): the opened limits text is bound to the area of the list, apart from the inspector', () => {
  const upper = document.querySelector('.placement-upper');
  assert.ok(upper, 'an area for the limits line, previous/next and the list');
  for (const sel of ['.placement-side-limits', '.placement-limits-toggle', '.placement-nav', '.placement-list']) {
    assert.ok(upper.contains(document.querySelector(sel)), `${sel} inside it`);
  }
  assert.ok(!upper.contains(document.querySelector('.placement-box')), 'the inspector is outside it');
  const css = readFileSync(join(demoDir, 'demo.css'), 'utf8');
  assert.match(css, /\n\.placement-upper \{[^}]*position:\s*relative/);
  assert.match(css, /\n\.placement-upper\.open \.placement-limits-inner \{[^}]*position:\s*absolute;[^}]*inset:\s*0/);
});

test('DE-09 (K1b): the opened limits text closes on Escape, on a choice and on previous or next', async () => {
  const open = async () => { limitsToggle().click(); await tick(); assert.ok(limitsOpen(), 'open'); };
  entries()[1].click(); await tick();
  assert.ok(limitsShut(), 'shut at the start');
  await open();
  document.dispatchEvent(new w.KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
  await tick();
  assert.ok(limitsShut(), 'Escape closes it');
  await open();
  entries()[2].click(); await tick();
  assert.ok(limitsShut(), 'a choice closes it');
  await open();
  document.querySelector('.placement-next').click(); await tick();
  assert.ok(limitsShut(), 'next closes it');
  await open();
  document.querySelector('.placement-prev').click(); await tick();
  assert.ok(limitsShut(), 'previous closes it');
  await open();
  document.querySelector('#editor .placement-mark').dispatchEvent(new w.MouseEvent('mousedown', { bubbles: true, cancelable: true }));
  await tick();
  assert.ok(limitsShut(), 'a choice by a margin mark closes it');
});

test('DE-09 (K1c): while the limits text is open the controls it covers are inert', async () => {
  const nav = document.querySelector('.placement-nav');
  const list = document.querySelector('.placement-list');
  assert.ok(!nav.hasAttribute('inert') && !list.hasAttribute('inert'));
  limitsToggle().click(); await tick();
  assert.ok(limitsOpen());
  assert.ok(nav.hasAttribute('inert') && list.hasAttribute('inert'), 'previous/next and the list are inert');
  assert.ok(!limitsToggle().closest('[inert]'), 'the control itself stays reachable');
  assert.ok(!document.querySelector('.placement-box').closest('[inert]'), 'the inspector stays reachable');
  assert.equal(limitsToggle().getAttribute('aria-controls'), document.querySelector('.placement-side-limits').id);
  limitsToggle().click(); await tick();
  assert.ok(limitsShut());
  assert.ok(!nav.hasAttribute('inert') && !list.hasAttribute('inert'));
});

test('DE-09 (F1): the short limits line has no padding of its own for a third line to show through', () => {
  const css = readFileSync(join(demoDir, 'demo.css'), 'utf8');
  const body = /\n\.placement-side-limits \{([^}]*)\}/.exec(css)[1];
  assert.match(body, /line-clamp:\s*2/);
  assert.doesNotMatch(body, /padding/);
});

test('DE-09 (K2): the panel\'s height follows where its top is in the window', () => {
  const aside = document.querySelector('aside.legend');
  const css = readFileSync(join(demoDir, 'demo.css'), 'utf8');
  assert.match(css, /\n\.legend\.placement-side \{[^}]*height:\s*calc\(100vh - var\(--placement-side-top/);
  let top = 170;
  aside.getBoundingClientRect = () => ({ top, bottom: top + 500, left: 0, right: 100, height: 500, width: 100 });
  try {
    w.dispatchEvent(new w.Event('scroll'));
    assert.equal(aside.style.getPropertyValue('--placement-side-top'), '170px');
    top = 68;
    w.dispatchEvent(new w.Event('scroll'));
    assert.equal(aside.style.getPropertyValue('--placement-side-top'), '68px');
    top = 120;
    w.dispatchEvent(new w.Event('resize'));
    assert.equal(aside.style.getPropertyValue('--placement-side-top'), '120px');
  } finally {
    delete aside.getBoundingClientRect;
  }
});

test('DE-09 (M): at the document\'s end the panel\'s top never goes above its sticky place, however often it is read', () => {
  // A fake layout at maximum window scroll: the layout's end holds the panel's bottom at 740 of 768, so its
  // top is 740 minus its height, and its height follows the variable as the stylesheet says.
  const aside = document.querySelector('aside.legend');
  const before = aside.style.top;
  aside.style.top = '68px';
  aside.style.setProperty('--placement-side-top', '68px'); // as it is once the window has scrolled past the lines above
  const height = () => 768 - parseFloat(aside.style.getPropertyValue('--placement-side-top') || '68') - 16;
  aside.getBoundingClientRect = () => { const h = height(); return { top: 740 - h, bottom: 740, left: 0, right: 100, height: h, width: 100 }; };
  try {
    w.dispatchEvent(new w.Event('scroll'));
    const first = aside.style.getPropertyValue('--placement-side-top');
    assert.equal(first, '68px', 'not above the sticky place');
    for (let i = 0; i < 20; i += 1) {
      w.dispatchEvent(new w.Event(i % 2 ? 'scroll' : 'resize'));
      assert.equal(aside.style.getPropertyValue('--placement-side-top'), first, `unchanged after call ${i + 2}`);
    }
    assert.ok(aside.getBoundingClientRect().top >= 56, 'the panel has not crept up');
  } finally {
    delete aside.getBoundingClientRect;
    aside.style.top = before;
    w.dispatchEvent(new w.Event('scroll'));
  }
});

test('DE-09 (K3): a list scrolled by hand stays where it is on a cursor move or a keystroke in the document', async () => {
  const list = document.querySelector('.placement-list');
  let scroll = 0;
  Object.defineProperty(list, 'scrollTop', { configurable: true, get: () => scroll, set: (v) => { scroll = Math.max(0, v); } });
  list.getBoundingClientRect = () => ({ top: 100, bottom: 200, left: 0, right: 100, height: 100, width: 100 });
  const proto = w.HTMLElement.prototype;
  const orig = proto.getBoundingClientRect;
  proto.getBoundingClientRect = function () {
    if (!this.classList?.contains('placement-entry')) return orig.call(this);
    const n = entries().indexOf(this);
    const top = 100 + 50 * n - scroll;
    return { top, bottom: top + 50, left: 0, right: 100, height: 50, width: 100 };
  };
  try {
    entries()[4].click(); await tick();
    assert.equal(scroll, 150, 'a choice brings the last entry into view');
    scroll = 0; // the reader scrolls the list back to its top by hand
    const { TextSelection } = await import('@milkdown/prose/state');
    const v = view();
    const head = v.state.selection.head;
    v.dispatch(v.state.tr.setSelection(TextSelection.create(v.state.doc, head + 2)));
    await tick();
    assert.equal(document.querySelector('.placement-entry[aria-current="true"]'), entries()[4], 'still the current entry');
    assert.equal(scroll, 0, 'a cursor move does not scroll the list');
    v.dispatch(v.state.tr.insertText('x', 2));
    await tick();
    assert.equal(scroll, 0, 'a keystroke does not scroll the list');
    v.dispatch(v.state.tr.delete(2, 3));
    await tick();
    document.querySelector('.placement-prev').click(); await tick();
    assert.equal(scroll, 100, 'previous brings its entry (the fourth) into view again');
  } finally {
    proto.getBoundingClientRect = orig;
    delete list.scrollTop;
    delete list.getBoundingClientRect;
  }
});

// Last: this one changes the document.
test('DE-09 (K4): deleting a suggestion\'s sentence renumbers the margin marks\' labels and the list together', async () => {
  const v = view();
  const labels = () => entries().map((e) => e.querySelector('.entry-label').textContent);
  const markLabels = () => {
    // The marks in the list's order: the document order of their underlines.
    const order = [];
    for (const e of document.querySelectorAll('#editor .placement-suggestion')) if (!order.includes(e.dataset.placement)) order.push(e.dataset.placement);
    return order.map((i) => document.querySelector(`#editor .placement-mark[data-placement="${i}"]`).getAttribute('aria-label'));
  };
  assert.deepEqual(markLabels(), labels());
  assert.equal(labels().length, 5);
  // Delete the second entry's sentence (item B, sidecar index 4).
  let from = -1, to = -1;
  v.state.doc.descendants((node, pos) => {
    if (!node.isText) return;
    const k = node.text.indexOf(WANT[1].sentence);
    if (k >= 0) { from = pos + k; to = from + WANT[1].sentence.length; }
  });
  assert.ok(from > 0);
  v.dispatch(v.state.tr.delete(from, to));
  await tick();
  assert.deepEqual(labels(), [1, 2, 3, 4].map((k) => `machine suggestion ${k} of 4`));
  assert.equal(document.querySelectorAll('#editor .placement-mark').length, 4);
  assert.equal(document.querySelector('#editor .placement-mark[data-placement="4"]'), null, 'the deleted sentence has no mark');
  assert.deepEqual(markLabels(), labels());
});
