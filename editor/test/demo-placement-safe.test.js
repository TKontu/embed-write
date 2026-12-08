// DE-10 (demo page): a choice never puts the text at risk. A choice in the list, previous, next or a
// margin-mark click leaves a collapsed cursor at the start of the suggestion's sentence and still
// shows that suggestion (also when the sentence opens its paragraph and when two suggestions'
// sentences abut); a typed key after a choice removes no sentence; Ctrl+Z and Ctrl+Shift+Z undo and
// redo; the list keeps the current entry in view after the window scrolls back to the top and after
// a resize; a click on a dotted sentence shuts the opened limits text.
// Synthetic, invented text and a synthetic sidecar only.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { setupDom } from './dom.js';

const w = setupDom();
// jsdom has no layout: undo scrolls to the selection, which measures ranges.
const noRect = { top: 0, bottom: 0, left: 0, right: 0, height: 0, width: 0, x: 0, y: 0 };
w.Range.prototype.getClientRects = () => [];
w.Range.prototype.getBoundingClientRect = () => noRect;
const demoDir = fileURLToPath(new URL('../demo/', import.meta.url));
const dataDir = fileURLToPath(new URL('../../examples/demo/', import.meta.url));

const source = [
  '# Invented heading',                                                                       // block 0
  '',
  'Harbour cranes lift crates at dawn over the quay. Gulls circle the tall masts at noon.',   // 1
  '',
  'Bakers knead rye dough in the old town. Ovens warm the street long before sunrise.',       // 2
  '',
  'Lanterns glow along the canal at night. Boats drift past the sleeping houses slowly.',     // 3
  '',
].join('\n');
const at = (s) => { const k = source.indexOf(s); assert.ok(k >= 0 && source.indexOf(s, k + 1) < 0, s); return { start: k, end: k + s.length }; };
const item = (score, s, p, o, q) => ({ list: 'N', score, sentence: { paragraph: p, ...at(s) }, other: { paragraph: q, ...at(o) } });
// Document order: A opens paragraph 1 and abuts B (A's span takes the space, so A ends where B starts);
// C opens paragraph 2; D is the second sentence of paragraph 3.
const A = 'Harbour cranes lift crates at dawn over the quay. ';
const B = 'Gulls circle the tall masts at noon.';
const C = 'Bakers knead rye dough in the old town.';
const D = 'Boats drift past the sleeping houses slowly.';
const side = {
  schema: 1, row: 'DE-10', list: 'N', report_sha256: 'a'.repeat(64),
  wording: { label: 'machine suggestion', limits: 'Each machine suggestion is computed from sentence vectors; no person has judged them.' },
  items: [
    item(0.9, B, 0, 'Lanterns glow along the canal at night.', 2),
    item(0.8, A, 0, D, 2),
    item(0.7, D, 2, C, 1),
    item(0.6, C, 1, B, 0),
  ],
};
const ORDER = [A, B, C, D]; // the list's order

// DE-11: demo-placement-safe-static.test.js runs these same tests on the page build-static.js writes
// (its markup and inlined data; fetch and XHR fail there, and none may be called).
const STATIC = globalThis.DEMO_STATIC_PAGE === true;
const requests = [];
let html = readFileSync(join(demoDir, 'index.html'), 'utf8');
if (STATIC) {
  const { mkdtempSync, rmSync, writeFileSync } = await import('node:fs');
  const { tmpdir } = await import('node:os');
  const { createHash } = await import('node:crypto');
  const { buildStaticPage } = await import('../demo/build-static.js');
  side.report_sha256 = createHash('sha256').update(source).digest('hex');
  const tmp = mkdtempSync(join(tmpdir(), 'de11-safe-'));
  writeFileSync(join(tmp, 'report.md'), source);
  writeFileSync(join(tmp, 'side.json'), JSON.stringify(side));
  // DE-12: demo-placement-safe-char.test.js runs them again with the zone and score sidecar inlined.
  let characterisation;
  if (globalThis.DEMO_STATIC_CHAR === true) {
    const dims = ['general_particular', 'attribution_frame', 'prescriptive_descriptive', 'hedged_asserted'];
    writeFileSync(join(tmp, 'car.json'), JSON.stringify({
      schema: 1, row: 'DE-12', report_sha256: side.report_sha256,
      wording: { zone_label: 'LLM-read zone, weak', score_label: 'LLM-built scores, no person has judged them' },
      zones: ['frame', 'grounding', 'method', 'findings', 'reasoning', 'verdict', 'other'],
      zone_probe: { arm: 'D', kappas: [{ kappa: 0.267 }, { kappa: 0.248 }], pass_kappa: 0.4, passed: false },
      dimensions: dims.map((key) => ({ key, name: key, threshold: 0.5 })), fallback_threshold_dimensions: dims,
      paragraphs: [{ ...at(A.trim()), zone: 'frame', source: 'agreed' }, { ...at(C), zone: 'method', source: 'probe' }],
      sentences: [A.trim(), B, C, D].map((s, k) => ({ ...at(s), scores: dims.map((_, j) => (j === k ? 1 : -1)) })),
    }));
    characterisation = join(tmp, 'car.json');
  }
  html = await buildStaticPage({ report: join(tmp, 'report.md'), placement: join(tmp, 'side.json'), characterisation });
  rmSync(tmp, { recursive: true, force: true });
}
document.head.innerHTML = '<style id="legend-css"></style>';
document.body.innerHTML = /<body>([\s\S]*)<\/body>/.exec(html)[1].replace(/<script(?![^>]*id="demo-static")[\s\S]*?<\/script>/g, '');

const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
if (STATIC) {
  globalThis.fetch = async (url) => { requests.push(String(url)); throw new Error('no network'); };
  w.XMLHttpRequest.prototype.open = function open(_m, url) { requests.push(String(url)); throw new Error('no network'); };
} else globalThis.fetch = async (url, init) => {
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
// DE-12: what the page drew on load (checked by the last test when the zone and score sidecar is inlined).
const drawnAtLoad = { bands: document.querySelectorAll('#editor .ProseMirror .zone-band').length,
  highlights: document.querySelectorAll('#editor .ProseMirror .ep-hl').length, legends: !!document.querySelector('.char-legends') };
const entries = () => [...document.querySelectorAll('.placement-list .placement-entry')];
const label = () => document.querySelector('.placement-inspector .placement-label')?.textContent;
const current = () => entries().findIndex((e) => e.getAttribute('aria-current') === 'true');
/** Where a sentence starts in the open document. */
const startOf = (s) => {
  let pos = -1;
  view().state.doc.descendants((node, p) => { if (node.isText && pos < 0 && node.text.includes(s)) pos = p + node.text.indexOf(s); });
  assert.ok(pos > 0, s);
  return pos;
};
const sentenceAt = (pos) => document.querySelector(`#editor .placement-suggestion[data-placement="${side.items.findIndex((i) => i.sentence.start === at(ORDER[pos]).start)}"]`);

/** The selection is a collapsed cursor at the start of ORDER[k] and every part of the page shows it. */
function showsCollapsed(k, how) {
  const sel = view().state.selection;
  assert.ok(sel.empty, `${how}: the selection is empty`);
  assert.equal(sel.head, startOf(ORDER[k]), `${how}: the cursor is at the start of the sentence`);
  assert.equal(label(), `machine suggestion ${k + 1} of ${ORDER.length}`, `${how}: the inspector shows it`);
  assert.equal(current(), k, `${how}: the list's current entry`);
}

test('after a list choice, previous and next the selection is empty and the inspector shows the item', async () => {
  for (const k of [2, 0, 3, 1]) {
    entries()[k].click(); await tick();
    showsCollapsed(k, `choice ${k + 1}`);
  }
  entries()[0].click(); await tick();
  for (let k = 1; k < ORDER.length; k += 1) {
    document.querySelector('.placement-next').click(); await tick();
    showsCollapsed(k, `next to ${k + 1}`);
  }
  for (let k = ORDER.length - 2; k >= 0; k -= 1) {
    document.querySelector('.placement-prev').click(); await tick();
    showsCollapsed(k, `previous to ${k + 1}`);
  }
});

test('the same after a margin-mark click', async () => {
  for (let k = 0; k < ORDER.length; k += 1) {
    const index = side.items.findIndex((i) => i.sentence.start === at(ORDER[k]).start);
    document.querySelector(`#editor .placement-mark[data-placement="${index}"]`)
      .dispatchEvent(new w.MouseEvent('mousedown', { bubbles: true, cancelable: true }));
    await tick();
    showsCollapsed(k, `mark ${k + 1}`);
  }
});

test('an abutting pair and a sentence that opens its paragraph show the chosen item', async () => {
  assert.equal(at(A).end, at(B).start, 'A and B abut');
  // B: its start is A's end; the one chosen is shown, not the one before it.
  entries()[1].click(); await tick();
  showsCollapsed(1, 'the second of an abutting pair');
  // A and C open their paragraphs.
  entries()[0].click(); await tick();
  showsCollapsed(0, 'a sentence that opens its paragraph');
  entries()[2].click(); await tick();
  showsCollapsed(2, 'another sentence that opens its paragraph');
  // The underline and the outline follow: the action outlines the chosen item's other paragraph.
  entries()[1].click(); await tick();
  document.querySelector('.placement-inspector button.placement-show').click(); await tick();
  const outlined = document.querySelectorAll('#editor .placement-other');
  assert.equal(outlined.length, 1);
  assert.equal([...document.querySelector('#editor .ProseMirror').children].indexOf(outlined[0]), 3, "B's other paragraph");
  assert.equal(label(), 'machine suggestion 2 of 4');
  assert.ok(sentenceAt(1), 'B keeps its underline');
});

const key = (k, mods = {}) => {
  const event = new w.KeyboardEvent('keydown', { key: k, bubbles: true, cancelable: true, ...mods });
  let handled = false;
  view().someProp('handleKeyDown', (f) => { handled = handled || f(view(), event); return handled; });
  return handled;
};
/** A typed character, as the browser's input would: it replaces the selection. */
const type = (ch) => { const v = view(); v.dispatch(v.state.tr.insertText(ch)); };

test("a typed character after a choice leaves the sentence's text in the document", async () => {
  for (let k = 0; k < ORDER.length; k += 1) {
    entries()[k].click(); await tick();
    const size = view().state.doc.content.size;
    type('x'); await tick();
    assert.ok(view().state.doc.textContent.includes(ORDER[k].trim()), `sentence ${k + 1} still there`);
    assert.equal(view().state.doc.content.size, size + 1, 'one character added, nothing removed');
    assert.ok(key('z', { ctrlKey: true, keyCode: 90 }), 'Ctrl+Z is bound');
    await tick();
    assert.deepEqual(view().state.doc.toJSON(), docAtLoad, 'back as loaded');
    // Backspace and Delete after a choice: at most one character goes.
    entries()[k].click(); await tick();
    for (const name of ['Backspace', 'Delete']) {
      // Characters, not positions: Backspace at a paragraph's start joins it to the one above.
      const before = view().state.doc.textContent.length;
      const changed = view().state.doc;
      key(name); await tick();
      assert.ok(before - view().state.doc.textContent.length <= 1, `${name} removes at most one character`);
      assert.ok(view().state.doc.textContent.includes(ORDER[k].trim().slice(1, -1)), `${name} leaves the sentence`);
      if (view().state.doc !== changed) { key('z', { ctrlKey: true, keyCode: 90 }); await tick(); }
    }
    assert.deepEqual(view().state.doc.toJSON(), docAtLoad);
  }
});

test("Ctrl+Z restores a typed character and the marks' numbers; Ctrl+Shift+Z redoes it", async () => {
  const marks = () => [...document.querySelectorAll('#editor .placement-mark')].map((m) => `${m.dataset.placement}:${m.getAttribute('aria-label')}`).sort();
  const listNow = () => entries().map((e) => e.textContent);
  const marksAtLoad = marks();
  const listAtLoad = listNow();
  const v = view();
  v.dispatch(v.state.tr.insertText('Q', startOf(C)));
  await tick();
  assert.notDeepEqual(v.state.doc.toJSON(), docAtLoad);
  assert.ok(key('z', { ctrlKey: true, keyCode: 90 }), 'Ctrl+Z is bound'); await tick();
  assert.deepEqual(view().state.doc.toJSON(), docAtLoad, 'the text as before');
  assert.deepEqual(marks(), marksAtLoad, "the marks' numbers as before");
  assert.deepEqual(listNow(), listAtLoad, 'the list as before');
  assert.equal(document.querySelectorAll('#editor .placement-suggestion').length >= ORDER.length, true);
  assert.ok(key('Z', { ctrlKey: true, shiftKey: true, keyCode: 90 }), 'Ctrl+Shift+Z is bound'); await tick();
  assert.ok(view().state.doc.textContent.includes(`Q${C}`), 'redone');
  key('z', { ctrlKey: true, keyCode: 90 }); await tick();
  assert.deepEqual(view().state.doc.toJSON(), docAtLoad);
  assert.equal(demoState.editor.getMarkdown(), source);
});

test('only undo and redo are added: one history, no other binding in app.js', () => {
  const app = readFileSync(join(demoDir, 'app.js'), 'utf8');
  assert.doesNotMatch(app, /history\(\)/, 'no second history()');
  const bound = /keymap\(\{([^}]*)\}\)/.exec(app);
  assert.ok(bound, 'a keymap');
  assert.deepEqual(bound[1].split(',').map((s) => s.trim()).filter(Boolean).map((s) => s.split(':')[0].trim()).sort(),
    ["'Mod-Shift-z'", "'Mod-z'"]);
});

test('the list keeps the current entry wholly in view after the window scrolls to the top and after a resize', async () => {
  // A fake layout: the panel's top is `top`; the list starts 50px below it and ends at y=300;
  // entry n sits at listTop + 50n - scrollTop and is 50px tall.
  const aside = document.querySelector('aside.legend');
  const list = document.querySelector('.placement-list');
  let top = 68, scroll = 0;
  Object.defineProperty(list, 'scrollTop', { configurable: true, get: () => scroll, set: (v) => { scroll = Math.max(0, v); } });
  aside.getBoundingClientRect = () => ({ top, bottom: 300, left: 0, right: 100, height: 300 - top, width: 100 });
  list.getBoundingClientRect = () => ({ top: top + 50, bottom: 300, left: 0, right: 100, height: 250 - top, width: 100 });
  const proto = w.HTMLElement.prototype;
  const orig = proto.getBoundingClientRect;
  proto.getBoundingClientRect = function () {
    if (!this.classList?.contains('placement-entry')) return orig.call(this);
    const t = top + 50 + 50 * entries().indexOf(this) - scroll;
    return { top: t, bottom: t + 50, left: 0, right: 100, height: 50, width: 100 };
  };
  const inView = (how) => {
    const r = entries()[current()].getBoundingClientRect(), l = list.getBoundingClientRect();
    assert.ok(r.top >= l.top && r.bottom <= l.bottom, `${how}: the current entry is wholly in the list`);
  };
  try {
    entries()[3].click(); await tick();
    inView('after the choice');
    top = 170; // the window scrolls back to the top: the panel sits lower, the list is shorter
    w.dispatchEvent(new w.Event('scroll')); await tick();
    inView('at window scroll 0');
    top = 68; w.dispatchEvent(new w.Event('scroll')); await tick();
    entries()[2].click(); await tick();
    top = 150; // a resize moves the panel's top
    w.dispatchEvent(new w.Event('resize')); await tick();
    inView('after the resize');
  } finally {
    proto.getBoundingClientRect = orig;
    delete list.scrollTop;
    delete list.getBoundingClientRect;
    delete aside.getBoundingClientRect;
  }
});

test('a click on a dotted sentence shuts the opened limits text', async () => {
  const toggle = document.querySelector('.placement-limits-toggle');
  const shut = () => !document.querySelector('.placement-upper').classList.contains('open');
  for (let k = 0; k < ORDER.length; k += 1) {
    toggle.click(); await tick();
    assert.ok(!shut(), 'open');
    sentenceAt(k).dispatchEvent(new w.MouseEvent('mousedown', { bubbles: true, cancelable: true }));
    await tick();
    assert.ok(shut(), `a click on dotted sentence ${k + 1} shuts it`);
  }
});

test('the document is as loaded at the end', () => {
  assert.deepEqual(view().state.doc.toJSON(), docAtLoad);
  assert.equal(demoState.editor.getMarkdown(), source);
});

test('DE-11: on the static page no request was made', { skip: !STATIC }, () => {
  assert.deepEqual(requests, []);
  assert.equal(document.getElementById('save-btn'), null);
});

if (globalThis.DEMO_STATIC_CHAR === true) {
  test('DE-12: the zone bands and the four highlights are drawn on this page', () => {
    assert.deepEqual(drawnAtLoad, { bands: 2, highlights: 4, legends: true });
    assert.equal(document.querySelectorAll('#editor .ProseMirror .zone-band').length, 2, 'still drawn at the end');
  });
}
