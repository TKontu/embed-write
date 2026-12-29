// OV-05: a click in the open-issues list of the real demo page (index.html markup, app.js) brings the named
// block to 8 px below the sticky top bar, also while the editor has never had the focus, and changes nothing in
// the document. jsdom lays nothing out: the boxes are stated here and scrollBy is recorded; the real page is
// bench/overview-browser.js's. Synthetic LLM-built text and made-up labels only (the fixture of that bench).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { setupDom } from './dom.js';
import { SAMPLE, markdown, moves } from '../bench/overview-rule.js';

const w = setupDom();
const BAR = 75.5;
const rect = (top, bottom) => ({ top, bottom, left: 100, right: 700, width: 600, height: bottom - top, x: 100, y: top });
/** The stated box of the block a test clicks. */
let box = rect(0, 0);
const scrolls = [];
w.scrollBy = (x, y) => { scrolls.push([x, y]); };
// The window's size, and no box inside the page that scrolls, as on the real page (jsdom: 0 px, and every box scrolls).
Object.defineProperty(document.documentElement, 'clientWidth', { value: w.innerWidth });
Object.defineProperty(document.documentElement, 'clientHeight', { value: w.innerHeight });
for (const k of ['scrollTop', 'scrollLeft']) Object.defineProperty(w.Element.prototype, k, { configurable: true, get: () => 0, set: () => {} });
w.Range.prototype.getClientRects = () => [box];
w.Range.prototype.getBoundingClientRect = () => box;

const read = (path) => readFileSync(new URL(path, import.meta.url), 'utf8');
document.head.innerHTML = '<style id="legend-css"></style>';
document.body.innerHTML = /<body>([\s\S]*)<\/body>/.exec(read('../demo/index.html'))[1].replace(/<script[\s\S]*?<\/script>/g, '');
document.querySelector('header.bar').getBoundingClientRect = () => rect(0, BAR);

const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
globalThis.fetch = async (url, init) => {
  const u = String(url);
  if (u === '/api/legend' || u === '/api/genre') return json(JSON.parse(read(`../../examples/demo/${u.slice(5)}.json`)));
  if (u === '/api/samples') return json({ mode: 'report', samples: [SAMPLE] });
  if (u === `/api/sample/${SAMPLE}`) return new Response(markdown());
  if (u === `/api/moves/${SAMPLE}`) return json(moves());
  if (u === `/api/corrections/${SAMPLE}`) return json([]);
  if (u === '/api/analysis/status') return json({ enabled: true, url: 'http://127.0.0.1:9999' });
  if (u === '/api/analysis/batch' && init?.method === 'POST') {
    const items = JSON.parse(String(init.body));
    const list = Array.isArray(items) ? items : (items.items ?? []);
    /** @type {Map<string, number>} */
    const blockIdxByBase = new Map();
    const results = list.map((item) => {
      const baseId = String(item.node_id ?? '').replace(/::s\d+$/, '');
      if (!blockIdxByBase.has(baseId)) blockIdxByBase.set(baseId, blockIdxByBase.size);
      const bIdx = blockIdxByBase.get(baseId);
      return {
        id: item.node_id,
        node_id: item.node_id,
        signals: (bIdx === 6 || bIdx === 34)
          ? [{ node_id: item.node_id, level: 'paragraph', kind: 'support', overlay: 'support', fit: 'unsupported', value: { candidates: [] }, confidence: 0.85, method_ref: 'test/support', layer: 'confirmed' }]
          : [],
      };
    });
    return json({ results });
  }
  return json({ error: 'not found' }, 404);
};

const { demoState } = await import('../demo/app.js');
const entry = (block) => document.querySelector(`.issues-mount button[data-block="${block}"]`);
for (let i = 0; i < 300 && !(demoState.editor && entry(34)); i += 1) await new Promise((r) => setTimeout(r, 10));

const { view } = demoState.editor;
const steps = [];
const { dispatch } = view;
view.dispatch = (tr) => { steps.push(tr.steps.length); return dispatch.call(view, tr); };

/** Clicks the entry of a block that stands at the stated place; returns the scrolls asked for. */
function goTo(block, top, bottom) {
  box = rect(top, bottom);
  view.dom.children[block].getBoundingClientRect = () => box;
  scrolls.length = 0;
  steps.length = 0;
  const before = demoState.editor.getMarkdown();
  entry(block).click();
  const { $from, $to } = view.state.selection;
  assert.deepEqual([$from.index(0), $to.index(0)], [block, block], 'the selection is in the block');
  assert.equal(document.activeElement, view.dom, 'the editor has the focus');
  assert.ok(steps.length > 0 && steps.every((n) => n === 0), `no transaction has a step: ${steps}`);
  assert.equal(demoState.editor.getMarkdown(), before);
  return [...scrolls];
}

test('the first click, while the editor has never had the focus, puts the block 8 px below the bar', () => {
  assert.notEqual(document.activeElement, view.dom, 'premise: no focus yet');
  assert.deepEqual(goTo(34, 4090, 4162), [[0, 4090 - (BAR + 8)]]);
});

test('a block above the window is put 8 px below the bar', () => {
  assert.deepEqual(goTo(6, -3000, -2928), [[0, -3000 - (BAR + 8)]]);
});

test('a block wholly in view between the bar and the window\'s bottom does not scroll', () => {
  assert.deepEqual(goTo(34, 300, 372), []);
});
