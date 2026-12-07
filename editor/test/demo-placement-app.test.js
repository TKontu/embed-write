// DE-07 (demo page): with a placement sidecar the real demo page (index.html markup, app.js) shows
// the limits line above the editor, one margin mark per item, the inspector wording and the
// "show the other paragraph" action; no minimap, comparison strip or move overlay; the Markdown a
// save would send is the file as loaded. Synthetic, invented text and a synthetic sidecar only.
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

const source = [
  '# Invented heading',
  '',
  'Harbour cranes lift crates at dawn over the quay. Gulls circle the masts while ropes creak.',
  '',
  'Bakers knead rye dough in the old town. Ovens warm the street long before sunrise.',
  '',
  'Lanterns glow along the canal at night. Boats drift past the sleeping houses slowly.',
  '',
].join('\n');
const at = (s) => ({ start: source.indexOf(s), end: source.indexOf(s) + s.length });
const LIMITS = 'Each machine suggestion is computed from sentence vectors; no person has judged them, and many will be wrong.';
const side = {
  schema: 1, row: 'DE-07', list: 'N', report_sha256: 'a'.repeat(64), wording: { label: 'machine suggestion', limits: LIMITS },
  items: [
    { list: 'N', score: 0.41, sentence: { paragraph: 0, ...at('Gulls circle the masts while ropes creak.') }, other: { paragraph: 1, ...at('Bakers knead rye dough in the old town.') } },
    { list: 'N', score: 0.2, sentence: { paragraph: 2, ...at('Boats drift past the sleeping houses slowly.') }, other: { paragraph: 1, ...at('Bakers knead rye dough in the old town.') } },
  ],
};

const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
const puts = [];
globalThis.fetch = async (url, init) => {
  const u = String(url);
  if (init?.method === 'PUT') { puts.push([u, String(init.body)]); return json({ saved: 'report.md', bytes: 1 }); }
  if (u === '/api/legend') return json(JSON.parse(readFileSync(join(dataDir, 'legend.json'), 'utf8')));
  if (u === '/api/genre') return json(JSON.parse(readFileSync(join(dataDir, 'genre.json'), 'utf8')));
  if (u === '/api/samples') return json({ mode: 'report', samples: ['report.md'] });
  if (u === '/api/sample/report.md') return new Response(source);
  if (u === '/api/placement/report.md') return json(side);
  if (u === '/api/corrections/report.md') return json([]);
  return json({ error: 'not found' }, 404);
};

const { demoState } = await import('../demo/app.js');
for (let i = 0; i < 300 && !(demoState.editor && document.querySelector('.placement-mark')); i += 1) {
  await new Promise((r) => setTimeout(r, 10));
}
const tick = () => new Promise((r) => setTimeout(r, 0));

test('the limits line sits above the editor with the sidecar\'s text', () => {
  const line = document.getElementById('placement-limits');
  assert.ok(line && !line.hidden);
  assert.ok(line.textContent.includes(LIMITS));
  assert.ok(line.compareDocumentPosition(document.getElementById('editor')) & w.Node.DOCUMENT_POSITION_FOLLOWING);
  assert.match(document.getElementById('status').textContent, /2 machine suggestions shown/);
});

test('one mark and one underline per item; no minimap, comparison strip or move marks', () => {
  assert.equal(document.querySelectorAll('#editor .placement-mark').length, 2);
  assert.equal(document.querySelectorAll('#editor .placement-suggestion').length, 2);
  assert.equal(document.querySelectorAll('#minimap *').length, 0);
  assert.equal(document.querySelectorAll('.comparison-mount *, .issues-mount *').length, 0);
  assert.equal(document.querySelectorAll('#editor [data-move]').length, 0);
});

test('clicking a mark fills the inspector; the action selects and outlines the other block', async () => {
  const mark = /** @type {HTMLElement} */ (document.querySelector('#editor .placement-mark[data-placement="1"]'));
  mark.dispatchEvent(new w.MouseEvent('mousedown', { bubbles: true, cancelable: true }));
  await tick();
  const panel = document.querySelector('.placement-inspector');
  assert.ok(panel, 'inspector panel shown');
  assert.match(panel.textContent, /^machine suggestion/);
  assert.match(panel.textContent, /0\.200/);
  const button = /** @type {HTMLButtonElement} */ (panel.querySelector('button'));
  assert.equal(button.textContent, 'show the other paragraph');
  button.click();
  await tick();
  const { view } = demoState.editor;
  assert.equal(view.state.selection.$from.index(0), 2);
  const outlined = document.querySelectorAll('#editor .placement-other');
  assert.equal(outlined.length, 1);
  assert.equal([...document.querySelector('#editor .ProseMirror').children].indexOf(outlined[0]), 2);
});

test('a save with no edit sends the file as loaded', async () => {
  assert.equal(demoState.editor.getMarkdown(), source);
  document.getElementById('save-btn').click();
  for (let i = 0; i < 100 && puts.length < 1; i += 1) await new Promise((r) => setTimeout(r, 10));
  assert.deepEqual(puts[0], ['/api/sample/report.md', source]);
});
