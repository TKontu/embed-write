// DE-07 (demo page): a placement file that does not belong to the report text served (the server
// answers 409), or one without `report_sha256`, draws no suggestion at all: no mark, no underline,
// no limits line, and the page's warning says so in a plain sentence. Synthetic text only.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { setupDom } from './dom.js';

setupDom();
const demoDir = fileURLToPath(new URL('../demo/', import.meta.url));
const dataDir = fileURLToPath(new URL('../../examples/demo/', import.meta.url));
const html = readFileSync(join(demoDir, 'index.html'), 'utf8');
document.head.innerHTML = '<style id="legend-css"></style>';
document.body.innerHTML = /<body>([\s\S]*)<\/body>/.exec(html)[1].replace(/<script[\s\S]*?<\/script>/g, '');

const text = (word) => ['# Invented heading', '', `Harbour cranes lift ${word} at dawn. Gulls circle the masts while ropes creak.`, '',
  'Bakers knead rye dough in the old town. Ovens warm the street long before sunrise.', ''].join('\n');
const at = (md, s) => ({ start: md.indexOf(s), end: md.indexOf(s) + s.length });
const side = (md) => ({
  schema: 1, row: 'DE-07', list: 'N',
  wording: { label: 'machine suggestion', limits: 'Each machine suggestion is computed; no person has judged them.' },
  items: [{ list: 'N', score: 0.41, sentence: { paragraph: 0, ...at(md, 'Gulls circle the masts while ropes creak.') },
    other: { paragraph: 1, ...at(md, 'Bakers knead rye dough in the old town.') } }],
});

const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
globalThis.fetch = async (url) => {
  const u = String(url);
  if (u === '/api/legend') return json(JSON.parse(readFileSync(join(dataDir, 'legend.json'), 'utf8')));
  if (u === '/api/genre') return json(JSON.parse(readFileSync(join(dataDir, 'genre.json'), 'utf8')));
  if (u === '/api/samples') return json({ mode: 'report', samples: ['stale.md', 'bare.md'] });
  if (u === '/api/sample/stale.md') return new Response(text('crates'));
  if (u === '/api/sample/bare.md') return new Response(text('barrels'));
  // The server's answer when the sidecar's report_sha256 is not the served file's.
  if (u === '/api/placement/stale.md') return json({ error: 'the placement file was built for a different text of this report' }, 409);
  // A sidecar that would place exactly, but carries no report_sha256.
  if (u === '/api/placement/bare.md') return json(side(text('barrels')));
  if (u.startsWith('/api/corrections/')) return json([]);
  return json({ error: 'not found' }, 404);
};

const { demoState } = await import('../demo/app.js');
const wait = async (cond) => { for (let i = 0; i < 300 && !cond(); i += 1) await new Promise((r) => setTimeout(r, 10)); };
await wait(() => demoState.editor && /Loaded stale\.md/.test(document.getElementById('status').textContent));

function nothingDrawn() {
  assert.equal(document.querySelectorAll('#editor .placement-mark').length, 0);
  assert.equal(document.querySelectorAll('#editor .placement-suggestion').length, 0);
  assert.ok(document.getElementById('placement-limits').hidden);
  assert.doesNotMatch(document.getElementById('status').textContent, /machine suggestion/);
  const warning = document.getElementById('doc-warning');
  assert.ok(!warning.hidden);
  assert.match(warning.textContent, /placement file was built for a different text of this report/);
  assert.match(warning.textContent, /no machine suggestion is drawn/);
  for (const bad of ['misplaced', 'error', 'should', 'http']) assert.doesNotMatch(warning.textContent.toLowerCase(), new RegExp(bad));
}

test('a placement file for another text of the report: nothing drawn, plain warning', () => {
  assert.match(demoState.editor.getMarkdown(), /crates/);
  nothingDrawn();
});

test('a placement file without report_sha256: nothing drawn, the same warning', async () => {
  const select = /** @type {HTMLSelectElement} */ (document.getElementById('samples'));
  select.value = 'bare.md';
  select.dispatchEvent(new window.Event('change', { bubbles: true }));
  await wait(() => /Loaded bare\.md/.test(document.getElementById('status').textContent));
  assert.match(demoState.editor.getMarkdown(), /barrels/);
  nothingDrawn();
});
