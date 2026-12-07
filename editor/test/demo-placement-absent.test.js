// DE-08 (demo page): without a placement sidecar the page keeps its move legend, overlay and
// granularity controls and its provisional-label status line, and shows no list of suggestions.
// Synthetic files from examples/demo only.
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

const source = '# Invented heading\n\nHarbour cranes lift crates at dawn over the quay. Gulls circle the masts.\n';
const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
globalThis.fetch = async (url) => {
  const u = String(url);
  if (u === '/api/legend') return json(JSON.parse(readFileSync(join(dataDir, 'legend.json'), 'utf8')));
  if (u === '/api/genre') return json(JSON.parse(readFileSync(join(dataDir, 'genre.json'), 'utf8')));
  if (u === '/api/samples') return json({ mode: 'report', samples: ['report.md'] });
  if (u === '/api/sample/report.md') return new Response(source);
  if (u === '/api/corrections/report.md') return json([]);
  return json({ error: 'not found' }, 404);
};

const { demoState } = await import('../demo/app.js');
for (let i = 0; i < 300 && !(demoState.editor && /Loaded/.test(document.getElementById('status').textContent)); i += 1) {
  await new Promise((r) => setTimeout(r, 10));
}
const visible = (el) => { for (let e = el; e; e = e.parentElement) if (e.hidden) return false; return true; };

test('without a sidecar the legend, the controls and the provisional-label status line are shown, no list', () => {
  for (const id of ['overlay-btn', 'granularity-select', 'overlay-select', 'legend-panel']) {
    assert.ok(visible(document.getElementById(id)), `${id} shown`);
  }
  for (const sel of ['.legend > h2', '.legend > .provisional', '.inspector-mount']) {
    assert.ok(visible(document.querySelector(sel)), `${sel} shown`);
  }
  assert.match(document.getElementById('status').textContent, /provisional label/);
  assert.equal(document.querySelector('.placement-list'), null);
  assert.ok(document.getElementById('placement-limits').hidden);
});
