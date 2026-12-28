// AP-09 page side: source text that does not round-trip is not accepted by Rich view, the reason is
// in the status line, the typed text is kept, and Save does not send it. Server stubbed, so this
// tests the page alone. Synthetic text only.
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
const SRC = '# Synthetic title\n\nA made-up paragraph.\n';
document.head.innerHTML = '<style id="legend-css"></style>';
document.body.innerHTML = /<body>([\s\S]*)<\/body>/.exec(html)[1].replace(/<script[\s\S]*?<\/script>/g, '');

const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
/** @type {{ url: string, body: string }[]} */
const puts = [];
globalThis.fetch = async (url, init) => {
  const u = String(url);
  if (init?.method === 'PUT') { puts.push({ url: u, body: String(init.body) }); return json({ saved: 's.md', bytes: 1 }); }
  if (u === '/api/legend') return json(JSON.parse(readFileSync(join(dataDir, 'legend.json'), 'utf8')));
  if (u === '/api/genre') return json(JSON.parse(readFileSync(join(dataDir, 'genre.json'), 'utf8')));
  if (u === '/api/samples') return json({ samples: ['s.md'] });
  if (u === '/api/sample/s.md') return new Response(SRC);
  if (u === '/api/corrections/s.md') return json([]);
  return json({ error: 'not found' }, 404);
};

const { demoState } = await import('../demo/app.js');
for (let i = 0; i < 300 && !demoState.editor; i += 1) await new Promise((r) => setTimeout(r, 10));

const ta = () => /** @type {HTMLTextAreaElement} */ (document.querySelector('textarea.md-source'));
const status = () => document.getElementById('status');

test('source text that does not round-trip: Rich view refuses, text kept, Save sends nothing', async () => {
  assert.equal(demoState.editor.readOnly, false);
  document.getElementById('source-btn').click();
  assert.equal(demoState.editor.isSourceView(), true);
  const bad = 'A <span>inline</span> word.\n';
  ta().value = bad;
  document.getElementById('source-btn').click(); // "Rich view"
  assert.equal(demoState.editor.isSourceView(), true, 'stays in source view');
  assert.equal(ta().value, bad, 'typed text kept');
  assert.match(status().textContent, /Cannot leave source view/);
  document.getElementById('save-btn').click();
  for (let i = 0; i < 50; i += 1) await new Promise((r) => setTimeout(r, 10));
  assert.deepEqual(puts.filter((p) => p.url.startsWith('/api/sample/')), [], 'no PUT of the text');
  assert.match(status().textContent, /does not round-trip|read-only|not saved/i);
  assert.equal(ta().value, bad);
});
