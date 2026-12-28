// ED-05 (demo): the thin demo page autosaves through the same path as Save (PUT /api/sample/<name>)
// after the user pauses; the status line says unsaved / saved / autosave failed. AP-08/AP-09 guards
// still hold. Server stubbed; synthetic text only. `?autosave=150` shortens the pause for the test.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { setupDom } from './dom.js';

const DELAY = 150;
setupDom({ url: `http://localhost/?autosave=${DELAY}` });
const demoDir = fileURLToPath(new URL('../demo/', import.meta.url));
const dataDir = fileURLToPath(new URL('../../examples/demo/', import.meta.url));
const html = readFileSync(join(demoDir, 'index.html'), 'utf8');
const TEXTS = {
  'a.md': '# Synthetic title A\n\nA made-up paragraph.\n',
  'b.md': '# Synthetic title B\n\nAnother made-up paragraph.\n',
  'ro.md': 'A <span>inline</span> word.\n', // unsupported construct: opens read-only
};
document.head.innerHTML = '<style id="legend-css"></style>';
document.body.innerHTML = /<body>([\s\S]*)<\/body>/.exec(html)[1].replace(/<script[\s\S]*?<\/script>/g, '');

const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
/** @type {{ url: string, body: string }[]} */
let puts = [];
/** every PUT since start, never cleared by open() */
const allPuts = [];
let failNext = 0;
let putDelay = 0;
let inflight = 0;
let maxInflight = 0;
globalThis.fetch = async (url, init) => {
  const u = String(url);
  if (init?.method === 'PUT') {
    inflight += 1; maxInflight = Math.max(maxInflight, inflight);
    try {
      if (putDelay) await new Promise((r) => setTimeout(r, putDelay));
      if (u.startsWith('/api/sample/') && failNext > 0) { failNext -= 1; return new Response('disk full', { status: 500 }); }
      puts.push({ url: u, body: String(init.body) });
      allPuts.push({ url: u, body: String(init.body) });
      return json({ saved: decodeURIComponent(u.split('/').pop()), bytes: 1 });
    } finally { inflight -= 1; }
  }
  if (u === '/api/legend') return json(JSON.parse(readFileSync(join(dataDir, 'legend.json'), 'utf8')));
  if (u === '/api/genre') return json(JSON.parse(readFileSync(join(dataDir, 'genre.json'), 'utf8')));
  if (u === '/api/samples') return json({ samples: Object.keys(TEXTS) });
  const m = /^\/api\/sample\/(.+)$/.exec(u);
  if (m && TEXTS[decodeURIComponent(m[1])]) return new Response(TEXTS[decodeURIComponent(m[1])]);
  if (u.startsWith('/api/corrections/')) return json([]);
  return json({ error: 'not found' }, 404);
};

const { demoState } = await import('../demo/app.js');
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
for (let i = 0; i < 300 && !demoState.editor; i += 1) await wait(10);

const status = () => document.getElementById('status').textContent;
const samplePuts = () => puts.filter((p) => p.url.startsWith('/api/sample/'));
const edit = (text) => { const v = demoState.editor.view; v.dispatch(v.state.tr.insertText(text, 1)); };
async function open(name) {
  const sel = /** @type {HTMLSelectElement} */ (document.getElementById('samples'));
  sel.value = name;
  sel.dispatchEvent(new window.Event('change'));
  for (let i = 0; i < 300 && !(demoState.sample === name && demoState.editor && /^Loaded/.test(status())); i += 1) await wait(10);
  await wait(DELAY * 2);
  puts = [];
}

test('(a) an edit then the pause sends exactly one PUT with the Markdown; several edits within it send one', async () => {
  await open('a.md');
  edit('X');
  assert.match(status(), /unsaved/i);
  assert.equal(samplePuts().length, 0, 'nothing before the pause');
  await wait(DELAY * 3);
  assert.equal(samplePuts().length, 1);
  assert.equal(samplePuts()[0].url, '/api/sample/a.md');
  assert.equal(samplePuts()[0].body, demoState.editor.getMarkdown());
  assert.match(status(), /^Saved/);
  puts = [];
  for (const ch of 'YZW') { edit(ch); await wait(DELAY / 3); }
  await wait(DELAY * 3);
  assert.equal(samplePuts().length, 1);
  assert.equal(samplePuts()[0].body, demoState.editor.getMarkdown());
  assert.match(samplePuts()[0].body, /WZYX/);
});

test('(b) text that does not round-trip is never autosaved and the status says why', async () => {
  await open('a.md');
  document.getElementById('source-btn').click();
  const ta = /** @type {HTMLTextAreaElement} */ (document.querySelector('textarea.md-source'));
  ta.value = 'A <span>inline</span> word.\n';
  ta.dispatchEvent(new window.Event('input', { bubbles: true }));
  await wait(DELAY * 3);
  assert.equal(samplePuts().length, 0);
  assert.match(status(), /autosave failed.*round-trip/i);
  ta.value = TEXTS['a.md'];
  ta.dispatchEvent(new window.Event('input', { bubbles: true }));
  document.getElementById('source-btn').click();
  await wait(DELAY * 3);
});

test('(b) a read-only document is never autosaved and the status says why', async () => {
  await open('ro.md');
  assert.equal(demoState.editor.readOnly, true);
  const ta = document.querySelector('textarea.md-source');
  if (ta) { ta.value += 'more'; ta.dispatchEvent(new window.Event('input', { bubbles: true })); }
  else edit('X');
  await wait(DELAY * 3);
  assert.equal(samplePuts().length, 0);
  assert.match(status(), /read-only/i);
});

test('(c) a failed PUT leaves the state dirty and says autosave failed; the next edit retries', async () => {
  await open('a.md');
  failNext = 1;
  edit('F');
  await wait(DELAY * 3);
  assert.equal(samplePuts().length, 0);
  assert.match(status(), /autosave failed/i);
  edit('G');
  await wait(DELAY * 3);
  assert.equal(samplePuts().length, 1);
  assert.match(samplePuts()[0].body, /GF/);
  assert.match(status(), /^Saved/);
});

test('(d) autosave never runs concurrently with a manual Save', async () => {
  await open('a.md');
  putDelay = DELAY * 2; maxInflight = 0;
  edit('M');
  document.getElementById('save-btn').click();
  edit('N');
  await wait(DELAY * 12);
  putDelay = 0;
  assert.equal(maxInflight, 1, 'one PUT at a time');
  const last = samplePuts().at(-1);
  assert.equal(last.body, demoState.editor.getMarkdown(), 'the later edit is saved too');
});

test('(e) switching sample does not save the old text into the new file', async () => {
  await open('a.md');
  edit('OLD');
  const pending = demoState.editor.getMarkdown();
  const mark = allPuts.length;
  await open('b.md');
  assert.ok(allPuts.slice(mark).some((p) => p.url === '/api/sample/a.md' && p.body === pending), 'the old pending text reaches the old file');
  edit('');
  await wait(DELAY * 3);
  const all = puts;
  assert.ok(!all.some((p) => p.url === '/api/sample/b.md' && /OLD/.test(p.body)), 'no old text in b.md');
  assert.ok(!all.some((p) => p.url === '/api/sample/b.md'), 'b.md unchanged, so not written');
});

test('(f) edit, manual Save, pause: exactly one PUT in total', async () => {
  await open('a.md');
  edit('S');
  document.getElementById('save-btn').click();
  await wait(DELAY * 4);
  assert.equal(samplePuts().length, 1);
  assert.equal(samplePuts()[0].body, demoState.editor.getMarkdown());
});
