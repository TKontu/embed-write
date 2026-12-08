// AP-11 (page): the real demo/app.js keeps the version GET gave and sends it as If-Match; on a 409
// the status says the file changed on disk and was not saved, the text stays, the document stays
// unsaved, and the next autosave is held (AP-12: no PUT) with no uncaught error. Server stubbed (jsdom).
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
const TEXT = '# Synthetic title A\n\nA made-up paragraph.\n';
document.head.innerHTML = '<style id="legend-css"></style>';
document.body.innerHTML = /<body>([\s\S]*)<\/body>/.exec(html)[1].replace(/<script[\s\S]*?<\/script>/g, '');

const json = (body, status = 200, headers = {}) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json', ...headers } });
let disk = '"v0"';
let n = 0;
/** @type {{ ifMatch: string | null, body: string, status: number }[]} */
const puts = [];
const uncaught = [];
process.on('unhandledRejection', (e) => uncaught.push(e));
globalThis.fetch = async (url, init) => {
  const u = String(url);
  if (init?.method === 'PUT') {
    if (!u.startsWith('/api/sample/')) return json({ saved: 'a.md' });
    const ifMatch = new Headers(init.headers).get('if-match');
    if (ifMatch !== disk) { puts.push({ ifMatch, body: String(init.body), status: 409 }); return json({ error: 'not saved: a.md changed on disk after it was opened; reload it to see that change' }, 409); }
    disk = `"v${++n}"`;
    puts.push({ ifMatch, body: String(init.body), status: 200 });
    return json({ saved: 'a.md', bytes: 1, version: disk }, 200, { etag: disk });
  }
  if (u === '/api/legend') return json(JSON.parse(readFileSync(join(dataDir, 'legend.json'), 'utf8')));
  if (u === '/api/genre') return json(JSON.parse(readFileSync(join(dataDir, 'genre.json'), 'utf8')));
  if (u === '/api/samples') return json({ samples: ['a.md'] });
  if (u === '/api/sample/a.md') return new Response(TEXT, { headers: { etag: disk } });
  if (u.startsWith('/api/corrections/')) return json([]);
  return json({ error: 'not found' }, 404);
};

const { demoState } = await import('../demo/app.js');
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
for (let i = 0; i < 300 && !(demoState.editor && /^Loaded/.test(document.getElementById('status').textContent)); i += 1) await wait(10);
const status = () => document.getElementById('status').textContent;
const edit = (text) => { const v = demoState.editor.view; v.dispatch(v.state.tr.insertText(text, 1)); };

test('two saves in a row send the version each time and both succeed', async () => {
  edit('A');
  document.getElementById('save-btn').click();
  await wait(50);
  edit('B');
  document.getElementById('save-btn').click();
  await wait(50);
  assert.deepEqual(puts.map((p) => [p.ifMatch, p.status]), [['"v0"', 200], ['"v1"', 200]]);
  await wait(DELAY * 3);
});

test('a 409 says the file changed on disk and was not saved; text kept, still unsaved; autosave held', async () => {
  puts.length = 0;
  disk = '"outside"';
  edit('C');
  const typed = demoState.editor.getMarkdown();
  document.getElementById('save-btn').click();
  await wait(50);
  assert.equal(puts.at(-1).status, 409);
  assert.match(status(), /changed on disk/i);
  assert.match(status(), /not saved/i);
  assert.equal(demoState.editor.getMarkdown(), typed);
  edit('D');
  const typed2 = demoState.editor.getMarkdown();
  const count = puts.length;
  await wait(DELAY * 3);
  // AP-12: the autosave is held until Reload or Overwrite is chosen, so it sends no PUT that can only be refused.
  assert.equal(puts.length, count);
  assert.match(status(), /autosave failed.*changed on disk/i);
  assert.equal(demoState.editor.getMarkdown(), typed2);
  assert.deepEqual(uncaught, []);
});
