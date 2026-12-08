// AP-12 (page): after a 409 the real demo/app.js offers Reload / Overwrite, sends no PUT until one
// is taken, and either choice leads on without the picker. Server stubbed (jsdom); synthetic text.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { setupDom } from './dom.js';

const DELAY = 100;
setupDom({ url: `http://localhost/?autosave=${DELAY}` });
const demoDir = fileURLToPath(new URL('../demo/', import.meta.url));
const dataDir = fileURLToPath(new URL('../../examples/demo/', import.meta.url));
const html = readFileSync(join(demoDir, 'index.html'), 'utf8');
document.head.innerHTML = '<style id="legend-css"></style>';
document.body.innerHTML = /<body>([\s\S]*)<\/body>/.exec(html)[1].replace(/<script[\s\S]*?<\/script>/g, '');

const json = (body, status = 200, headers = {}) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json', ...headers } });
let text = '# Synthetic title A\n\nA made-up paragraph.\n';
let disk = '"v0"';
let n = 0;
let forced409 = false;
/** @type {{ ifMatch: string | null, body: string, status: number }[]} */
const puts = [];
const gets = [];
const uncaught = [];
process.on('unhandledRejection', (e) => uncaught.push(e));
process.on('uncaughtException', (e) => uncaught.push(e));
globalThis.fetch = async (url, init) => {
  const u = String(url);
  if (init?.method === 'PUT') {
    if (!u.startsWith('/api/sample/')) return json({ saved: 'a.md' });
    const ifMatch = new Headers(init.headers).get('if-match');
    if (forced409 || ifMatch !== disk) { puts.push({ ifMatch, body: String(init.body), status: 409 }); return json({ error: 'not saved: a.md changed on disk after it was opened; reload it to see that change' }, 409); }
    disk = `"v${++n}"`;
    text = String(init.body);
    puts.push({ ifMatch, body: String(init.body), status: 200 });
    return json({ saved: 'a.md', bytes: 1, version: disk }, 200, { etag: disk });
  }
  if (u === '/api/legend') return json(JSON.parse(readFileSync(join(dataDir, 'legend.json'), 'utf8')));
  if (u === '/api/genre') return json(JSON.parse(readFileSync(join(dataDir, 'genre.json'), 'utf8')));
  if (u === '/api/samples') return json({ samples: ['a.md'] });
  if (u === '/api/sample/a.md') { gets.push(u); return new Response(text, { headers: { etag: disk } }); }
  if (u.startsWith('/api/corrections/')) return json([]);
  return json({ error: 'not found' }, 404);
};

const { demoState } = await import('../demo/app.js');
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const status = () => document.getElementById('status').textContent;
const waitLoaded = async () => { for (let i = 0; i < 300 && !(demoState.editor && /^Loaded/.test(status())); i += 1) await wait(10); };
await waitLoaded();
const edit = (s) => { const v = demoState.editor.view; v.dispatch(v.state.tr.insertText(s, 1)); };
const buttons = () => [...document.querySelectorAll('button')].filter((b) => /^(Reload from disk|Overwrite with my text)/.test(b.textContent));
const reloadBtn = () => buttons().find((b) => b.textContent === 'Reload from disk (discards my text)');
const overwriteBtn = () => buttons().find((b) => b.textContent === 'Overwrite with my text (discards the change on disk)');

/** Another writer changes the file; the page types and is refused once. */
async function refuse(outside) {
  text = outside;
  disk = `"outside${++n}"`;
  edit('X');
  document.getElementById('save-btn').click();
  await wait(50);
  assert.equal(puts.at(-1).status, 409);
}

test('(a) after a 409: the two choices, no PUT from autosave or Save until one is taken', async () => {
  await refuse('# Outside one\n\nAnother writer.\n');
  assert.ok(reloadBtn(), 'reload button');
  assert.ok(overwriteBtn(), 'overwrite button');
  assert.equal(reloadBtn().tagName, 'BUTTON');
  const count = puts.length;
  for (let i = 0; i < 3; i += 1) { edit('Y'); await wait(DELAY * 3); }
  document.getElementById('save-btn').click();
  await wait(50);
  assert.equal(puts.length, count, 'no PUT while the choice is open');
  assert.match(status(), /changed on disk/i);
  assert.equal(buttons().length, 2);
});

test('(b) Reload: the file\'s text, buttons gone, saved; the next edit autosaves once with the reloaded version', async () => {
  reloadBtn().click();
  await waitLoaded();
  await wait(50);
  assert.equal(demoState.editor.getMarkdown(), '# Outside one\n\nAnother writer.\n');
  assert.equal(buttons().length, 0);
  assert.match(status(), /^Loaded/);
  const count = puts.length;
  const reloaded = disk;
  edit('Z');
  await wait(DELAY * 4);
  assert.equal(puts.length, count + 1);
  assert.equal(puts.at(-1).ifMatch, reloaded);
  assert.equal(puts.at(-1).status, 200);
});

test('(c) Overwrite: one GET then one PUT with the present version; on success buttons gone, saved', async () => {
  await refuse('# Outside two\n\nAnother writer again.\n');
  const typed = demoState.editor.getMarkdown();
  const g = gets.length, p = puts.length;
  const present = disk;
  overwriteBtn().click();
  await wait(100);
  assert.equal(gets.length, g + 1);
  assert.equal(puts.length, p + 1);
  assert.equal(puts.at(-1).ifMatch, present);
  assert.equal(puts.at(-1).status, 200);
  assert.equal(text, typed);
  assert.equal(buttons().length, 0);
  assert.match(status(), /^Saved/);
  assert.equal(demoState.editor.getMarkdown(), typed);
  await wait(DELAY * 3);
  assert.equal(puts.length, p + 1, 'no further PUT for the same text');
});

test('(c) Overwrite answered 409 again: the buttons stay and the typed text is unchanged', async () => {
  await refuse('# Outside three\n\nYet another.\n');
  const typed = demoState.editor.getMarkdown();
  forced409 = true;
  overwriteBtn().click();
  await wait(100);
  forced409 = false;
  assert.equal(puts.at(-1).status, 409);
  assert.equal(buttons().length, 2);
  assert.equal(demoState.editor.getMarkdown(), typed);
  const count = puts.length;
  edit('W');
  await wait(DELAY * 3);
  assert.equal(puts.length, count, 'still held');
  assert.deepEqual(uncaught, []);
});
