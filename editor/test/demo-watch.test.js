// AP-13 (page): the real demo/app.js asks for the open document's version (GET ETag) on focus and
// every `?watch=<ms>` while visible; a change shows "Changed on disk" with AP-12's Reload (clean
// document) or AP-12's two choices (unsaved edits), never a PUT. Server stubbed (jsdom), real
// timers with a short interval, synthetic text.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { setupDom } from './dom.js';

const WATCH = 80;
setupDom({ url: `http://localhost/?autosave=0&watch=${WATCH}` });
const demoDir = fileURLToPath(new URL('../demo/', import.meta.url));
const dataDir = fileURLToPath(new URL('../../examples/demo/', import.meta.url));
const html = readFileSync(join(demoDir, 'index.html'), 'utf8');
document.head.innerHTML = '<style id="legend-css"></style>';
document.body.innerHTML = /<body>([\s\S]*)<\/body>/.exec(html)[1].replace(/<script[\s\S]*?<\/script>/g, '');

const json = (body, status = 200, headers = {}) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json', ...headers } });
let text = '# Synthetic title A\n\nA made-up paragraph.\n';
const ROTEXT = 'A <span>inline</span> word.\n'; // unsupported construct: opens read-only
let disk = '"v0"';
let n = 0;
let failGet = false;
let getDelay = 0;
let putDelay = 0;
let inPut = 0;
/** @type {{ status: number }[]} */
const puts = [];
/** @type {{ during: boolean }[]} */
const gets = [];
let bGets = 0;
globalThis.fetch = async (url, init) => {
  const u = String(url);
  if (init?.method === 'PUT') {
    if (!u.startsWith('/api/sample/')) return json({ saved: 'a.md' });
    inPut += 1;
    try {
      if (putDelay) await new Promise((r) => setTimeout(r, putDelay));
      const ifMatch = new Headers(init.headers).get('if-match');
      if (ifMatch !== disk) { puts.push({ status: 409 }); return json({ error: 'not saved: a.md changed on disk' }, 409); }
      disk = `"v${++n}"`;
      text = String(init.body);
      puts.push({ status: 200 });
      return json({ saved: 'a.md', bytes: 1, version: disk }, 200, { etag: disk });
    } finally { inPut -= 1; }
  }
  if (u === '/api/legend') return json(JSON.parse(readFileSync(join(dataDir, 'legend.json'), 'utf8')));
  if (u === '/api/genre') return json(JSON.parse(readFileSync(join(dataDir, 'genre.json'), 'utf8')));
  if (u === '/api/samples') return json({ samples: ['a.md', 'b.md'] });
  if (u === '/api/sample/b.md') { bGets += 1; } if (u === '/api/sample/b.md') return new Response(ROTEXT, { headers: { etag: `"b${n}"` } });
  if (u === '/api/sample/a.md') {
    gets.push({ during: inPut > 0 });
    if (failGet) return json({ error: 'not found' }, 404);
    const [t, e] = [text, disk];
    if (getDelay) await new Promise((r) => setTimeout(r, getDelay));
    return new Response(t, { headers: { etag: e } });
  }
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
const focus = () => globalThis.dispatchEvent(new Event('focus'));
const outside = (t) => { text = t; disk = `"outside${++n}"`; };
const noticed = () => status() === 'Changed on disk';

test('an unchanged ETag on focus shows nothing; checks also run periodically', async () => {
  const before = gets.length;
  focus();
  await wait(WATCH * 3);
  assert.ok(gets.length >= before + 2, `focus and interval GETs (${gets.length - before})`);
  assert.ok(!noticed());
  assert.equal(buttons().length, 0);
  assert.equal(puts.length, 0);
});

test('a changed ETag on focus, clean document: "Changed on disk" with Reload, no PUT; an edit then gives the two choices', async () => {
  outside('# Outside one\n\nAnother writer.\n');
  focus();
  await wait(40);
  assert.ok(noticed(), status());
  assert.ok(reloadBtn(), 'reload button');
  assert.equal(overwriteBtn(), undefined);
  document.getElementById('save-btn').click();
  await wait(40);
  assert.equal(puts.length, 0, 'held until Reload');
  edit('Z');
  await wait(20);
  assert.ok(reloadBtn() && overwriteBtn(), 'AP-12 choices after an edit');
  assert.equal(puts.length, 0);
  reloadBtn().click();
  await waitLoaded();
  await wait(20);
  assert.equal(demoState.editor.getMarkdown(), text);
  assert.equal(buttons().length, 0);
});

test('with unsaved edits a change shows AP-12 choices at once and sends no PUT', async () => {
  edit('Q');
  outside('# Outside two\n\nAnother writer.\n');
  focus();
  await wait(40);
  assert.ok(reloadBtn() && overwriteBtn());
  assert.equal(puts.length, 0);
  reloadBtn().click();
  await waitLoaded();
  await wait(20);
});

test("the page's own save is not reported, nor a check that overlapped one", async () => {
  edit('S');
  document.getElementById('save-btn').click();
  await wait(40);
  assert.equal(puts.at(-1).status, 200);
  await wait(WATCH * 3);
  assert.ok(!noticed(), status());
  // A check starts with the old version, a save finishes before its answer: the answer is discarded.
  getDelay = 60;
  focus();
  await wait(10);
  edit('T');
  document.getElementById('save-btn').click();
  await wait(100);
  getDelay = 0;
  assert.equal(puts.at(-1).status, 200);
  assert.ok(!noticed(), status());
  assert.equal(buttons().length, 0);
});

test('no check overlaps a save', async () => {
  putDelay = 150;
  edit('U');
  document.getElementById('save-btn').click();
  await wait(10);
  focus();
  await wait(200);
  putDelay = 0;
  assert.deepEqual(gets.filter((g) => g.during), []);
  assert.ok(!noticed());
});

test('a failed GET shows no notice and the next check tries again', async () => {
  failGet = true;
  outside('# Outside three\n\nAnother writer.\n');
  focus();
  await wait(WATCH * 2);
  assert.ok(!noticed());
  assert.equal(buttons().length, 0);
  failGet = false;
  await wait(WATCH * 2);
  assert.ok(noticed(), status());
  reloadBtn().click();
  await waitLoaded();
  await wait(20);
});

test('a read-only document is never checked', async () => {
  const sel = document.getElementById('samples');
  sel.value = 'b.md';
  sel.dispatchEvent(new window.Event('change'));
  for (let i = 0; i < 300 && !(demoState.sample === 'b.md' && demoState.editor && /^Loaded/.test(status())); i += 1) await wait(10);
  assert.equal(demoState.editor.readOnly, true, status());
  const before = gets.length;
  const bBefore = bGets;
  n += 1; // b.md's ETag changes
  focus();
  await wait(WATCH * 3);
  assert.equal(gets.length, before, 'no GET of the old document after switching');
  assert.equal(bGets, bBefore, 'no GET of the read-only document');
  assert.ok(!noticed());
  sel.value = 'a.md';
  sel.dispatchEvent(new window.Event('change'));
  await wait(30);
  await waitLoaded();
});

test('?watch=0 makes no periodic GET', async () => {
  window.history.replaceState(null, '', '/?autosave=0&watch=0');
  await wait(WATCH * 2);
  const before = gets.length;
  await wait(WATCH * 4);
  assert.equal(gets.length, before);
});

