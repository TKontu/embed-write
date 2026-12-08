// AP-14: the real demo/app.js remembers recent documents in localStorage (`embed-write.recent`,
// newest first, at most 5, no duplicates); on start it opens the newest still-listed name and lists
// recorded names first. Server stubbed (jsdom), synthetic names; each "reload" is a fresh import of
// the page into a fresh body with the same storage.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { setupDom } from './dom.js';

setupDom({ url: 'http://localhost/?autosave=0' });
const demoDir = fileURLToPath(new URL('../demo/', import.meta.url));
const dataDir = fileURLToPath(new URL('../../examples/demo/', import.meta.url));
const html = readFileSync(join(demoDir, 'index.html'), 'utf8');
const body = /<body>([\s\S]*)<\/body>/.exec(html)[1].replace(/<script[\s\S]*?<\/script>/g, '');
const KEY = 'embed-write.recent';

const json = (b, status = 200) => new Response(JSON.stringify(b), { status, headers: { 'content-type': 'application/json' } });
let listed = ['s1.md', 's2.md', 's3.md', 's4.md', 's5.md', 's6.md', 's7.md'];
globalThis.fetch = async (url) => {
  const u = String(url);
  if (u === '/api/legend') return json(JSON.parse(readFileSync(join(dataDir, 'legend.json'), 'utf8')));
  if (u === '/api/genre') return json(JSON.parse(readFileSync(join(dataDir, 'genre.json'), 'utf8')));
  if (u === '/api/samples') return json({ samples: listed });
  const m = /^\/api\/sample\/(.+)$/.exec(u);
  if (m) return new Response(`# Synthetic ${decodeURIComponent(m[1])}\n\nA made-up paragraph.\n`, { headers: { etag: '"v1"' } });
  if (u.startsWith('/api/corrections/')) return json([]);
  return json({ error: 'not found' }, 404);
};

/** A Storage-like map; `throws` makes every call throw (private mode). */
const memory = () => {
  const m = new Map();
  return { m, getItem: (k) => (m.has(k) ? m.get(k) : null), setItem: (k, v) => { m.set(k, String(v)); }, removeItem: (k) => { m.delete(k); } };
};
const setStorage = (s) => Object.defineProperty(globalThis, 'localStorage', { configurable: true, get: () => s });
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const status = () => document.getElementById('status').textContent;
let n = 0;
let app;
const waitLoaded = async (name) => {
  for (let i = 0; i < 300 && !(app.demoState.editor && /^Loaded/.test(status()) && (!name || app.demoState.sample === name)); i += 1) await wait(10);
  assert.match(status(), /^Loaded/);
};
/** Start (or reload) the page. */
const boot = async () => {
  document.head.innerHTML = '<style id="legend-css"></style>';
  document.body.innerHTML = body;
  app = await import(`../demo/app.js?boot=${++n}`);
  await waitLoaded();
};
const open = async (name) => {
  const sel = document.getElementById('samples');
  sel.value = name;
  sel.dispatchEvent(new window.Event('change'));
  await waitLoaded(name);
};
const record = (s) => JSON.parse(s.getItem(KEY));
const options = () => [...document.getElementById('samples').options].map((o) => o.value);

test('opening three documents records them newest first; a sixth drops the oldest; reopening moves to the front', async () => {
  const s = memory();
  setStorage(s);
  await boot();
  assert.equal(app.demoState.sample, 's1.md', 'empty record: first listed, as now');
  await open('s2.md');
  await open('s3.md');
  assert.deepEqual(record(s), ['s3.md', 's2.md', 's1.md']);
  await open('s4.md');
  await open('s5.md');
  await open('s6.md');
  assert.deepEqual(record(s), ['s6.md', 's5.md', 's4.md', 's3.md', 's2.md']);
  await open('s4.md');
  assert.deepEqual(record(s), ['s4.md', 's6.md', 's5.md', 's3.md', 's2.md']);
});

test('a reload opens the last document and lists recorded names first, then the server order', async () => {
  const s = memory();
  s.setItem(KEY, JSON.stringify(['s3.md', 's6.md']));
  setStorage(s);
  await boot();
  assert.equal(app.demoState.sample, 's3.md');
  assert.deepEqual(options(), ['s3.md', 's6.md', 's1.md', 's2.md', 's4.md', 's5.md', 's7.md']);
  await open('s2.md');
  await boot();
  assert.equal(app.demoState.sample, 's2.md');
  assert.deepEqual(options().slice(0, 3), ['s2.md', 's3.md', 's6.md']);
});

test('a recorded name the server no longer lists is skipped and dropped', async () => {
  const s = memory();
  s.setItem(KEY, JSON.stringify(['gone.md', 's5.md', 'also-gone.md', 's1.md']));
  setStorage(s);
  await boot();
  assert.equal(app.demoState.sample, 's5.md');
  assert.deepEqual(record(s), ['s5.md', 's1.md']);
  assert.deepEqual(options(), ['s5.md', 's1.md', 's2.md', 's3.md', 's4.md', 's6.md', 's7.md']);
});

for (const [label, value] of [['unreadable JSON', '{not json'], ['a non-list', '{"a":1}'], ['a list of non-names', '[1,null]']]) {
  test(`storage holding ${label} is treated as empty`, async () => {
    const s = memory();
    s.setItem(KEY, value);
    setStorage(s);
    await boot();
    assert.equal(app.demoState.sample, 's1.md');
    assert.deepEqual(options(), listed);
    assert.deepEqual(record(s), ['s1.md']);
  });
}

test('storage that throws (private mode) behaves as now', async () => {
  const boom = () => { throw new Error('SecurityError'); };
  setStorage({ getItem: boom, setItem: boom, removeItem: boom });
  await boot();
  assert.equal(app.demoState.sample, 's1.md');
  assert.deepEqual(options(), listed);
  await open('s2.md');
  Object.defineProperty(globalThis, 'localStorage', { configurable: true, get: boom });
  await boot();
  assert.equal(app.demoState.sample, 's1.md');
  await open('s3.md');
  assert.equal(app.demoState.sample, 's3.md');
});
