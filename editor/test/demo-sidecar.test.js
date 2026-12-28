// AP-07/AP-08 through the real path: the demo page (index.html, app.js) in jsdom, and the demo
// server's own read and write over HTTP on loopback, on a temporary folder of synthetic files.
import { test, after, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { request } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { setupDom } from './dom.js';

const w = setupDom();
const { startServer } = await import('../demo/server.js');
const { createEditor } = await import('../src/index.js');
const { buildSidecar, parseMarkdown, parseSidecar, serializeSidecar } = await import('docmodel');

const SRC = `# Synthetic title

First made-up paragraph.

Second made-up paragraph.

- item one
- item two

> quoted line

| a | b |
| --- | --- |
| 1 | 2 |
`;
const BAD = 'A <span>inline</span> word.\n';
const dir = mkdtempSync(join(tmpdir(), 'demo-sidecar-'));
const file = (name) => join(dir, name);
const side = (name) => file(`${name}.stw.json`);
writeFileSync(file('s.md'), SRC);
writeFileSync(file('unsupported.md'), BAD);

const run = await startServer({ dir, port: 0 });
after(async () => { await run.close(); rmSync(dir, { recursive: true, force: true }); });

const html = readFileSync(fileURLToPath(new URL('../demo/index.html', import.meta.url)), 'utf8');
document.head.innerHTML = '<style id="legend-css"></style>';
document.body.innerHTML = /<body>([\s\S]*)<\/body>/.exec(html)[1].replace(/<script[\s\S]*?<\/script>/g, '');

const httpFetch = globalThis.fetch;
/** @type {string[]} */
let puts = [];
/** @type {((url: string, init?: any) => Promise<Response> | null) | null} */
let intercept = null;
globalThis.fetch = (url, init) => {
  if (init?.method === 'PUT') puts.push(String(url));
  return intercept?.(String(url), init) ?? httpFetch(new URL(String(url), run.url), init);
};

const el = (id) => /** @type {any} */ (document.getElementById(id));
const status = () => el('status').textContent;
const until = async (what, ok) => {
  for (let i = 0; i < 500; i += 1) { if (ok()) return; await new Promise((r) => setTimeout(r, 10)); }
  assert.fail(`timed out: ${what}; status: ${status()}`);
};
const { demoState } = await import('../demo/app.js');
await until('first load', () => demoState.editor && /^Loaded/.test(status()));

async function open(name) {
  const before = demoState.editor;
  el('samples').value = name;
  el('samples').dispatchEvent(new w.Event('change'));
  await until(`load ${name}`, () => demoState.editor && demoState.editor !== before && status().startsWith(`Loaded ${name}`));
  return demoState.editor;
}
async function save(expected = /^Saved s\.md \(\d+ bytes\)/) {
  el('status').textContent = '';
  el('save-btn').click();
  await until('save', () => /^Save|^Text/.test(status()) && !el('save-btn').disabled);
  assert.match(status(), expected);
}
const ids = (doc) => { const o = []; doc.descendants((n) => { if ('id' in n.attrs) o.push(n.attrs.id); }); return o; };
const pageIds = () => ids(demoState.editor.view.state.doc);
const kept = (a, b) => a.filter((x, i) => x != null && x === b[i]).length;
const at = (doc, k) => { let p = 0; for (let i = 0; i < k; i++) p += doc.child(i).nodeSize; return p; };
/** The sidecar on disk lists exactly the blocks of the Markdown on disk. */
function assertDescribes(name) {
  const shape = (nodes) => nodes.map(({ path, hash, type }) => ({ path, hash, type }));
  const doc = parseMarkdown(readFileSync(file(name), 'utf8'));
  let n = 0;
  const withIds = JSON.parse(JSON.stringify(doc.toJSON()), (k, v) => (v && typeof v === 'object' && 'id' in v ? { ...v, id: `t${n++}` } : v));
  assert.deepEqual(shape(parseSidecar(readFileSync(side(name), 'utf8')).nodes), shape(buildSidecar(doc.type.schema.nodeFromJSON(withIds)).nodes));
}

beforeEach(() => {
  intercept = null;
  puts = [];
  for (const n of readdirSync(dir)) if (n.startsWith('s.md')) rmSync(file(n), { recursive: true, force: true });
  writeFileSync(file('s.md'), SRC);
});

const EDITS = {
  unedited: [17, () => {}],
  'one paragraph edited': [17, (v) => v.dispatch(v.state.tr.insertText('Changed. ', at(v.state.doc, 1) + 1))],
  'one paragraph inserted': [18, (v) => v.dispatch(v.state.tr.insert(at(v.state.doc, 2),
    v.state.schema.node('paragraph', null, v.state.schema.text('Inserted made-up paragraph.'))))],
};
for (const [name, [blocks, edit]] of Object.entries(EDITS)) {
  test(`R313 id probe, ${name}: ${blocks}/${blocks} ids after save and reopen`, async () => {
    const ed = await open('s.md');
    assert.equal(existsSync(side('s.md')), false, 'no sidecar: the file still opens');
    edit(ed.view);
    const before = pageIds();
    assert.equal(before.length, blocks);
    await save();
    assert.deepEqual(puts, ['/api/sample/s.md', '/api/sidecar/s.md'], 'the text is written first');
    assertDescribes('s.md');
    await open('s.md');
    assert.equal(kept(before, pageIds()), blocks);
    // The ids are in the first state, before any transaction (the page sends one after load).
    const root = document.body.appendChild(document.createElement('div'));
    const fresh = await createEditor({ root,
      markdown: await (await fetch('/api/sample/s.md')).text(), sidecar: await (await fetch('/api/sidecar/s.md')).text() });
    try { assert.equal(kept(before, ids(fresh.view.state.doc)), blocks); } finally { await fresh.destroy(); root.remove(); }
  });
}

test('an empty paragraph, which Markdown cannot hold, does not shift the saved paths', async () => {
  const { view } = await open('s.md');
  view.dispatch(view.state.tr.insert(0, view.state.schema.node('paragraph')));
  const before = pageIds();
  await save();
  assertDescribes('s.md');
  await open('s.md');
  assert.deepEqual(pageIds(), before.slice(1));
});

test('genre, links and provenance are kept as recorded, also for a block that is gone', async () => {
  await open('s.md');
  const [title, , second] = pageIds();
  await save();
  const recorded = {
    genre: { genre: 'made-up', genre_version: 2, genre_hash: 'a'.repeat(64) },
    links: [{ node: second, from: 0, to: 6, sources: ['s1'] }, { node: title, from: 0, to: 3, sources: ['s2'] }],
    provenance: [{ node: second, kind: 'machine', run: 'r1' }],
  };
  writeFileSync(side('s.md'), serializeSidecar({ ...parseSidecar(readFileSync(side('s.md'), 'utf8')), ...recorded }));
  const { view } = await open('s.md');
  const p = at(view.state.doc, 2);
  view.dispatch(view.state.tr.delete(p, p + view.state.doc.child(2).nodeSize));
  await save();
  const { version, nodes, ...rest } = parseSidecar(readFileSync(side('s.md'), 'utf8'));
  assert.deepEqual(rest, recorded);
  assert.ok(!nodes.some((n) => n.id === second));
  assert.ok(nodes.some((n) => n.id === title));
});

test('save from source view: the sidecar describes the saved text, and the ids stay after going back', async () => {
  const ed = await open('s.md');
  const before = pageIds();
  ed.showSource();
  const ta = document.querySelector('textarea.md-source');
  ta.value = SRC.replace('Second made-up', 'New in source.\n\nSecond made-up');
  await save();
  assert.equal(readFileSync(file('s.md'), 'utf8'), ta.value);
  assertDescribes('s.md');
  const onDisk = parseSidecar(readFileSync(side('s.md'), 'utf8')).nodes.map((n) => n.id);
  assert.deepEqual(onDisk.filter((id) => before.includes(id)), before, 'old blocks keep their ids');
  ed.showRich();
  assert.deepEqual(pageIds(), onDisk, 'the rich view has the ids that were saved');
  await open('s.md');
  assert.deepEqual(pageIds(), onDisk);
});

test('AP-09: source text that cannot be parsed is not saved; file, sidecar and typed text stay', async () => {
  const ed = await open('s.md');
  await save();
  const old = readFileSync(side('s.md'), 'utf8');
  const before = readFileSync(file('s.md'), 'utf8');
  ed.showSource();
  document.querySelector('textarea.md-source').value = BAD;
  await save(/^Save failed: the source text does not round-trip/);
  assert.equal(el('status').dataset.bad, '1');
  assert.equal(document.querySelector('textarea.md-source').value, BAD);
  assert.equal(readFileSync(file('s.md'), 'utf8'), before);
  assert.equal(readFileSync(side('s.md'), 'utf8'), old);
});

for (const [name, text] of [['malformed', '{"version": 1, "nodes": ['], ['unsupported version', '{"version": 2, "nodes": []}\n']]) {
  test(`${name} sidecar: the text opens with a warning, and a save keeps a copy of the bad file`, async () => {
    writeFileSync(side('s.md'), text);
    writeFileSync(`${side('s.md')}.bad-1`, 'an earlier copy');
    const ed = await open('s.md');
    assert.equal(ed.readOnly, false);
    assert.equal(ed.getMarkdown(), SRC);
    assert.equal(pageIds().filter(Boolean).length, 17);
    assert.equal(el('doc-warning').hidden, false);
    assert.match(el('doc-warning').textContent, /block ids/i);
    assert.equal(readFileSync(side('s.md'), 'utf8'), text, 'opening writes nothing');
    const before = pageIds();
    await save(/^Saved s\.md .*s\.md\.stw\.json\.bad-2/);
    assert.equal(readFileSync(`${side('s.md')}.bad-1`, 'utf8'), 'an earlier copy');
    assert.equal(readFileSync(`${side('s.md')}.bad-2`, 'utf8'), text);
    await open('s.md');
    assert.deepEqual(pageIds(), before);
    assert.equal(el('doc-warning').hidden, true);
  });
}

test('a failing sidecar write is reported and the text is saved', async () => {
  const { view } = await open('s.md');
  view.dispatch(view.state.tr.insertText('Changed. ', at(view.state.doc, 1) + 1));
  mkdirSync(side('s.md')); // a real write error in the server
  await save(/^Text of s\.md saved .*block ids were not saved/);
  assert.equal(el('status').dataset.bad, '1');
  assert.match(readFileSync(file('s.md'), 'utf8'), /Changed\. First/);
  assert.deepEqual(readdirSync(dir).filter((n) => n.endsWith('.tmp')), []);
  rmSync(side('s.md'), { recursive: true });
  await save(); // a second Save repairs it
  assertDescribes('s.md');
});

test('a failing text write leaves the sidecar alone', async () => {
  await open('s.md');
  await save();
  puts = [];
  intercept = (url, init) => (init?.method === 'PUT' && url.startsWith('/api/sample/') ? Promise.resolve(new Response('no', { status: 500 })) : null);
  await save(/^Save failed: HTTP 500/);
  assert.deepEqual(puts, ['/api/sample/s.md']);
});

test('a sidecar that could not be read is not replaced by one with new ids', async () => {
  await open('s.md');
  await save();
  const old = readFileSync(side('s.md'), 'utf8');
  intercept = (url, init) => (!init && url.startsWith('/api/sidecar/') ? Promise.resolve(new Response('no', { status: 500 })) : null);
  await open('s.md');
  assert.equal(el('doc-warning').hidden, false);
  await save(/^Text of s\.md saved .*block ids were not saved/);
  assert.equal(readFileSync(side('s.md'), 'utf8'), old);
});

test('unsupported document in the page: warning, Save disabled and refused, then an editable one works', async () => {
  const ed = await open('unsupported.md');
  assert.equal(ed.readOnly, true);
  assert.equal(el('doc-warning').hidden, false);
  assert.match(el('doc-warning').textContent, /read-only/);
  assert.equal(document.querySelector('textarea.md-source').value, BAD);
  assert.equal(el('save-btn').disabled, true);
  el('source-btn').click();
  document.dispatchEvent(new w.KeyboardEvent('keydown', { key: 'M', ctrlKey: true, shiftKey: true, bubbles: true }));
  assert.equal(ed.isSourceView(), true);
  puts = [];
  el('save-btn').disabled = false; // past the button: the save function itself refuses
  el('save-btn').click();
  await until('refusal', () => /^Not saved/.test(status()));
  assert.deepEqual(puts, []);
  assert.equal(readFileSync(file('unsupported.md'), 'utf8'), BAD);
  assert.equal(existsSync(side('unsupported.md')), false);
  await open('s.md');
  assert.equal(el('save-btn').disabled, false);
  assert.equal(el('doc-warning').hidden, true);
});

/** Raw request: fetch would normalise `..` before sending. */
const raw = (port, method, path, { body = '', headers = {} } = {}) => new Promise((done, fail) => {
  const req = request({ host: '127.0.0.1', port, path, method, headers }, (res) => { res.resume(); res.on('end', () => done(res.statusCode)); });
  req.on('error', fail);
  if (method === 'PUT') req.end(body); else req.end();
});
const EMPTY = '{"version": 1, "nodes": []}\n';

test('sidecar route, sample mode: refuses what the sample route refuses, and bad bodies', async () => {
  writeFileSync(file('outside.txt'), 'x');
  const before = readdirSync(dir).sort();
  for (const name of ['../x.md', '..%2Fx.md', '%2e%2e%2fx.md', '.hidden.md', 'outside.txt', 'a%5Cb.md', '%2Fetc%2Fx.md', 's.md%00.md', '']) {
    for (const method of ['GET', 'PUT']) {
      const got = await raw(run.port, method, `/api/sidecar/${name}`, { body: EMPTY });
      assert.ok(got >= 400 && got < 500, `${method} ${name} -> ${got}`);
      assert.equal(got, await raw(run.port, method, `/api/sample/${name}`, { body: EMPTY }), `${method} ${name}: same as the sample route`);
    }
  }
  assert.equal(await raw(run.port, 'PUT', '/api/sidecar/absent.md', { body: EMPTY }), 404);
  assert.equal(await raw(run.port, 'GET', '/api/sidecar/absent.md'), 404);
  assert.equal(await raw(run.port, 'GET', '/api/sidecar/s.md'), 204, 'no sidecar yet is not an error');
  assert.equal(await raw(run.port, 'DELETE', '/api/sidecar/s.md'), 405);
  for (const body of ['', '{', '{"version": 2, "nodes": []}']) assert.equal(await raw(run.port, 'PUT', '/api/sidecar/s.md', { body }), 400);
  assert.equal(await raw(run.port, 'PUT', '/api/sidecar/s.md', { body: EMPTY, headers: { origin: 'http://evil.example' } }), 403);
  assert.deepEqual(readdirSync(dir).sort(), before, 'nothing was written');
});

test('sidecar route, single-report mode: beside the report, only for its own name', async () => {
  const own = mkdtempSync(join(tmpdir(), 'demo-sidecar-report-'));
  const name = 'Mÿ Report – draft.md';
  writeFileSync(join(own, name), SRC);
  writeFileSync(join(own, 'Other.md'), SRC);
  const one = await startServer({ report: join(own, name), port: 0 });
  try {
    const url = new URL(`api/sidecar/${encodeURIComponent(name)}`, one.url);
    assert.equal((await httpFetch(url)).status, 204);
    for (const other of ['Other.md', '..%2Fx.md', '../x.md', '']) {
      assert.equal(await raw(one.port, 'GET', `/api/sidecar/${other}`), 404);
      assert.equal(await raw(one.port, 'PUT', `/api/sidecar/${other}`, { body: EMPTY }), 404);
    }
    assert.deepEqual(readdirSync(own).sort(), [name, 'Other.md'].sort());
    assert.equal((await httpFetch(url, { method: 'PUT', body: EMPTY })).status, 200);
    assert.deepEqual(readdirSync(own).sort(), [name, 'Other.md', `${name}.stw.json`].sort());
    assert.equal(await (await httpFetch(url)).text(), serializeSidecar({ version: 1, nodes: [] }));
  } finally { await one.close(); rmSync(own, { recursive: true, force: true }); }
});
