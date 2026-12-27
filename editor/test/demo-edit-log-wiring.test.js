// @ts-check
// R313/A878 (IA-05, D-210 Priority #1, I3, I6, I7, I8, I9, D-197):
// Edit-log hook live wiring in the Stage-1 browser Workbench:
// - Accept (acceptMachine), manual edit of machine-derived text (machine -> machine-edited and
//   subsequent manual edit of machine-edited), and reject (rejectMachine) each emit a valid EL-01
//   entry via POST /api/edit-log without blocking typing (IA-03) or mutating the document via hook
//   callbacks (IA-02).
// - Sidecar provenance hydrates on load without emitting spurious entries; switching samples clears
//   session entries and never leaks across documents.
// - Pure human edits (nodes without machine provenance) emit 0 POST /api/edit-log calls.
// - When --edit-log is disabled (503), the hook degrades cleanly with zero console errors (I6).
// - Static placement pages (buildStaticPage) do not install the live edit-log network hook and
//   make 0 /api/edit-log requests.
// - Real round-trip with editor/demo/server.js (--edit-log <temp>): app.js -> POST /api/edit-log
//   -> GET /api/edit-log persists 0o600 JSONL and validates against Python editlog.schema +
//   EditLogStore(':memory:') (under both default env and env -u PYTHON_BIN).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { mkdtemp, readFile, rm, stat } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildSidecar, parseMarkdown, assignIds, serializeSidecar } from 'docmodel';
import { setupDom } from './dom.js';
import { buildStaticPage } from '../demo/build-static.js';
import { startDemoServer } from '../demo/server.js';

const REPO_DIR = resolve(fileURLToPath(new URL('../..', import.meta.url)));
const DEMO_DIR = fileURLToPath(new URL('../demo/', import.meta.url));
const DATA_DIR = fileURLToPath(new URL('../../examples/demo/', import.meta.url));
const LEGEND = JSON.parse(readFileSync(join(DATA_DIR, 'legend.json'), 'utf8'));
const GENRE = JSON.parse(readFileSync(join(DATA_DIR, 'genre.json'), 'utf8'));
const SHARED_VENV_PYTHON = '/work/embed-write/.venv/bin/python';

const EL01_FIELDS = [
  'action',
  'candidate',
  'final_text',
  'generation_run_id',
  'genre',
  'move',
  'original_text',
  'panel_values',
  'section_type',
  'timestamp',
];

const FORBIDDEN_I8_KEY_RE = /overall_score|quality_score|combined_score|weighted_sum|score_mean/i;

function resolvePythonBin({
  env = process.env,
  repoDir = REPO_DIR,
  sharedPythonBin = SHARED_VENV_PYTHON,
  exists = existsSync,
} = {}) {
  const fromEnv = typeof env?.PYTHON_BIN === 'string' ? env.PYTHON_BIN.trim() : '';
  if (fromEnv) return fromEnv;
  const localVenv = resolve(repoDir, '.venv', 'bin', 'python');
  if (exists(localVenv)) return localVenv;
  if (sharedPythonBin && exists(sharedPythonBin)) return sharedPythonBin;
  return 'python3';
}

const PYTHON_BIN = resolvePythonBin();
const REAL_FETCH = globalThis.fetch;
const sha256 = (text) => createHash('sha256').update(Buffer.from(text, 'utf8')).digest('hex');
const jsonRes = (body, status = 200, headers = {}) => new Response(JSON.stringify(body), {
  status,
  headers: { 'content-type': 'application/json', ...headers },
});
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

function currentBodyHtml() {
  const html = readFileSync(join(DEMO_DIR, 'index.html'), 'utf8');
  return /<body>([\s\S]*)<\/body>/.exec(html)[1].replace(/<script[\s\S]*?<\/script>/g, '');
}

/** Find a textblock node in `doc` by exact text content. */
function findBlockByText(doc, text) {
  let found = null;
  doc.descendants((node, pos) => {
    if (!found && node.isTextblock && node.textContent === text) {
      found = { id: node.attrs.id, pos, node };
    }
  });
  return found;
}

/**
 * Boot an isolated instance of editor/demo/app.js in jsdom with a mock server.
 * @param {string} caseTag
 * @param {{
 *   samples?: Record<string, string>,
 *   sidecars?: Record<string, string>,
 *   moves?: Record<string, Array<{ block: number, move: string }>>,
 *   editLogEnabled?: boolean,
 *   editLogGetStatus?: number,
 *   editLogPostStatus?: number,
 *   editLogPostThrows?: boolean,
 * }} [opts]
 */
async function bootDemo(caseTag, opts = {}) {
  setupDom({ url: 'http://localhost/?autosave=0&watch=0' });
  document.head.innerHTML = '<style id="legend-css"></style>';
  document.body.innerHTML = currentBodyHtml();

  const samples = opts.samples ?? {
    'alpha.md': '# Alpha Document\n\nHuman paragraph.\n\nMachine paragraph one.\n\nMachine paragraph two.\n',
    'beta.md': '# Beta Document\n\nSecond document paragraph.\n',
  };
  const sidecars = opts.sidecars ?? {};
  const moves = opts.moves ?? {
    'alpha.md': [
      { block: 1, move: 'context' },
      { block: 2, move: 'method' },
      { block: 3, move: 'finding' },
    ],
  };
  const editLogEnabled = opts.editLogEnabled !== false;
  const editLogGetStatus = opts.editLogGetStatus ?? 503;
  const editLogPostStatus = opts.editLogPostStatus ?? 201;

  /** @type {Array<Record<string, unknown>>} */
  const postedEntries = [];
  /** @type {Array<{ url: string, method: string, status: number }>} */
  const editLogRequests = [];
  const consoleErrors = [];
  const origConsoleError = console.error;
  console.error = (...args) => { consoleErrors.push(args.join(' ')); origConsoleError(...args); };

  globalThis.fetch = async (url, init) => {
    const rawUrl = String(url);
    const parsed = new URL(rawUrl, 'http://localhost');
    const pathname = parsed.pathname;
    const method = (init?.method ?? 'GET').toUpperCase();

    if (pathname === '/api/legend') return jsonRes(LEGEND);
    if (pathname === '/api/genre') return jsonRes(GENRE);
    if (pathname === '/api/samples') return jsonRes({ samples: Object.keys(samples) });
    if (pathname === '/api/edit-log') {
      if (method === 'GET') {
        if (!editLogEnabled) {
          editLogRequests.push({ url: rawUrl, method, status: editLogGetStatus });
          return jsonRes({ enabled: false, error: 'edit log not configured' }, editLogGetStatus);
        }
        editLogRequests.push({ url: rawUrl, method, status: 200 });
        return jsonRes({ schema_version: 1, count: postedEntries.length, entries: postedEntries });
      }
      if (method === 'POST') {
        if (opts.editLogPostThrows) {
          editLogRequests.push({ url: rawUrl, method, status: 0 });
          throw new Error('synthetic network failure');
        }
        if (!editLogEnabled) {
          editLogRequests.push({ url: rawUrl, method, status: editLogGetStatus });
          return jsonRes({ enabled: false, error: 'edit log not configured' }, editLogGetStatus);
        }
        if (editLogPostStatus >= 400) {
          editLogRequests.push({ url: rawUrl, method, status: editLogPostStatus });
          return jsonRes({ error: 'synthetic error' }, editLogPostStatus);
        }
        const entry = JSON.parse(String(init?.body ?? '{}'));
        postedEntries.push(entry);
        editLogRequests.push({ url: rawUrl, method, status: editLogPostStatus });
        return jsonRes({ id: postedEntries.length, count: postedEntries.length }, editLogPostStatus);
      }
      return jsonRes({ error: 'method not allowed' }, 405);
    }
    if (pathname.startsWith('/api/sample/')) {
      const name = decodeURIComponent(pathname.slice('/api/sample/'.length));
      if (name in samples) return new Response(samples[name], { status: 200 });
      return jsonRes({ error: 'not found' }, 404);
    }
    if (pathname.startsWith('/api/sidecar/')) {
      const name = decodeURIComponent(pathname.slice('/api/sidecar/'.length));
      if (name in sidecars) return new Response(sidecars[name], { status: 200, headers: { 'content-type': 'application/json' } });
      return new Response(null, { status: 204 });
    }
    if (pathname.startsWith('/api/moves/')) {
      const name = decodeURIComponent(pathname.slice('/api/moves/'.length));
      if (name in moves) return jsonRes(moves[name]);
      return jsonRes({ error: 'not found' }, 404);
    }
    if (pathname.startsWith('/api/corrections/')) return jsonRes([]);
    return jsonRes({ error: 'not found' }, 404);
  };

  const { demoState } = await import(`../demo/app.js?${caseTag}`);
  for (let i = 0; i < 300 && !(demoState.editor && /^Loaded/.test(document.getElementById('status')?.textContent ?? '')); i += 1) {
    await wait(10);
  }
  await wait(50);
  assert.ok(demoState.editor, `editor should mount (${caseTag})`);

  return {
    demoState,
    postedEntries,
    editLogRequests,
    consoleErrors,
    restoreConsole: () => {
      console.error = origConsoleError;
      globalThis.fetch = REAL_FETCH;
    },
  };
}

// ---------------------------------------------------------------------------
// 1. Accept, manual edit (1st and 2nd), and reject emit valid EL-01 entries
//    via POST /api/edit-log without blocking typing or mutating doc
// ---------------------------------------------------------------------------
test('IA-05: accept, manual edits (machine -> machine-edited and subsequent), and reject emit valid EL-01 entries', async () => {
  const ctx = await bootDemo('ia05-lifecycle');
  try {
    const { demoState, postedEntries } = ctx;
    assert.equal(typeof demoState.markMachine, 'function', 'demoState.markMachine must be exposed');
    assert.equal(typeof demoState.acceptMachine, 'function', 'demoState.acceptMachine must be exposed');
    assert.equal(typeof demoState.rejectMachine, 'function', 'demoState.rejectMachine must be exposed');
    assert.equal(typeof demoState.flushEditLog, 'function', 'demoState.flushEditLog must be exposed');
    assert.equal(typeof demoState.provenance, 'function', 'demoState.provenance must be exposed');

    const view = demoState.editor.view;
    const p1 = findBlockByText(view.state.doc, 'Machine paragraph one.');
    const p2 = findBlockByText(view.state.doc, 'Machine paragraph two.');
    assert.ok(p1 && p2, 'machine target paragraphs must exist');

    // Insert provenance (cause: insert -> 0 log entries)
    demoState.markMachine('run-ia05-wiring-1', [p1.id, p2.id]);
    await demoState.flushEditLog();
    assert.equal(postedEntries.length, 0, 'insert provenance must emit 0 edit-log entries');
    assert.equal(demoState.provenance().length, 2);

    // 1) Accept p1
    const mdBeforeAccept = demoState.editor.getMarkdown();
    demoState.acceptMachine([p1.id]);
    assert.equal(demoState.editor.getMarkdown(), mdBeforeAccept, 'IA-02: accept hook must not mutate document');

    // 2) First manual edit of p1 (machine -> machine-edited)
    const p1BeforeEdit1 = findBlockByText(view.state.doc, 'Machine paragraph one.');
    assert.ok(p1BeforeEdit1);
    view.dispatch(view.state.tr.insertText(' Refined', p1BeforeEdit1.pos + 1 + p1BeforeEdit1.node.content.size));

    // 3) Subsequent manual edit of already machine-edited p1
    const p1BeforeEdit2 = findBlockByText(view.state.doc, 'Machine paragraph one. Refined');
    assert.ok(p1BeforeEdit2);
    view.dispatch(view.state.tr.insertText(' again.', p1BeforeEdit2.pos + 1 + p1BeforeEdit2.node.content.size));

    // 4) Reject p2
    demoState.rejectMachine([p2.id]);

    await demoState.flushEditLog();

    assert.equal(postedEntries.length, 4, 'expected 4 EL-01 entries (accept, edit1, edit2, reject)');
    assert.deepEqual(
      postedEntries.map((e) => e.action),
      ['accept', 'edit', 'edit', 'reject'],
    );

    for (const entry of postedEntries) {
      assert.deepEqual(Object.keys(entry).sort(), EL01_FIELDS, 'POST payload must have exact 10 EL-01 fields');
      assert.equal(entry.genre, 'demo-synthetic');
      assert.equal(typeof entry.section_type, 'string');
      assert.ok(entry.section_type.length > 0);
      assert.equal(typeof entry.move, 'string');
      assert.ok(entry.move.length > 0);
      assert.equal(entry.generation_run_id, 'run-ia05-wiring-1');
      assert.deepEqual(entry.panel_values, {});
      for (const k of Object.keys(/** @type {Record<string, unknown>} */ (entry.panel_values))) {
        assert.equal(FORBIDDEN_I8_KEY_RE.test(k), false, `I8 forbidden key: ${k}`);
      }
    }

    assert.equal(postedEntries[0].move, 'method');
    assert.equal(postedEntries[0].final_text, 'Machine paragraph one.');
    assert.equal(postedEntries[1].final_text, 'Machine paragraph one. Refined');
    assert.equal(postedEntries[2].final_text, 'Machine paragraph one. Refined again.');
    assert.equal(postedEntries[3].move, 'finding');
    assert.equal(demoState.editLogEntries.length, 4);
    assert.deepEqual(demoState.editLogErrors, []);
    assert.deepEqual(ctx.consoleErrors, []);

    // Switching samples clears per-session editLogEntries cleanly
    const sel = /** @type {HTMLSelectElement} */ (document.getElementById('samples'));
    sel.value = 'beta.md';
    sel.dispatchEvent(new window.Event('change'));
    for (let i = 0; i < 200 && demoState.sample !== 'beta.md'; i += 1) await wait(10);
    await wait(50);
    assert.equal(demoState.sample, 'beta.md');
    assert.equal(demoState.editLogEntries.length, 0, 'sample switch must clear session editLogEntries');
    assert.equal(demoState.provenance().length, 0, 'new sample starts with clean provenance');
  } finally {
    ctx.restoreConsole();
  }
});

// ---------------------------------------------------------------------------
// 2. Sidecar provenance hydration restores machine nodes without spurious entries
// ---------------------------------------------------------------------------
test('IA-05: sidecar provenance hydrates provenancePlugin without spurious entries and logs subsequent edits', async () => {
  const md = '# Hydrated Doc\n\nHydrated machine paragraph.\n';
  const doc = assignIds(parseMarkdown(md));
  const target = findBlockByText(doc, 'Hydrated machine paragraph.');
  assert.ok(target);
  const sidecarJson = serializeSidecar({
    ...buildSidecar(doc),
    provenance: [{ node: target.id, kind: 'machine', run: 'run-sidecar-1' }],
  });

  const ctx = await bootDemo('ia05-sidecar-hydrate', {
    samples: { 'hydrated.md': md },
    sidecars: { 'hydrated.md': sidecarJson },
    moves: { 'hydrated.md': [{ block: 1, move: 'context' }] },
  });
  try {
    const { demoState, postedEntries } = ctx;
    await demoState.flushEditLog();
    assert.equal(postedEntries.length, 0, 'hydrating provenance from sidecar must emit 0 entries');
    assert.deepEqual(demoState.provenance(), [{ node: target.id, kind: 'machine', run: 'run-sidecar-1' }]);

    const view = demoState.editor.view;
    const p = findBlockByText(view.state.doc, 'Hydrated machine paragraph.');
    assert.ok(p);
    view.dispatch(view.state.tr.insertText(' Edited.', p.pos + 1 + p.node.content.size));
    await demoState.flushEditLog();

    assert.equal(postedEntries.length, 1);
    assert.equal(postedEntries[0].action, 'edit');
    assert.equal(postedEntries[0].generation_run_id, 'run-sidecar-1');
    assert.equal(postedEntries[0].final_text, 'Hydrated machine paragraph. Edited.');
    assert.deepEqual(ctx.consoleErrors, []);
  } finally {
    ctx.restoreConsole();
  }
});

// ---------------------------------------------------------------------------
// 3. Pure human edits emit 0 POST /api/edit-log calls
// ---------------------------------------------------------------------------
test('IA-05: pure human edits emit 0 POST /api/edit-log calls', async () => {
  const ctx = await bootDemo('ia05-human-only');
  try {
    const { demoState, postedEntries, editLogRequests } = ctx;
    await demoState.flushEditLog();
    const view = demoState.editor.view;
    const human = findBlockByText(view.state.doc, 'Human paragraph.');
    assert.ok(human);
    view.dispatch(view.state.tr.insertText(' More human text.', human.pos + 1 + human.node.content.size));
    await demoState.flushEditLog();

    const posts = editLogRequests.filter((r) => r.method === 'POST');
    assert.equal(posts.length, 0, 'pure human edits must send 0 POST /api/edit-log requests');
    assert.equal(postedEntries.length, 0);
    assert.equal(demoState.editLogEntries.length, 0);
    assert.deepEqual(ctx.consoleErrors, []);
  } finally {
    ctx.restoreConsole();
  }
});

// ---------------------------------------------------------------------------
// 4. Disabled --edit-log (503) degrades cleanly with zero console errors (I6)
// ---------------------------------------------------------------------------
test('IA-05: when --edit-log is disabled (503), hook degrades cleanly with zero console errors (I6)', async () => {
  const ctx = await bootDemo('ia05-disabled-503', { editLogEnabled: false, editLogGetStatus: 503 });
  try {
    const { demoState, editLogRequests } = ctx;
    await demoState.flushEditLog();

    const view = demoState.editor.view;
    const p1 = findBlockByText(view.state.doc, 'Machine paragraph one.');
    assert.ok(p1);
    demoState.markMachine('run-disabled-1', [p1.id]);
    demoState.acceptMachine([p1.id]);
    await demoState.flushEditLog();

    const posts = editLogRequests.filter((r) => r.method === 'POST');
    assert.equal(posts.length, 0, 'disabled (503) edit-log must send 0 POST requests');
    assert.deepEqual(demoState.editLogErrors, [], '503 opt-in disabled must not count as an error');
    assert.deepEqual(ctx.consoleErrors, [], '503 opt-in disabled must produce 0 console errors');
  } finally {
    ctx.restoreConsole();
  }
});

// ---------------------------------------------------------------------------
// 5. Non-2xx or network error on POST routes to editLogErrors without throwing or mutating doc
// ---------------------------------------------------------------------------
test('IA-05: network failure on POST /api/edit-log is non-fatal and never blocks typing or mutates doc', async () => {
  const ctx = await bootDemo('ia05-post-error', { editLogEnabled: true, editLogPostThrows: true });
  try {
    const { demoState } = ctx;
    const view = demoState.editor.view;
    const p1 = findBlockByText(view.state.doc, 'Machine paragraph one.');
    assert.ok(p1);
    demoState.markMachine('run-err-1', [p1.id]);
    view.dispatch(view.state.tr.insertText(' Typed!', p1.pos + 1 + p1.node.content.size));
    await demoState.flushEditLog();

    assert.match(demoState.editor.getMarkdown(), /Machine paragraph one\. Typed!/);
    assert.equal(demoState.editLogErrors.length, 1);
    assert.deepEqual(ctx.consoleErrors, []);
  } finally {
    ctx.restoreConsole();
  }
});

// ---------------------------------------------------------------------------
// 6. Static placement pages (buildStaticPage) make 0 /api/edit-log requests
// ---------------------------------------------------------------------------
test('IA-05: static placement page (buildStaticPage) does not install live edit-log hook and makes 0 /api/edit-log calls', async () => {
  const source = [
    '# Synthetic Static Report',
    '',
    'First synthetic paragraph for static placement verification.',
    '',
    'Second synthetic paragraph for static placement verification.',
    '',
  ].join('\n');
  const target = 'First synthetic paragraph for static placement verification.';
  const other = 'Second synthetic paragraph for static placement verification.';
  const side = {
    schema: 1,
    row: 'DE-11',
    list: 'N',
    report_sha256: sha256(source),
    wording: { label: 'machine suggestion', limits: 'Synthetic limits text.' },
    items: [
      {
        list: 'N',
        score: 0.42,
        sentence: { paragraph: 0, start: source.indexOf(target), end: source.indexOf(target) + target.length },
        other: { paragraph: 1, start: source.indexOf(other), end: source.indexOf(other) + other.length },
      },
    ],
  };

  const tmp = mkdtempSync(join(tmpdir(), 'ia05-static-'));
  try {
    const reportFile = join(tmp, 'report.md');
    const placementFile = join(tmp, 'report.placement.json');
    writeFileSync(reportFile, source);
    writeFileSync(placementFile, JSON.stringify(side));
    const html = await buildStaticPage({ report: reportFile, placement: placementFile });

    setupDom();
    document.head.innerHTML = '<style id="legend-css"></style>';
    document.body.innerHTML = /<body>([\s\S]*)<\/body>/.exec(html)[1]
      .replace(/<script(?![^>]*id="demo-static")[\s\S]*?<\/script>/g, '');

    const requests = [];
    globalThis.fetch = async (url) => { requests.push(String(url)); throw new Error('no network on static page'); };

    const { demoState } = await import('../demo/app.js?ia05-static-placement');
    for (let i = 0; i < 300 && !(demoState.editor && document.querySelector('.placement-mark')); i += 1) {
      await wait(10);
    }

    assert.ok(demoState.editor);
    assert.deepEqual(requests, [], 'static placement page must make 0 network calls including /api/edit-log');
  } finally {
    globalThis.fetch = REAL_FETCH;
    rmSync(tmp, { recursive: true, force: true });
  }
});

// ---------------------------------------------------------------------------
// 7. Real round-trip with editor/demo/server.js (--edit-log <temp>) + Python
//    editlog.schema.EditLogEntry / validate_entry / EditLogStore(':memory:')
// ---------------------------------------------------------------------------
test('IA-05: real round-trip app.js -> POST/GET /api/edit-log -> 0o600 JSONL -> Python EditLogStore', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'ew-ia05-rt-'));
  const samplesDir = join(dir, 'samples');
  const editLogFile = join(dir, 'edit-log.jsonl');
  const sampleText = '# Synthetic Roundtrip\n\nHuman intro.\n\nMachine draft one.\n\nMachine draft two.\n';
  writeFileSync(join(dir, 'dummy'), '');
  rmSync(join(dir, 'dummy'));
  const fsSync = await import('node:fs');
  fsSync.mkdirSync(samplesDir, { recursive: true });
  writeFileSync(join(samplesDir, 'roundtrip.md'), sampleText, 'utf8');
  writeFileSync(join(samplesDir, 'genre.json'), JSON.stringify(GENRE), 'utf8');
  writeFileSync(join(samplesDir, 'legend.json'), JSON.stringify(LEGEND), 'utf8');

  const server = await startDemoServer({
    dir: samplesDir,
    port: 0,
    editLogFile,
    correctionsDir: join(dir, 'corr'),
    sectionCorrectionsDir: join(dir, 'sec'),
  });

  try {
    setupDom({ url: `${server.url}?autosave=0&watch=0` });
    document.head.innerHTML = '<style id="legend-css"></style>';
    document.body.innerHTML = currentBodyHtml();

    // Route relative /api/* fetches to the live demo server
    globalThis.fetch = (url, init) => {
      const target = typeof url === 'string' && url.startsWith('/') ? new URL(url, server.url).toString() : url;
      return REAL_FETCH(target, init);
    };

    const { demoState } = await import('../demo/app.js?ia05-real-server-rt');
    for (let i = 0; i < 300 && !(demoState.editor && /^Loaded/.test(document.getElementById('status')?.textContent ?? '')); i += 1) {
      await wait(10);
    }
    await demoState.flushEditLog();
    assert.ok(demoState.editor, 'editor must mount against live demo server');

    const view = demoState.editor.view;
    const p1 = findBlockByText(view.state.doc, 'Machine draft one.');
    const p2 = findBlockByText(view.state.doc, 'Machine draft two.');
    assert.ok(p1 && p2);

    demoState.markMachine('run-real-rt-1', [p1.id, p2.id]);
    demoState.acceptMachine([p1.id]);
    const p1After = findBlockByText(view.state.doc, 'Machine draft one.');
    assert.ok(p1After);
    view.dispatch(view.state.tr.insertText(' Revised.', p1After.pos + 1 + p1After.node.content.size));
    demoState.rejectMachine([p2.id]);

    await demoState.flushEditLog();
    assert.deepEqual(demoState.editLogErrors, []);

    // Verify 0o600 permissions on edit-log.jsonl
    const st = await stat(editLogFile);
    assert.equal(st.mode & 0o777, 0o600, 'edit-log.jsonl must have 0o600 permissions');

    // Verify GET /api/edit-log matches JSONL file
    const getRes = await REAL_FETCH(`${server.url}api/edit-log`);
    assert.equal(getRes.status, 200);
    const getBody = await getRes.json();
    assert.equal(getBody.schema_version, 1);
    assert.equal(getBody.count, 3);
    assert.deepEqual(getBody.entries.map((e) => e.action), ['accept', 'edit', 'reject']);

    const rawLines = (await readFile(editLogFile, 'utf8')).trimEnd().split('\n');
    assert.equal(rawLines.length, 3);
    assert.deepEqual(rawLines.map((l) => JSON.parse(l)), getBody.entries);

    // Validate with Python editlog.schema + EditLogStore(':memory:')
    const pyCode = [
      'import json, sys',
      'from pathlib import Path',
      'from editlog.schema import EditLogEntry, validate_entry',
      'from editlog.store import EditLogStore',
      'jsonl_path = Path(sys.argv[1])',
      'api_entries = json.loads(sys.stdin.read())',
      'file_entries = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]',
      'assert file_entries == api_entries',
      'field_names = set(EditLogEntry.field_names())',
      'with EditLogStore(":memory:") as store:',
      '    for raw in file_entries:',
      '        assert set(raw.keys()) == field_names',
      '        entry = EditLogEntry(**raw)',
      '        validate_entry(entry)',
      '        store.append(entry)',
      '    assert store.count() == 3',
      '    stored = [{k: getattr(e, k) for k in EditLogEntry.field_names()} for _, e in store.iter_entries()]',
      'print(json.dumps(stored), end="")',
    ].join('\n');

    const pyRes = spawnSync(PYTHON_BIN, ['-c', pyCode, editLogFile], {
      cwd: REPO_DIR,
      input: JSON.stringify(getBody.entries),
      encoding: 'utf8',
      timeout: 20_000,
    });
    assert.equal(pyRes.status, 0, `Python EditLogStore validation failed (${PYTHON_BIN}): ${pyRes.stderr}`);
    assert.deepEqual(JSON.parse(pyRes.stdout), getBody.entries);
  } finally {
    globalThis.fetch = REAL_FETCH;
    await server.close();
    await rm(dir, { recursive: true, force: true });
  }
});
