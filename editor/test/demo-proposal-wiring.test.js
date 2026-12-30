// @ts-check
// R313/A907 (UX-01, UX-02, UX-03, UX-04, I5, I6, I7, I8, I9):
// Proposal panel app wiring tests (jsdom + real demo server):
// - Default-OFF (I6): POST /api/proposals rejected fail-closed, 0 requests on Mod-Shift-P
//   (including when ?proposals=1 is passed while server has proposals disabled).
// - UX-03 on-request-only: empty selection no-op; non-empty selection triggers single POST /api/proposals.
// - UX-01 diff-first: <del>/<ins> ops from local Python service.word_diff visible before accept;
//   0 doc steps on open (I5).
// - UX-02 + UX-04: single Escape rejects (0 doc steps); Accept and edit-then-Accept apply in 1 undo step;
//   Undo restores exact original Markdown and SHA-256 hash; onAction posts to /api/edit-log when enabled (I7)
//   and refreshes acceptanceStats (UX-05).
// - Stale/overlapping request token guard and clean dismissal on sample switch.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { createServer as createHttpServer } from 'node:http';
import { chmodSync, copyFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { TextSelection } from '@milkdown/prose/state';
import { setupDom } from './dom.js';
import { DEFAULT_DIR, startDemoServer } from '../demo/server.js';
import { undo } from '../src/index.js';

const DEMO_DIR = fileURLToPath(new URL('../demo/', import.meta.url));
const DATA_DIR = fileURLToPath(new URL('../../examples/demo/', import.meta.url));
const LEGEND = JSON.parse(readFileSync(join(DATA_DIR, 'legend.json'), 'utf8'));
const GENRE = JSON.parse(readFileSync(join(DATA_DIR, 'genre.json'), 'utf8'));
const REAL_FETCH = globalThis.fetch;

const FORBIDDEN_I8_KEY_RE = /quality_score|overall_score|combined_score|aggregate_score|composite_score|total_score|weighted_sum|score_mean/i;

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

/** Find a textblock node in `doc` containing `needle`. */
function findTextRange(doc, needle) {
  let found = null;
  doc.descendants((node, pos) => {
    if (!found && node.isTextblock) {
      const idx = node.textContent.indexOf(needle);
      if (idx >= 0) {
        found = { from: pos + 1 + idx, to: pos + 1 + idx + needle.length };
      }
    }
  });
  return found;
}

/** Dispatch Mod-Shift-p through ProseMirror's handleKeyDown prop. */
function pressModShiftP(view) {
  const isMac = /Mac|iP(hone|ad|od)/.test(navigator.platform);
  const event = new window.KeyboardEvent('keydown', {
    key: 'P',
    code: 'KeyP',
    keyCode: 80,
    shiftKey: true,
    ctrlKey: !isMac,
    metaKey: isMac,
    bubbles: true,
    cancelable: true,
  });
  return view.someProp('handleKeyDown', (f) => f(view, event));
}

function makeTempSamplesDir(prefix) {
  const dir = mkdtempSync(join(tmpdir(), prefix));
  writeFileSync(
    join(dir, 'alpha.md'),
    '# Alpha Report\n\nInitial synthetic paragraph for testing proposals.\n',
    'utf8',
  );
  writeFileSync(
    join(dir, 'beta.md'),
    '# Beta Report\n\nSecond document paragraph.\n',
    'utf8',
  );
  copyFileSync(join(DEFAULT_DIR, 'genre.json'), join(dir, 'genre.json'));
  copyFileSync(join(DEFAULT_DIR, 'legend.json'), join(dir, 'legend.json'));
  return dir;
}

/**
 * Boot an isolated instance of editor/demo/app.js in jsdom against a mock or real fetch.
 * @param {string} caseTag
 * @param {{
 *   url?: string,
 *   proposalsEnabled?: boolean,
 *   editLogEnabled?: boolean,
 *   proposalResponse?: (body: any, callIndex: number) => Promise<Response> | Response,
 *   liveSignalsForBatch?: (body: any) => any[],
 *   baseUrl?: string,
 * }} [opts]
 */
async function bootDemo(caseTag, opts = {}) {
  setupDom({ url: opts.url ?? 'http://localhost/?autosave=0&watch=0' });
  if (window.Range && !window.Range.prototype.getClientRects) {
    window.Range.prototype.getClientRects = () => /** @type {any} */ ({ length: 0, item: () => null, [Symbol.iterator]: function* () {} });
    window.Range.prototype.getBoundingClientRect = () => /** @type {any} */ ({ top: 0, left: 0, right: 0, bottom: 0, width: 0, height: 0 });
  }
  if (window.Element && !window.Element.prototype.getClientRects) {
    window.Element.prototype.getClientRects = () => /** @type {any} */ ({ length: 0, item: () => null, [Symbol.iterator]: function* () {} });
  }
  document.head.innerHTML = '<style id="legend-css"></style>';
  document.body.innerHTML = currentBodyHtml();

  const samples = {
    'alpha.md': '# Alpha Report\n\nInitial synthetic paragraph for testing proposals.\n',
    'beta.md': '# Beta Report\n\nSecond document paragraph.\n',
  };
  const proposalRequests = [];
  const postedEditLogs = [];
  const consoleErrors = [];
  const origConsoleError = console.error;
  console.error = (...args) => { consoleErrors.push(args.join(' ')); origConsoleError(...args); };

  if (opts.baseUrl) {
    globalThis.fetch = (url, init) => {
      const raw = String(url);
      const target = raw.startsWith('http') ? raw : new URL(raw, opts.baseUrl).toString();
      if (raw.includes('/api/proposals') && (init?.method ?? 'GET').toUpperCase() === 'POST') {
        proposalRequests.push(JSON.parse(String(init?.body ?? '{}')));
      }
      return REAL_FETCH(target, init);
    };
  } else {
    const proposalsEnabled = opts.proposalsEnabled === true;
    const editLogEnabled = opts.editLogEnabled === true;
    globalThis.fetch = async (url, init) => {
      const rawUrl = String(url);
      const parsed = new URL(rawUrl, 'http://localhost');
      const pathname = parsed.pathname;
      const method = (init?.method ?? 'GET').toUpperCase();

      if (pathname === '/api/legend') return jsonRes(LEGEND);
      if (pathname === '/api/genre') return jsonRes(GENRE);
      if (pathname === '/api/samples') return jsonRes({ samples: Object.keys(samples) });
      if (pathname === '/api/proposals/status') {
        return jsonRes({ enabled: proposalsEnabled });
      }
      if (pathname === '/api/analysis/status') {
        return jsonRes({ enabled: Boolean(opts.liveSignalsForBatch) });
      }
      if (pathname === '/api/analysis/debug') {
        return jsonRes({ caches: [], latency: [], disagreement: [], gates: {} });
      }
      if (pathname === '/api/analysis/batch' && method === 'POST') {
        const body = JSON.parse(String(init?.body ?? '{}'));
        const results = opts.liveSignalsForBatch ? opts.liveSignalsForBatch(body) : [];
        return jsonRes({ results });
      }
      if (pathname === '/api/proposals' && method === 'POST') {
        const body = JSON.parse(String(init?.body ?? '{}'));
        proposalRequests.push(body);
        if (!proposalsEnabled) {
          return jsonRes({ enabled: false, error: 'proposals disabled' }, 403);
        }
        if (opts.proposalResponse) {
          return opts.proposalResponse(body, proposalRequests.length);
        }
        const candidate = body.text.replace('Initial', 'Revised');
        return jsonRes({
          from: body.from,
          to: body.to,
          original: body.text,
          candidate,
          ops: [
            { kind: 'replace', original_text: 'Initial ', candidate_text: 'Revised ' },
            { kind: 'equal', original_text: body.text.slice('Initial '.length), candidate_text: body.text.slice('Initial '.length) },
          ],
          generation_run_id: 'run-synthetic-test',
        });
      }
      if (pathname === '/api/edit-log') {
        if (!editLogEnabled) return jsonRes({ enabled: false, error: 'edit log disabled' }, 503);
        if (method === 'GET') {
          return jsonRes({ schema_version: 1, count: postedEditLogs.length, entries: postedEditLogs });
        }
        if (method === 'POST') {
          const entry = JSON.parse(String(init?.body ?? '{}'));
          postedEditLogs.push(entry);
          return jsonRes({ id: postedEditLogs.length, count: postedEditLogs.length }, 201);
        }
      }
      if (pathname.startsWith('/api/sample/')) {
        const name = decodeURIComponent(pathname.slice('/api/sample/'.length));
        if (name in samples) return new Response(samples[name], { status: 200 });
        return jsonRes({ error: 'not found' }, 404);
      }
      if (pathname.startsWith('/api/sidecar/')) return new Response(null, { status: 204 });
      if (pathname.startsWith('/api/moves/')) return jsonRes([{ block: 1, move: 'context' }]);
      if (pathname.startsWith('/api/corrections/')) return jsonRes([]);
      return jsonRes({ error: 'not found' }, 404);
    };
  }

  const { demoState } = await import(`../demo/app.js?${caseTag}`);
  for (let i = 0; i < 300 && !(demoState.editor && /^Loaded/.test(document.getElementById('status')?.textContent ?? '')); i += 1) {
    await wait(10);
  }
  await wait(40);
  assert.ok(demoState.editor, `editor should mount (${caseTag})`);

  return {
    demoState,
    proposalRequests,
    postedEditLogs,
    consoleErrors,
    cleanup: () => {
      console.error = origConsoleError;
      globalThis.fetch = REAL_FETCH;
    },
  };
}

// ---------------------------------------------------------------------------
// 1. Server I6 default-OFF and opt-in validation + Python word_diff
// ---------------------------------------------------------------------------
test('I6 server default-OFF: POST /api/proposals returns 403/404 and status reports enabled=false', async () => {
  const dir = makeTempSamplesDir('ux01-srv-off-');
  const srv = await startDemoServer({ dir, port: 0 });
  try {
    assert.equal(srv.enableProposals, false);
    const statusRes = await REAL_FETCH(`${srv.url}api/proposals/status`);
    assert.equal(statusRes.status, 200);
    const statusBody = await statusRes.json();
    assert.equal(statusBody.enabled, false);

    const postRes = await REAL_FETCH(`${srv.url}api/proposals`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ from: 1, to: 10, text: 'Initial synthetic' }),
    });
    assert.ok(postRes.status === 403 || postRes.status === 404, `expected 403 or 404, got ${postRes.status}`);
  } finally {
    await srv.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test('UX-01 server opt-in: validates input fail-closed and computes ops via local Python service.word_diff', async () => {
  const dir = makeTempSamplesDir('ux01-srv-on-');
  const srv = await startDemoServer({ dir, port: 0, enableProposals: true });
  try {
    assert.equal(srv.enableProposals, true);
    const statusRes = await REAL_FETCH(`${srv.url}api/proposals/status`);
    assert.equal(statusRes.status, 200);
    assert.equal((await statusRes.json()).enabled, true);

    // Fail-closed 400 checks
    const badPayloads = [
      'not-json{',
      JSON.stringify({}),
      JSON.stringify({ from: 1, to: 10, text: '' }),
      JSON.stringify({ from: 1, to: 10, text: '   ' }),
      JSON.stringify({ from: 1, to: 10, text: 42 }),
      JSON.stringify({ from: -1, to: 5, text: 'hello' }),
      JSON.stringify({ from: 5, to: 5, text: 'hello' }),
      JSON.stringify({ from: 8, to: 3, text: 'hello' }),
      JSON.stringify({ from: 1.5, to: 5, text: 'hello' }),
    ];
    for (const body of badPayloads) {
      const badRes = await REAL_FETCH(`${srv.url}api/proposals`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body,
      });
      assert.equal(badRes.status, 400, `expected 400 for payload: ${body}`);
    }

    // Valid request -> deterministic offline candidate + Python word_diff ops
    const original = 'Initial synthetic paragraph for testing proposals.';
    const okRes = await REAL_FETCH(`${srv.url}api/proposals`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ from: 16, to: 66, text: original }),
    });
    assert.equal(okRes.status, 200);
    const data = await okRes.json();
    assert.equal(data.from, 16);
    assert.equal(data.to, 66);
    assert.equal(data.original, original);
    assert.equal(typeof data.candidate, 'string');
    assert.notEqual(data.candidate, original);
    assert.ok(Array.isArray(data.ops) && data.ops.length > 0);
    // Reconstruct both sides from Python DiffOp rows
    const reconOrig = data.ops.map((o) => o.original_text).join('');
    const reconCand = data.ops.map((o) => o.candidate_text).join('');
    assert.equal(reconOrig, original);
    assert.equal(reconCand, data.candidate);
    assert.ok(data.ops.some((o) => o.kind === 'replace' || o.kind === 'delete' || o.kind === 'insert'));
    // Zero forbidden I8 aggregate keys
    assert.equal(FORBIDDEN_I8_KEY_RE.test(JSON.stringify(data)), false);
  } finally {
    await srv.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test('UX-01 server opt-in: injectable proposalHandler returns custom candidate with Python word_diff ops', async () => {
  const dir = makeTempSamplesDir('ux01-srv-handler-');
  const srv = await startDemoServer({
    dir,
    port: 0,
    enableProposals: true,
    proposalHandler: ({ text }) => ({
      candidate: text.replace('synthetic', 'injected'),
      generation_run_id: 'injected-run-1',
    }),
  });
  try {
    const original = 'Initial synthetic paragraph.';
    const res = await REAL_FETCH(`${srv.url}api/proposals`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ from: 2, to: 30, text: original }),
    });
    assert.equal(res.status, 200);
    const data = await res.json();
    assert.equal(data.candidate, 'Initial injected paragraph.');
    assert.equal(data.ops.map((o) => o.original_text).join(''), original);
    assert.equal(data.ops.map((o) => o.candidate_text).join(''), 'Initial injected paragraph.');
    assert.ok(data.ops.some((o) => o.kind === 'replace' && o.original_text.trim() === 'synthetic' && o.candidate_text.trim() === 'injected'));
  } finally {
    await srv.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

// ---------------------------------------------------------------------------
// 2. App I6 default-OFF: 0 requests on Mod-Shift-P even with ?proposals=1
// ---------------------------------------------------------------------------
test('I6 app default-OFF: Mod-Shift-P makes 0 requests and mounts no proposal UI even with ?proposals=1 when server disables', async () => {
  const ctx = await bootDemo('ux01-app-default-off', {
    url: 'http://localhost/?autosave=0&watch=0&proposals=1',
    proposalsEnabled: false,
  });
  try {
    const { demoState, proposalRequests } = ctx;
    assert.equal(demoState.proposalsEnabled, false);
    assert.equal(demoState.activeProposalPanel, null);

    const view = demoState.editor.view;
    const range = findTextRange(view.state.doc, 'Initial synthetic paragraph');
    assert.ok(range);
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, range.from, range.to)));

    const mdBefore = demoState.editor.getMarkdown();
    pressModShiftP(view);
    await wait(50);

    assert.equal(proposalRequests.length, 0);
    assert.equal(demoState.activeProposalPanel, null);
    assert.equal(document.querySelector('.proposal'), null);
    assert.equal(demoState.editor.getMarkdown(), mdBefore);
  } finally {
    ctx.cleanup();
  }
});

// ---------------------------------------------------------------------------
// 3. UX-03 on-request-only, UX-01 diff-first, UX-02 Escape/Accept/Edit, UX-04 Undo, I7 Edit-Log
// ---------------------------------------------------------------------------
test('UX-01/02/03/04 + I5 + I7: empty selection no-op, diff-first open (0 steps), Escape reject, Accept + Edit-Accept + Undo hash exact + edit-log', async () => {
  const ctx = await bootDemo('ux01-app-full-flow', {
    proposalsEnabled: true,
    editLogEnabled: true,
  });
  try {
    const { demoState, proposalRequests, postedEditLogs } = ctx;
    assert.equal(demoState.proposalsEnabled, true);

    const view = demoState.editor.view;
    const origMd = demoState.editor.getMarkdown();
    const origHash = sha256(origMd);

    // UX-03: empty selection -> no-op, 0 requests
    const range = findTextRange(view.state.doc, 'Initial synthetic paragraph');
    assert.ok(range);
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, range.from)));
    pressModShiftP(view);
    await wait(40);
    assert.equal(proposalRequests.length, 0);
    assert.equal(demoState.activeProposalPanel, null);

    // UX-03: non-empty selection -> single POST /api/proposals
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, range.from, range.to)));
    pressModShiftP(view);
    for (let i = 0; i < 100 && !demoState.activeProposalPanel; i += 1) await wait(10);

    assert.equal(proposalRequests.length, 1);
    assert.ok(demoState.activeProposalPanel, 'proposal panel should be mounted');
    // UX-01: <del> and <ins> visible before any accept
    const panel1 = demoState.activeProposalPanel;
    assert.ok(panel1.querySelector('.diff del'), '<del> token must be visible before accept');
    assert.ok(panel1.querySelector('.diff ins'), '<ins> token must be visible before accept');
    // I5: 0 doc steps on open
    assert.equal(demoState.editor.getMarkdown(), origMd);
    assert.equal(sha256(demoState.editor.getMarkdown()), origHash);
    assert.equal(undo(demoState.editor), false, '0 undo steps on open');

    // UX-02: Escape rejects in 1 keystroke (0 doc steps) + I7 edit-log reject
    panel1.dispatchEvent(new window.KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
    await demoState.flushEditLog();
    assert.equal(demoState.activeProposalPanel, null);
    assert.equal(document.querySelector('.proposal'), null);
    assert.equal(demoState.editor.getMarkdown(), origMd);
    assert.equal(undo(demoState.editor), false, '0 undo steps after Escape reject');
    assert.equal(postedEditLogs.length, 1);
    assert.equal(postedEditLogs[0].action, 'reject');

    // Second Mod-Shift-P -> Accept -> 1 undo step -> Undo restores exact hash
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, range.from, range.to)));
    pressModShiftP(view);
    for (let i = 0; i < 100 && !demoState.activeProposalPanel; i += 1) await wait(10);
    const panel2 = demoState.activeProposalPanel;
    assert.ok(panel2);
    /** @type {HTMLButtonElement} */ (panel2.querySelector('button[data-action="accept"]')).click();
    await demoState.flushEditLog();

    assert.equal(demoState.activeProposalPanel, null);
    assert.ok(demoState.editor.getMarkdown().includes('Revised synthetic paragraph'));
    assert.equal(postedEditLogs.length, 2);
    assert.equal(postedEditLogs[1].action, 'accept');
    assert.ok(demoState.lastAcceptanceStats, 'UX-05 acceptanceStats should refresh after proposal action');

    // UX-04: Undo restores exact original Markdown & hash (and logs an I7 edit on the machine block)
    assert.equal(undo(demoState.editor), true);
    await demoState.flushEditLog();
    assert.equal(demoState.editor.getMarkdown(), origMd);
    assert.equal(sha256(demoState.editor.getMarkdown()), origHash);
    const logsBeforeThird = postedEditLogs.length;

    // Third Mod-Shift-P -> Edit textarea -> Accept -> 1 undo step -> Undo restores exact hash
    const range3 = findTextRange(view.state.doc, 'Initial synthetic paragraph');
    assert.ok(range3);
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, range3.from, range3.to)));
    pressModShiftP(view);
    for (let i = 0; i < 100 && !demoState.activeProposalPanel; i += 1) await wait(10);
    const panel3 = demoState.activeProposalPanel;
    assert.ok(panel3);
    const textarea = /** @type {HTMLTextAreaElement} */ (panel3.querySelector('textarea'));
    textarea.value = 'Edited custom paragraph';
    /** @type {HTMLButtonElement} */ (panel3.querySelector('button[data-action="accept"]')).click();
    await demoState.flushEditLog();

    assert.ok(demoState.editor.getMarkdown().includes('Edited custom paragraph'));
    assert.equal(postedEditLogs.length, logsBeforeThird + 1, 'exact 1 edit-log entry on edit-then-accept (zero duplicates)');
    assert.equal(postedEditLogs[logsBeforeThird].action, 'edit');
    assert.equal(postedEditLogs[logsBeforeThird].final_text, 'Edited custom paragraph');

    assert.equal(undo(demoState.editor), true);
    assert.equal(demoState.editor.getMarkdown(), origMd);
    assert.equal(sha256(demoState.editor.getMarkdown()), origHash);
  } finally {
    ctx.cleanup();
  }
});

// ---------------------------------------------------------------------------
// 4. Stale/overlapping request token guard + dismiss on document switch
// ---------------------------------------------------------------------------
test('UX-02/03: overlapping request discards stale response and document switch dismisses open panel', async () => {
  /** @type {Array<(res: Response) => void>} */
  const resolvers = [];
  const ctx = await bootDemo('ux01-app-stale-guard', {
    proposalsEnabled: true,
    proposalResponse: () => new Promise((resolve) => { resolvers.push(resolve); }),
  });
  try {
    const { demoState } = ctx;
    const view = demoState.editor.view;
    const range = findTextRange(view.state.doc, 'Initial synthetic paragraph');
    assert.ok(range);
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, range.from, range.to)));

    // Fire two overlapping requests
    pressModShiftP(view);
    pressModShiftP(view);
    for (let i = 0; i < 100 && resolvers.length < 2; i += 1) await wait(10);
    assert.equal(resolvers.length, 2);

    // Resolve second first, then first (stale)
    resolvers[1](jsonRes({
      from: range.from,
      to: range.to,
      original: 'Initial synthetic paragraph',
      candidate: 'Second response wins',
      ops: [{ kind: 'replace', original_text: 'Initial synthetic paragraph', candidate_text: 'Second response wins' }],
    }));
    for (let i = 0; i < 100 && !demoState.activeProposalPanel; i += 1) await wait(10);
    assert.equal(/** @type {HTMLTextAreaElement} */ (demoState.activeProposalPanel.querySelector('textarea')).value, 'Second response wins');

    resolvers[0](jsonRes({
      from: range.from,
      to: range.to,
      original: 'Initial synthetic paragraph',
      candidate: 'Stale first response',
      ops: [{ kind: 'replace', original_text: 'Initial synthetic paragraph', candidate_text: 'Stale first response' }],
    }));
    await wait(40);
    assert.equal(/** @type {HTMLTextAreaElement} */ (demoState.activeProposalPanel.querySelector('textarea')).value, 'Second response wins');

    // Switch sample -> open proposal panel must be dismissed cleanly
    const picker = /** @type {HTMLSelectElement} */ (document.getElementById('samples'));
    picker.value = 'beta.md';
    picker.dispatchEvent(new window.Event('change'));
    for (let i = 0; i < 200 && demoState.sample !== 'beta.md'; i += 1) await wait(10);
    assert.equal(demoState.activeProposalPanel, null);
    assert.equal(document.querySelector('.proposal'), null);
  } finally {
    ctx.cleanup();
  }
});

// ---------------------------------------------------------------------------
// 5. Full round-trip: real demo server (--enable-proposals + --edit-log) + app.js
// ---------------------------------------------------------------------------
test('UX-01/02/03/04 + I7 real round-trip: app.js <-> server.js (Python word_diff + edit-log JSONL)', async () => {
  const dir = makeTempSamplesDir('ux01-e2e-rt-');
  const editLogFile = join(dir, 'edit-log.jsonl');
  const srv = await startDemoServer({
    dir,
    port: 0,
    enableProposals: true,
    editLogFile,
  });
  const ctx = await bootDemo('ux01-app-real-rt', { baseUrl: srv.url });
  try {
    const { demoState } = ctx;
    assert.equal(demoState.proposalsEnabled, true);
    const view = demoState.editor.view;
    const origMd = demoState.editor.getMarkdown();
    const origHash = sha256(origMd);

    const range = findTextRange(view.state.doc, 'Initial synthetic paragraph for testing proposals.');
    assert.ok(range);
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, range.from, range.to)));

    pressModShiftP(view);
    for (let i = 0; i < 200 && !demoState.activeProposalPanel; i += 1) await wait(15);
    assert.ok(demoState.activeProposalPanel, 'real server proposal panel must mount');
    assert.ok(demoState.activeProposalPanel.querySelector('.diff del'), 'Python word_diff <del> must render');
    assert.ok(demoState.activeProposalPanel.querySelector('.diff ins'), 'Python word_diff <ins> must render');

    /** @type {HTMLButtonElement} */ (demoState.activeProposalPanel.querySelector('button[data-action="accept"]')).click();
    await demoState.flushEditLog();
    assert.notEqual(demoState.editor.getMarkdown(), origMd);

    // Edit log persisted on disk with exact count = 1 on accept (zero duplicates)
    const logRes = await REAL_FETCH(`${srv.url}api/edit-log`);
    assert.equal(logRes.status, 200);
    const logData = await logRes.json();
    assert.equal(logData.count, 1);
    assert.equal(logData.entries[0].action, 'accept');

    // Undo restores exact original hash
    assert.equal(undo(demoState.editor), true);
    assert.equal(sha256(demoState.editor.getMarkdown()), origHash);
  } finally {
    ctx.cleanup();
    await srv.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

// ---------------------------------------------------------------------------
// 6. VF-07: server returns validated Python service.verify_panel.build_panel
//    and app.js renders the 6-axis panel + closes PR #1996 source-view nit
// ---------------------------------------------------------------------------
test('VF-07 server opt-in: POST /api/proposals returns validated 6-axis panel from Python service.verify_panel.build_panel', async () => {
  const dir = makeTempSamplesDir('vf07-srv-panel-');
  const srv = await startDemoServer({ dir, port: 0, enableProposals: true });
  try {
    const original = 'Initial synthetic paragraph with 5 kg and 12% change.';
    const res = await REAL_FETCH(`${srv.url}api/proposals`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ from: 16, to: 69, text: original }),
    });
    assert.equal(res.status, 200);
    const data = await res.json();
    assert.ok(data.panel && typeof data.panel === 'object', 'response must include panel');
    assert.ok(Array.isArray(data.panel.axes), 'panel.axes must be an array');
    assert.equal(data.panel.axes.length, 6);
    assert.deepEqual(
      data.panel.axes.map((a) => a.axis),
      ['Move preserved', 'Meaning preserved', 'Support preserved', 'Register fit', 'Grammar', 'Length delta'],
    );
    assert.deepEqual(
      data.panel.axes.map((a) => a.status),
      ['not_available', 'not_available', 'ok', 'not_available', 'not_available', 'ok'],
    );
    const supportAxis = data.panel.axes[2];
    assert.equal(supportAxis.confidence, 'deterministic-literal');
    assert.equal(supportAxis.value.preserved, true);
    const lengthAxis = data.panel.axes[5];
    assert.equal(lengthAxis.confidence, 'deterministic');
    assert.equal(typeof lengthAxis.value.word_delta, 'number');
    assert.equal(typeof lengthAxis.value.char_delta, 'number');
    assert.ok(Array.isArray(data.panel.methods) && data.panel.methods.includes('docs/methods/llm-not-final-judge.md'));
    assert.equal(FORBIDDEN_I8_KEY_RE.test(JSON.stringify(data)), false);
  } finally {
    await srv.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test('VF-07 real round-trip: app.js renders 6-axis verification panel from server.js and source-view toggle dismisses/discards proposals', async () => {
  const dir = makeTempSamplesDir('vf07-app-rt-');
  const srv = await startDemoServer({ dir, port: 0, enableProposals: true });
  const ctx = await bootDemo('vf07-app-real-rt', { baseUrl: srv.url });
  try {
    const { demoState } = ctx;
    const view = demoState.editor.view;
    const range = findTextRange(view.state.doc, 'Initial synthetic paragraph for testing proposals.');
    assert.ok(range);
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, range.from, range.to)));

    pressModShiftP(view);
    for (let i = 0; i < 200 && !demoState.activeProposalPanel; i += 1) await wait(15);
    assert.ok(demoState.activeProposalPanel, 'proposal panel must mount');

    const vp = demoState.activeProposalPanel.querySelector('.proposal-verification-panel');
    assert.ok(vp, 'verification panel must render inside .proposal');
    assert.equal(vp.querySelectorAll('.proposal-axis').length, 6);
    assert.equal(vp.querySelectorAll('.proposal-axis[data-status="ok"]').length, 2);
    assert.equal(vp.querySelectorAll('.proposal-axis[data-status="not_available"]').length, 4);
    assert.match(vp.textContent ?? '', /docs\/methods\/llm-not-final-judge\.md/);

    // PR #1996 nit #3: switching to source view dismisses the open proposal panel
    /** @type {HTMLButtonElement} */ (document.getElementById('source-btn')).click();
    assert.equal(demoState.editor.isSourceView(), true);
    assert.equal(demoState.activeProposalPanel, null);
    assert.equal(document.querySelector('.proposal'), null);
  } finally {
    ctx.cleanup();
    await srv.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test('PR #1996 nit #3: switching to source view discards an in-flight proposal response', async () => {
  /** @type {Array<(res: Response) => void>} */
  const resolvers = [];
  const ctx = await bootDemo('vf07-app-source-inflight', {
    proposalsEnabled: true,
    proposalResponse: () => new Promise((resolve) => { resolvers.push(resolve); }),
  });
  try {
    const { demoState } = ctx;
    const view = demoState.editor.view;
    const range = findTextRange(view.state.doc, 'Initial synthetic paragraph');
    assert.ok(range);
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, range.from, range.to)));

    pressModShiftP(view);
    for (let i = 0; i < 100 && resolvers.length < 1; i += 1) await wait(10);
    assert.equal(resolvers.length, 1);

    // Switch into source view while the request is in-flight
    /** @type {HTMLButtonElement} */ (document.getElementById('source-btn')).click();
    assert.equal(demoState.editor.isSourceView(), true);

    // Resolve the in-flight response — must be discarded and not mount a panel
    resolvers[0](jsonRes({
      from: range.from,
      to: range.to,
      original: 'Initial synthetic paragraph',
      candidate: 'Revised synthetic paragraph',
      ops: [{ kind: 'replace', original_text: 'Initial', candidate_text: 'Revised' }],
    }));
    await wait(50);

    assert.equal(demoState.activeProposalPanel, null);
    assert.equal(document.querySelector('.proposal'), null);
  } finally {
    ctx.cleanup();
  }
});

// ---------------------------------------------------------------------------
// 7. EL-02 / I7 / VF-07: proposal provenance tagging, VF-07 panel_values,
//    zero duplicates on accept, and subsequent manual edit capture
// ---------------------------------------------------------------------------
test('EL-02 / I7 / VF-07 real round-trip: accept sets machine provenance + panel_values, manual edit logs action=edit, reject logs panel_values with 0 doc steps', async () => {
  const dir = makeTempSamplesDir('el02-real-rt-');
  const editLogFile = join(dir, 'edit-log.jsonl');
  const srv = await startDemoServer({
    dir,
    port: 0,
    enableProposals: true,
    editLogFile,
  });
  const ctx = await bootDemo('el02-app-real-rt', { baseUrl: srv.url });
  try {
    const { demoState } = ctx;
    const view = demoState.editor.view;
    const origMd = demoState.editor.getMarkdown();

    const assertVf07PanelValues = (panelValues, label) => {
      assert.ok(panelValues && typeof panelValues === 'object' && !Array.isArray(panelValues), `${label}: panel_values must be an object`);
      assert.ok('Support preserved' in panelValues, `${label}: Support preserved missing`);
      assert.ok('Length delta' in panelValues, `${label}: Length delta missing`);
      assert.equal(panelValues['Support preserved']?.status, 'ok');
      assert.equal(panelValues['Length delta']?.status, 'ok');
      assert.equal(FORBIDDEN_I8_KEY_RE.test(JSON.stringify(panelValues)), false, `${label}: forbidden I8 key`);
    };

    // 1. Reject a proposal -> exact 1 reject entry with VF-07 panel_values and 0 doc steps
    const range1 = findTextRange(view.state.doc, 'Initial synthetic paragraph for testing proposals.');
    assert.ok(range1);
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, range1.from, range1.to)));
    pressModShiftP(view);
    for (let i = 0; i < 200 && !demoState.activeProposalPanel; i += 1) await wait(15);
    assert.ok(demoState.activeProposalPanel);
    demoState.activeProposalPanel.dispatchEvent(new window.KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
    await demoState.flushEditLog();

    assert.equal(demoState.editor.getMarkdown(), origMd);
    assert.equal(undo(demoState.editor), false, '0 doc steps on reject');
    assert.deepEqual(demoState.provenance(), []);

    let logData = await (await REAL_FETCH(`${srv.url}api/edit-log`)).json();
    assert.equal(logData.count, 1, 'exact 1 entry after reject');
    assert.equal(logData.entries[0].action, 'reject');
    assertVf07PanelValues(logData.entries[0].panel_values, 'reject');

    // 2. Accept a proposal -> exact 1 accept entry with VF-07 panel_values + block provenance = machine
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, range1.from, range1.to)));
    pressModShiftP(view);
    for (let i = 0; i < 200 && !demoState.activeProposalPanel; i += 1) await wait(15);
    assert.ok(demoState.activeProposalPanel);
    /** @type {HTMLButtonElement} */ (demoState.activeProposalPanel.querySelector('button[data-action="accept"]')).click();
    await demoState.flushEditLog();

    const provAfterAccept = demoState.provenance();
    assert.equal(provAfterAccept.length, 1, 'accepted paragraph must be tagged in docmodel provenance');
    assert.equal(provAfterAccept[0].kind, 'machine');
    assert.ok(provAfterAccept[0].run.length > 0);

    logData = await (await REAL_FETCH(`${srv.url}api/edit-log`)).json();
    assert.equal(logData.count, 2, 'exact 1 accept entry (zero duplicates)');
    assert.equal(logData.entries[1].action, 'accept');
    assert.equal(logData.entries[1].generation_run_id, provAfterAccept[0].run);
    assertVf07PanelValues(logData.entries[1].panel_values, 'accept');

    // 3. Subsequent manual edit on the accepted machine paragraph -> editLogHookPlugin logs action: "edit"
    const acceptedParaPos = (() => {
      let endPos = null;
      view.state.doc.descendants((node, pos) => {
        if (endPos === null && node.isTextblock && node.attrs?.id === provAfterAccept[0].node) {
          endPos = pos + 1 + node.content.size;
        }
      });
      return endPos;
    })();
    assert.ok(typeof acceptedParaPos === 'number');
    view.dispatch(view.state.tr.insertText(' (manual follow-up)', acceptedParaPos));
    await demoState.flushEditLog();

    const provAfterManualEdit = demoState.provenance();
    assert.equal(provAfterManualEdit.length, 1);
    assert.equal(provAfterManualEdit[0].kind, 'machine-edited');
    assert.equal(provAfterManualEdit[0].run, provAfterAccept[0].run);

    logData = await (await REAL_FETCH(`${srv.url}api/edit-log`)).json();
    assert.equal(logData.count, 3, 'subsequent manual edit must append exactly 1 edit entry');
    assert.equal(logData.entries[2].action, 'edit');
    assert.ok(logData.entries[2].final_text.includes('(manual follow-up)'));
    assert.equal(logData.entries[2].generation_run_id, provAfterAccept[0].run);
    assertVf07PanelValues(logData.entries[2].panel_values, 'manual-edit');
  } finally {
    ctx.cleanup();
    await srv.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

// ---------------------------------------------------------------------------
// 8. GE-03 / GE-04 / I6 / I9: opt-in local-LLM proposal bridge wiring
// ---------------------------------------------------------------------------
function startFakeLocalLlmServer() {
  let callIndex = 0;
  const server = createHttpServer((req, res) => {
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      callIndex += 1;
      const candidate = callIndex % 2 === 1
        ? 'Revised local-LLM synthetic paragraph for testing proposals.'
        : 'Alternative local-LLM synthetic paragraph for testing proposals.';
      const payload = JSON.stringify({
        id: `chatcmpl-test-${callIndex}`,
        choices: [{ index: 0, message: { role: 'assistant', content: candidate } }],
      });
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(payload);
    });
  });
  return new Promise((resolveStart, rejectStart) => {
    server.once('error', rejectStart);
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      const port = typeof addr === 'object' && addr ? addr.port : 0;
      resolveStart({
        url: `http://127.0.0.1:${port}/v1`,
        close: () => new Promise((done) => server.close(() => done(undefined))),
      });
    });
  });
}

test('GE-03/04 I6 default-OFF: --proposal-llm-url without --enable-proposals stays disabled (403 + mode=disabled)', async () => {
  const dir = makeTempSamplesDir('ge03-off-');
  const fakeLlm = await startFakeLocalLlmServer();
  const srv = await startDemoServer({
    dir,
    port: 0,
    proposalLlmUrl: fakeLlm.url,
    proposalLlmModel: 'test-model',
  });
  try {
    const statusBody = await (await REAL_FETCH(`${srv.url}api/proposals/status`)).json();
    assert.equal(statusBody.enabled, false);
    assert.equal(statusBody.mode, 'disabled');

    const postRes = await REAL_FETCH(`${srv.url}api/proposals`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ from: 1, to: 10, text: 'Initial synthetic' }),
    });
    assert.equal(postRes.status, 403);
  } finally {
    await srv.close();
    await fakeLlm.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test('GE-03/04 I9: disallowed remote proposalLlmUrl returns 403 fail-closed', async () => {
  const dir = makeTempSamplesDir('ge03-remote-refuse-');
  const srv = await startDemoServer({
    dir,
    port: 0,
    enableProposals: true,
    proposalLlmUrl: 'https://api.openai.com/v1',
    proposalLlmModel: 'test-model',
  });
  try {
    const postRes = await REAL_FETCH(`${srv.url}api/proposals`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ from: 1, to: 20, text: 'Initial synthetic paragraph.' }),
    });
    assert.equal(postRes.status, 403);
  } finally {
    await srv.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test('GE-03/04 local-LLM bridge round-trip: POST /api/proposals + app.js diff-first open, accept + manual edit EL-02 with 64-hex generation_run_id', async () => {
  const dir = makeTempSamplesDir('ge03-local-llm-rt-');
  const editLogFile = join(dir, 'edit-log.jsonl');
  const fakeLlm = await startFakeLocalLlmServer();
  const srv = await startDemoServer({
    dir,
    port: 0,
    enableProposals: true,
    proposalLlmUrl: fakeLlm.url,
    proposalLlmModel: 'test-model',
    proposalCandidates: 2,
    proposalTimeoutMs: 15000,
    editLogFile,
  });
  const ctx = await bootDemo('ge03-app-local-llm-rt', { baseUrl: srv.url });
  try {
    const statusBody = await (await REAL_FETCH(`${srv.url}api/proposals/status`)).json();
    assert.equal(statusBody.enabled, true);
    assert.equal(statusBody.mode, 'local-llm');

    // Direct API check
    const original = 'Initial synthetic paragraph for testing proposals.';
    const apiRes = await REAL_FETCH(`${srv.url}api/proposals`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ from: 16, to: 66, text: original }),
    });
    assert.equal(apiRes.status, 200);
    const apiData = await apiRes.json();
    assert.equal(apiData.model, 'test-model');
    assert.match(apiData.generation_run_id, /^[0-9a-f]{64}$/);
    assert.ok(apiData.candidates_count >= 1);
    assert.equal(typeof apiData.dropped_count, 'number');
    assert.equal(apiData.ops.map((o) => o.original_text).join(''), original);
    assert.equal(apiData.ops.map((o) => o.candidate_text).join(''), apiData.candidate);
    assert.equal(apiData.panel.axes.length, 6);
    assert.equal(FORBIDDEN_I8_KEY_RE.test(JSON.stringify(apiData)), false);

    // Full app.js round-trip: Mod-Shift-P -> 0 doc steps -> Accept -> manual edit -> EL-02 shares generation_run_id
    const { demoState } = ctx;
    const view = demoState.editor.view;
    const origMd = demoState.editor.getMarkdown();
    const range = findTextRange(view.state.doc, original);
    assert.ok(range);
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, range.from, range.to)));

    pressModShiftP(view);
    for (let i = 0; i < 200 && !demoState.activeProposalPanel; i += 1) await wait(15);
    assert.ok(demoState.activeProposalPanel, 'local-LLM proposal panel must mount');
    assert.ok(demoState.activeProposalPanel.querySelector('.diff del'));
    assert.ok(demoState.activeProposalPanel.querySelector('.diff ins'));
    assert.equal(demoState.editor.getMarkdown(), origMd, '0 doc mutations on diff-first open (I5)');
    assert.equal(undo(demoState.editor), false, '0 doc steps on open (I5)');

    /** @type {HTMLButtonElement} */ (demoState.activeProposalPanel.querySelector('button[data-action="accept"]')).click();
    await demoState.flushEditLog();

    const provAfterAccept = demoState.provenance();
    assert.equal(provAfterAccept.length, 1);
    assert.equal(provAfterAccept[0].kind, 'machine');
    assert.match(provAfterAccept[0].run, /^[0-9a-f]{64}$/);

    // Subsequent manual edit logs action: "edit" with the same generation_run_id
    let endPos = null;
    view.state.doc.descendants((node, pos) => {
      if (endPos === null && node.isTextblock && node.attrs?.id === provAfterAccept[0].node) {
        endPos = pos + 1 + node.content.size;
      }
    });
    assert.ok(typeof endPos === 'number');
    view.dispatch(view.state.tr.insertText(' (edited)', endPos));
    await demoState.flushEditLog();

    const logData = await (await REAL_FETCH(`${srv.url}api/edit-log`)).json();
    assert.equal(logData.count, 2);
    assert.equal(logData.entries[0].action, 'accept');
    assert.equal(logData.entries[0].generation_run_id, provAfterAccept[0].run);
    assert.equal(logData.entries[1].action, 'edit');
    assert.equal(logData.entries[1].generation_run_id, provAfterAccept[0].run);
  } finally {
    ctx.cleanup();
    await srv.close();
    await fakeLlm.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

// ---------------------------------------------------------------------------
// 9. VF-08 / VF-09 multi-candidate payload validation & PR #2002 nit #2 stderr cap
// ---------------------------------------------------------------------------
test('VF-08/VF-09 local-LLM multi-candidate response: POST /api/proposals returns validated candidates[], hidden_count, and ordering_note alongside legacy fields', async () => {
  const dir = makeTempSamplesDir('vf08-09-multi-rt-');
  const fakeLlm = await startFakeLocalLlmServer();
  const srv = await startDemoServer({
    dir,
    port: 0,
    enableProposals: true,
    proposalLlmUrl: fakeLlm.url,
    proposalLlmModel: 'test-model',
    proposalCandidates: 2,
    proposalTimeoutMs: 15000,
  });
  try {
    const original = 'Initial synthetic paragraph for testing proposals.';
    const apiRes = await REAL_FETCH(`${srv.url}api/proposals`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ from: 16, to: 66, text: original }),
    });
    assert.equal(apiRes.status, 200);
    const data = await apiRes.json();

    assert.ok(Array.isArray(data.candidates), 'response must include candidates[]');
    assert.ok(data.candidates.length >= 2, `expected >= 2 distinct candidates, got ${data.candidates.length}`);
    assert.equal(data.candidates.length, data.candidates_count);
    assert.equal(data.hidden_count, 0);
    assert.equal(typeof data.ordering_note, 'string');
    assert.match(data.ordering_note, /not a verdict/i);

    for (let i = 0; i < data.candidates.length; i += 1) {
      const c = data.candidates[i];
      assert.equal(c.index, i);
      assert.equal(typeof c.text, 'string');
      assert.ok(c.text.trim().length > 0);
      assert.equal(c.ops.map((o) => o.original_text).join(''), original);
      assert.equal(c.ops.map((o) => o.candidate_text).join(''), c.text);
      assert.equal(c.panel.axes.length, 6);
      assert.equal(c.hidden, false);
      assert.equal(c.filterReason, null);
    }

    // Top-level legacy fields match candidates[0]
    assert.equal(data.candidate, data.candidates[0].text);
    assert.deepEqual(data.ops, data.candidates[0].ops);
    assert.deepEqual(data.panel, data.candidates[0].panel);
    assert.equal(data.model, 'test-model');
    assert.match(data.generation_run_id, /^[0-9a-f]{64}$/);
    assert.equal(FORBIDDEN_I8_KEY_RE.test(JSON.stringify(data)), false);
  } finally {
    await srv.close();
    await fakeLlm.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test('VF-08/VF-09 server fail-closed validation: rejects malformed candidates (banned I8 aggregate key or invalid ops) with 500/502', async () => {
  const validPanel = {
    axes: [
      { axis: 'Move preserved', status: 'not_available', value: null, confidence: null, method_link: 'docs/architecture.md', implementation: null, note: '' },
      { axis: 'Meaning preserved', status: 'not_available', value: null, confidence: null, method_link: 'docs/architecture.md', implementation: null, note: '' },
      { axis: 'Support preserved', status: 'ok', value: { preserved: true }, confidence: 'deterministic-literal', method_link: 'docs/architecture.md', implementation: null, note: '' },
      { axis: 'Register fit', status: 'not_available', value: null, confidence: null, method_link: 'docs/architecture.md', implementation: null, note: '' },
      { axis: 'Grammar', status: 'not_available', value: null, confidence: null, method_link: 'docs/architecture.md', implementation: null, note: '' },
      { axis: 'Length delta', status: 'ok', value: { word_delta: 0, char_delta: 0 }, confidence: 'deterministic', method_link: 'docs/architecture.md', implementation: null, note: '' },
    ],
    methods: ['docs/methods/llm-not-final-judge.md'],
  };
  const validOps = [
    { kind: 'replace', original_text: 'Initial', candidate_text: 'Revised' },
  ];

  const badPayloads = [
    {
      label: 'banned I8 aggregate key inside candidate panel value',
      payload: {
        candidate: 'Revised',
        ops: validOps,
        panel: validPanel,
        candidates: [
          {
            text: 'Revised',
            ops: validOps,
            panel: {
              ...validPanel,
              axes: validPanel.axes.map((a, idx) => (idx === 2 ? { ...a, value: { preserved: true, overall_score: 0.9 } } : a)),
            },
            hidden: false,
            filterReason: null,
            index: 0,
          },
        ],
        hidden_count: 0,
        ordering_note: 'Default order by move and register fit, not a verdict.',
      },
    },
    {
      label: 'invalid ops kind inside candidate',
      payload: {
        candidate: 'Revised',
        ops: validOps,
        panel: validPanel,
        candidates: [
          {
            text: 'Revised',
            ops: [{ kind: 'bogus_kind', original_text: 'Initial', candidate_text: 'Revised' }],
            panel: validPanel,
            hidden: false,
            filterReason: null,
            index: 0,
          },
        ],
        hidden_count: 0,
        ordering_note: 'Default order by move and register fit, not a verdict.',
      },
    },
    {
      label: 'banned I8 aggregate word inside ordering_note',
      payload: {
        candidate: 'Revised',
        ops: validOps,
        panel: validPanel,
        candidates: [
          {
            text: 'Revised',
            ops: validOps,
            panel: validPanel,
            hidden: false,
            filterReason: null,
            index: 0,
          },
        ],
        hidden_count: 0,
        ordering_note: 'Ranked by overall_score',
      },
    },
  ];

  for (const tc of badPayloads) {
    const dir = makeTempSamplesDir('vf08-bad-cand-');
    const srv = await startDemoServer({
      dir,
      port: 0,
      enableProposals: true,
      proposalHandler: () => tc.payload,
    });
    try {
      const res = await REAL_FETCH(`${srv.url}api/proposals`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ from: 1, to: 8, text: 'Initial' }),
      });
      assert.ok(
        res.status === 500 || res.status === 502,
        `${tc.label}: expected 500 or 502, got ${res.status}`,
      );
    } finally {
      await srv.close();
      rmSync(dir, { recursive: true, force: true });
    }
  }
});

test('PR #2002 nit #2: invokePythonProposalBridge bounds stderrChunks to 64 KiB without crashing or hanging', async () => {
  const dir = makeTempSamplesDir('vf08-stderr-cap-');
  const noisyScript = join(dir, 'noisy-stderr.sh');
  // Emit >128 KiB to stderr (150 * 1024 bytes) and exit 1
  writeFileSync(
    noisyScript,
    '#!/usr/bin/env bash\nhead -c 153600 /dev/zero | tr "\\0" "E" >&2\nexit 1\n',
    'utf8',
  );
  chmodSync(noisyScript, 0o755);

  const prevPythonBin = process.env.PYTHON_BIN;
  process.env.PYTHON_BIN = noisyScript;
  const srv = await startDemoServer({
    dir,
    port: 0,
    enableProposals: true,
    proposalLlmUrl: 'http://127.0.0.1:9292/v1',
    proposalLlmModel: 'test-model',
    proposalTimeoutMs: 10000,
  });
  try {
    const res = await REAL_FETCH(`${srv.url}api/proposals`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ from: 1, to: 10, text: 'Initial synthetic' }),
    });
    assert.equal(res.status, 500);
    const body = await res.json();
    assert.equal(typeof body.error, 'string');
    assert.ok(
      Buffer.byteLength(body.error, 'utf8') <= 65536 + 256,
      `expected stderr error to be bounded to ~64 KiB, got ${Buffer.byteLength(body.error, 'utf8')} bytes`,
    );
  } finally {
    if (prevPythonBin === undefined) delete process.env.PYTHON_BIN;
    else process.env.PYTHON_BIN = prevPythonBin;
    await srv.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test('PR #2003 nit #2: explicit null action.panel does NOT fall back to activeProposal fallbackPanel in edit log', async () => {
  const fallbackPanel = {
    axes: [
      {
        axis: 'Support preserved',
        status: 'ok',
        value: { preserved: true, missing: {}, added: {} },
        confidence: 'deterministic-literal',
        method_link: 'docs/architecture.md#59-proposals-and-verification',
      },
      {
        axis: 'Length delta',
        status: 'ok',
        value: { original_words: 6, candidate_words: 7, word_delta: 1, original_chars: 48, candidate_chars: 52, char_delta: 4 },
        confidence: 'deterministic',
        method_link: 'docs/architecture.md#59-proposals-and-verification',
      },
    ],
    methods: ['docs/methods/llm-not-final-judge.md'],
  };

  const ctx = await bootDemo('pr2003-nit2-null-panel', {
    proposalsEnabled: true,
    editLogEnabled: true,
    proposalResponse: (body) => jsonRes({
      from: body.from,
      to: body.to,
      original: body.text,
      candidate: 'Candidate one with panel.',
      ops: [{ kind: 'replace', original_text: body.text, candidate_text: 'Candidate one with panel.' }],
      panel: fallbackPanel,
      generation_run_id: 'run-pr2003-nit2',
      candidates: [
        {
          index: 0,
          text: 'Candidate one with panel.',
          ops: [{ kind: 'replace', original_text: body.text, candidate_text: 'Candidate one with panel.' }],
          panel: fallbackPanel,
          hidden: false,
        },
        {
          index: 1,
          text: 'Candidate two without panel.',
          ops: [{ kind: 'replace', original_text: body.text, candidate_text: 'Candidate two without panel.' }],
          panel: null,
          hidden: false,
        },
      ],
    }),
  });

  try {
    const { demoState, postedEditLogs } = ctx;
    const view = demoState.editor.view;
    const range = findTextRange(view.state.doc, 'Initial synthetic paragraph for testing proposals.');
    assert.ok(range);
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, range.from, range.to)));

    pressModShiftP(view);
    for (let i = 0; i < 150 && !demoState.activeProposalPanel; i += 1) await wait(10);
    const panel = demoState.activeProposalPanel;
    assert.ok(panel, 'proposal panel must mount');

    // Switch to Candidate 2 (which has panel: null) and accept
    const cand2Btn = /** @type {HTMLButtonElement} */ (panel.querySelector('.proposal-candidate-btn[data-candidate-index="1"]'));
    assert.ok(cand2Btn);
    cand2Btn.click();
    /** @type {HTMLButtonElement} */ (panel.querySelector('button[data-action="accept"]')).click();
    await demoState.flushEditLog();

    assert.equal(postedEditLogs.length, 1);
    assert.equal(postedEditLogs[0].action, 'accept');
    assert.equal(postedEditLogs[0].candidate, 'Candidate two without panel.');
    assert.deepEqual(
      postedEditLogs[0].panel_values,
      { proposal_id: 'run-pr2003-nit2', outcome: 'accept' },
      'explicit null action.panel must NOT fall back to fallbackPanel (only I7 proposal_id/outcome provenance)',
    );
  } finally {
    ctx.cleanup();
  }
});

// ---------------------------------------------------------------------------
// 10. GE-02 exemplar conditioning & GE-01 neighbour context wiring
// ---------------------------------------------------------------------------
test('GE-02/GE-01 server opt-in: forwards exemplars_path, exemplar_limit, document_id, section_type, move, neighbours and returns validated exemplar_ids excluding current_document_id', async () => {
  const dir = makeTempSamplesDir('ge02-exemplar-srv-');
  const exemplarsFile = join(dir, 'exemplars.jsonl');
  writeFileSync(
    exemplarsFile,
    [
      JSON.stringify({
        id: 'ex-decoy-same-doc',
        document_id: 'doc-current',
        section_type: 'methods',
        move: 'context',
        text: 'DECOY_SAME_DOC_MUST_NOT_APPEAR',
      }),
      JSON.stringify({
        id: 'ex-other-1',
        document_id: 'doc-other-1',
        section_type: 'methods',
        move: 'context',
        text: 'OTHER_DOC_EXEMPLAR_ONE',
      }),
      JSON.stringify({
        id: 'ex-other-2',
        document_id: 'doc-other-2',
        section_type: 'methods',
        move: 'context',
        text: 'OTHER_DOC_EXEMPLAR_TWO',
      }),
    ].join('\n') + '\n',
    'utf8',
  );

  const seenPrompts = [];
  let callIndex = 0;
  const fakeLlmServer = createHttpServer((req, res) => {
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      callIndex += 1;
      const body = JSON.parse(Buffer.concat(chunks).toString('utf8'));
      const msgs = body.messages ?? [];
      seenPrompts.push(msgs[msgs.length - 1]?.content ?? '');
      const candidate = callIndex % 2 === 1
        ? 'Revised exemplar-conditioned passage.'
        : 'Alternative exemplar-conditioned passage.';
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({
        id: `chatcmpl-ge02-${callIndex}`,
        choices: [{ index: 0, message: { role: 'assistant', content: candidate } }],
      }));
    });
  });
  await new Promise((resolveStart, rejectStart) => {
    fakeLlmServer.once('error', rejectStart);
    fakeLlmServer.listen(0, '127.0.0.1', () => resolveStart(undefined));
  });
  const addr = fakeLlmServer.address();
  const fakeLlmUrl = `http://127.0.0.1:${typeof addr === 'object' && addr ? addr.port : 0}/v1`;

  const srv = await startDemoServer({
    dir,
    port: 0,
    enableProposals: true,
    proposalLlmUrl: fakeLlmUrl,
    proposalLlmModel: 'test-model',
    proposalCandidates: 2,
    proposalTimeoutMs: 15000,
    proposalExemplarsPath: exemplarsFile,
  });
  try {
    assert.equal(srv.proposalExemplarsPath, exemplarsFile);
    assert.equal(srv.proposalExemplarLimit, 3);

    const apiRes = await REAL_FETCH(`${srv.url}api/proposals`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        from: 1,
        to: 35,
        text: 'Core synthetic paragraph to revise.',
        document_id: 'doc-current',
        section_type: 'methods',
        move: 'context',
        neighbours_before: ['NEIGHBOUR_BEFORE_SENTENCE'],
        neighbours_after: ['NEIGHBOUR_AFTER_SENTENCE'],
      }),
    });
    assert.equal(apiRes.status, 200);
    const data = await apiRes.json();
    assert.deepEqual(data.exemplar_ids, ['ex-other-1', 'ex-other-2']);
    assert.match(data.generation_run_id, /^[0-9a-f]{64}$/);
    assert.ok(seenPrompts.length >= 1);
    assert.match(seenPrompts[0], /OTHER_DOC_EXEMPLAR_ONE/);
    assert.match(seenPrompts[0], /OTHER_DOC_EXEMPLAR_TWO/);
    assert.doesNotMatch(seenPrompts[0], /DECOY_SAME_DOC_MUST_NOT_APPEAR/);
    assert.match(seenPrompts[0], /NEIGHBOUR_BEFORE_SENTENCE/);
    assert.match(seenPrompts[0], /NEIGHBOUR_AFTER_SENTENCE/);
  } finally {
    await srv.close();
    await new Promise((done) => fakeLlmServer.close(() => done(undefined)));
    rmSync(dir, { recursive: true, force: true });
  }
});

test('GE-02 fail-closed validation: rejects malformed exemplar_ids from bridge with 500/502', async () => {
  const dir = makeTempSamplesDir('ge02-bad-exids-');
  const badBridgeScript = join(dir, 'bad-exemplar-ids.sh');
  const validPanel = {
    axes: [
      { axis: 'Move preserved', status: 'not_available', value: null, confidence: null, method_link: 'docs/architecture.md', implementation: null, note: '' },
      { axis: 'Meaning preserved', status: 'not_available', value: null, confidence: null, method_link: 'docs/architecture.md', implementation: null, note: '' },
      { axis: 'Support preserved', status: 'ok', value: { preserved: true }, confidence: 'deterministic-literal', method_link: 'docs/architecture.md', implementation: null, note: '' },
      { axis: 'Register fit', status: 'not_available', value: null, confidence: null, method_link: 'docs/architecture.md', implementation: null, note: '' },
      { axis: 'Grammar', status: 'not_available', value: null, confidence: null, method_link: 'docs/architecture.md', implementation: null, note: '' },
      { axis: 'Length delta', status: 'ok', value: { word_delta: 0, char_delta: 0 }, confidence: 'deterministic', method_link: 'docs/architecture.md', implementation: null, note: '' },
    ],
    methods: ['docs/methods/llm-not-final-judge.md'],
  };
  const payload = JSON.stringify({
    candidate: 'Revised',
    ops: [{ kind: 'replace', original_text: 'Initial', candidate_text: 'Revised' }],
    panel: validPanel,
    generation_run_id: 'a'.repeat(64),
    candidates_count: 1,
    dropped_count: 0,
    model: 'test-model',
    exemplar_ids: [123],
  });
  writeFileSync(badBridgeScript, `#!/usr/bin/env bash\ncat >/dev/null\nprintf '%s\\n' '${payload}'\n`, 'utf8');
  chmodSync(badBridgeScript, 0o755);

  const prevPythonBin = process.env.PYTHON_BIN;
  process.env.PYTHON_BIN = badBridgeScript;
  const srv = await startDemoServer({
    dir,
    port: 0,
    enableProposals: true,
    proposalLlmUrl: 'http://127.0.0.1:9292/v1',
    proposalLlmModel: 'test-model',
    proposalTimeoutMs: 10000,
  });
  try {
    const res = await REAL_FETCH(`${srv.url}api/proposals`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ from: 1, to: 8, text: 'Initial' }),
    });
    assert.ok(res.status === 500 || res.status === 502, `expected 500 or 502, got ${res.status}`);
  } finally {
    if (prevPythonBin === undefined) delete process.env.PYTHON_BIN;
    else process.env.PYTHON_BIN = prevPythonBin;
    await srv.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test('GE-02 I6 default-OFF: proposalExemplarsPath without enableProposals stays 403', async () => {
  const dir = makeTempSamplesDir('ge02-i6-off-');
  const exemplarsFile = join(dir, 'exemplars.jsonl');
  writeFileSync(exemplarsFile, '', 'utf8');
  const srv = await startDemoServer({
    dir,
    port: 0,
    proposalExemplarsPath: exemplarsFile,
    proposalLlmUrl: 'http://127.0.0.1:9292/v1',
    proposalLlmModel: 'test-model',
  });
  try {
    assert.equal(srv.enableProposals, false);
    const res = await REAL_FETCH(`${srv.url}api/proposals`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ from: 1, to: 10, text: 'Initial synthetic' }),
    });
    assert.equal(res.status, 403);
  } finally {
    await srv.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test('D-219: editLogContextFor and buildProposalSignalsContext match <blockId>::s<idx> live signals to parent nodeId', async () => {
  let batchServed = false;
  const ctx = await bootDemo('d219-sentence-signals-context', {
    proposalsEnabled: true,
    editLogEnabled: true,
    liveSignalsForBatch: (body) => {
      batchServed = true;
      const items = Array.isArray(body) ? body : (Array.isArray(body?.items) ? body.items : []);
      return items.map((item) => {
        const rawId = String(item.node_id ?? '');
        const sentId = /::s\d+$/.test(rawId) ? rawId : `${rawId}::s0`;
        return {
          node_id: sentId,
          signals: [
            { node_id: sentId, level: 'sentence', kind: 'move', value: 'finding', confidence: 0.91, method_ref: 'moves/clf', layer: 'provisional' },
            { node_id: sentId, level: 'sentence', kind: 'section_type', value: 'results', confidence: 0.89, method_ref: 'section/clf', layer: 'provisional' },
          ],
        };
      });
    },
  });
  try {
    for (let i = 0; i < 100 && !batchServed; i += 1) {
      await wait(20);
    }
    assert.equal(batchServed, true, 'live analysis batch must have been fetched');
    await wait(50);

    const view = ctx.demoState.editor.view;
    const range = findTextRange(view.state.doc, 'Initial synthetic paragraph');
    assert.ok(range, 'target paragraph range must exist');
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, range.from, range.to)));

    pressModShiftP(view);
    for (let i = 0; i < 100 && ctx.proposalRequests.length === 0; i += 1) {
      await wait(20);
    }
    assert.equal(ctx.proposalRequests.length, 1, 'Mod+Shift+P must trigger one POST /api/proposals');
    const req = ctx.proposalRequests[0];
    assert.ok(req.signals_context && Array.isArray(req.signals_context.signals), 'proposal request must include signals_context from sentence-level live signals');
    const kinds = req.signals_context.signals.map((s) => s.kind);
    assert.ok(kinds.includes('move'), 'signals_context must include sentence-level move signal');
    assert.ok(kinds.includes('section_type'), 'signals_context must include sentence-level section_type signal');

    // Accept the proposal to trigger EL-01 edit-log emission via editLogContextFor
    let acceptBtn = null;
    for (let i = 0; i < 100; i += 1) {
      acceptBtn = ctx.demoState.activeProposalPanel?.querySelector('button[data-action="accept"]') ?? null;
      if (acceptBtn) break;
      await wait(20);
    }
    assert.ok(acceptBtn, 'proposal accept button must appear');
    /** @type {HTMLButtonElement} */ (acceptBtn).click();
    await ctx.demoState.flushEditLog();
    for (let i = 0; i < 50 && ctx.postedEditLogs.length === 0; i += 1) {
      await wait(20);
    }
    assert.ok(ctx.postedEditLogs.length >= 1, 'accepting proposal must emit an EL-01 edit-log entry');
    const entry = ctx.postedEditLogs[0];
    assert.equal(entry.move, 'finding', 'editLogContextFor must extract move from sentence-level live signal');
    assert.equal(entry.section_type, 'results', 'editLogContextFor must extract section_type from sentence-level live signal');
  } finally {
    ctx.cleanup();
  }
});
