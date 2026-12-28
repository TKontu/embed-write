// @ts-check
// R313/A947 (D211-M4b-ui: GE-05, UX-01..04, VF-01..08, EL-02, I3, I5, I6, I7, I8, I9, D-197):
// Offline HTTP SSE server tests + in-memory mocked fetch jsdom UI tests (anti-hang rule!).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { createServer as createHttpServer } from 'node:http';
import { copyFileSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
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
    [
      '# Alpha Report',
      '',
      'Leading context paragraph before the target.',
      '',
      'Initial synthetic paragraph for testing streaming proposals.',
      '',
      'Trailing context paragraph after the target.',
      '',
    ].join('\n'),
    'utf8',
  );
  copyFileSync(join(DEFAULT_DIR, 'genre.json'), join(dir, 'genre.json'));
  copyFileSync(join(DEFAULT_DIR, 'legend.json'), join(dir, 'legend.json'));
  return dir;
}

/** Parse SSE text into { event, data } frames. */
function parseSseFrames(raw) {
  const frames = [];
  for (const block of raw.split(/\r?\n\r?\n/)) {
    const trimmed = block.trim();
    if (!trimmed) continue;
    let event = 'message';
    const dataLines = [];
    for (const line of trimmed.split(/\r?\n/)) {
      if (line.startsWith('event:')) event = line.slice('event:'.length).trim();
      else if (line.startsWith('data:')) dataLines.push(line.slice('data:'.length).trim());
    }
    if (dataLines.length > 0) {
      frames.push({ event, data: JSON.parse(dataLines.join('\n')) });
    }
  }
  return frames;
}

function makeSamplePanel(wordDelta = 0, charDelta = 0) {
  return {
    axes: [
      { axis: 'Move preserved', status: 'not_available', value: null, confidence: null, method_link: 'docs/architecture.md#59-proposals-and-verification', implementation: null, note: 'Gated behind G-02.' },
      { axis: 'Meaning preserved', status: 'not_available', value: null, confidence: null, method_link: 'docs/architecture.md#59-proposals-and-verification', implementation: null, note: 'Gated behind G-08.' },
      { axis: 'Support preserved', status: 'ok', value: { preserved: true, missing: {}, added: {} }, confidence: 'deterministic-literal', method_link: 'docs/architecture.md#59-proposals-and-verification', implementation: 'deterministic', note: '' },
      { axis: 'Register fit', status: 'not_available', value: null, confidence: null, method_link: 'docs/architecture.md#59-proposals-and-verification', implementation: null, note: 'Gated behind G-03.' },
      { axis: 'Grammar', status: 'not_available', value: null, confidence: null, method_link: 'docs/architecture.md#59-proposals-and-verification', implementation: null, note: 'Optional.' },
      { axis: 'Length delta', status: 'ok', value: { original_words: 8, candidate_words: 8 + wordDelta, word_delta: wordDelta, original_chars: 58, candidate_chars: 58 + charDelta, char_delta: charDelta }, confidence: 'deterministic', method_link: 'docs/architecture.md#59-proposals-and-verification', implementation: 'deterministic', note: '' },
    ],
    methods: ['docs/methods/llm-not-final-judge.md'],
  };
}

/**
 * Boot an isolated instance of editor/demo/app.js in jsdom against an in-memory mocked fetch.
 * @param {string} caseTag
 * @param {{
 *   proposalsEnabled?: boolean,
 *   proposalsStreaming?: boolean,
 *   editLogEnabled?: boolean,
 *   streamHandler?: (body: any, init: RequestInit | undefined) => Promise<Response> | Response,
 *   legacyHandler?: (body: any, init: RequestInit | undefined) => Promise<Response> | Response,
 * }} [opts]
 */
async function bootMockedDemo(caseTag, opts = {}) {
  setupDom({ url: 'http://localhost/?autosave=0&watch=0' });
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
    'alpha.md': [
      '# Alpha Report',
      '',
      'Leading context paragraph before the target.',
      '',
      'Initial synthetic paragraph for testing streaming proposals.',
      '',
      'Trailing context paragraph after the target.',
      '',
    ].join('\n'),
  };
  const streamRequests = [];
  const legacyRequests = [];
  const postedEditLogs = [];
  const proposalsEnabled = opts.proposalsEnabled !== false;
  const proposalsStreaming = opts.proposalsStreaming !== false;
  const editLogEnabled = opts.editLogEnabled === true;

  globalThis.fetch = async (url, init) => {
    const parsed = new URL(String(url), 'http://localhost');
    const pathname = parsed.pathname;
    const method = (init?.method ?? 'GET').toUpperCase();

    if (pathname === '/api/legend') return jsonRes(LEGEND);
    if (pathname === '/api/genre') return jsonRes(GENRE);
    if (pathname === '/api/samples') return jsonRes({ samples: Object.keys(samples) });
    if (pathname === '/api/proposals/status') {
      return jsonRes({
        enabled: proposalsEnabled,
        mode: proposalsEnabled ? 'offline-stub' : 'disabled',
        streaming: proposalsEnabled && proposalsStreaming,
      });
    }
    if (pathname === '/api/proposals/stream' && method === 'POST') {
      const body = JSON.parse(String(init?.body ?? '{}'));
      streamRequests.push({ body, signal: init?.signal });
      if (opts.streamHandler) return opts.streamHandler(body, init);
      const candidate = body.text.replace('Initial', 'Revised');
      const sse = [
        `event: token\ndata: ${JSON.stringify({ candidate_index: 0, delta: 'Revised ' })}\n\n`,
        `event: token\ndata: ${JSON.stringify({ candidate_index: 0, delta: 'synthetic paragraph' })}\n\n`,
        `event: result\ndata: ${JSON.stringify({
          from: body.from,
          to: body.to,
          original: body.text,
          candidate,
          ops: [
            { kind: 'replace', original_text: 'Initial ', candidate_text: 'Revised ' },
            { kind: 'equal', original_text: body.text.slice('Initial '.length), candidate_text: body.text.slice('Initial '.length) },
          ],
          panel: makeSamplePanel(0, 0),
          generation_run_id: 'a'.repeat(64),
        })}\n\n`,
      ].join('');
      return new Response(sse, {
        status: 200,
        headers: { 'content-type': 'text/event-stream; charset=utf-8' },
      });
    }
    if (pathname === '/api/proposals' && method === 'POST') {
      const body = JSON.parse(String(init?.body ?? '{}'));
      legacyRequests.push({ body, signal: init?.signal });
      if (opts.legacyHandler) return opts.legacyHandler(body, init);
      const candidate = body.text.replace('Initial', 'Fallback');
      return jsonRes({
        from: body.from,
        to: body.to,
        original: body.text,
        candidate,
        ops: [
          { kind: 'replace', original_text: 'Initial ', candidate_text: 'Fallback ' },
          { kind: 'equal', original_text: body.text.slice('Initial '.length), candidate_text: body.text.slice('Initial '.length) },
        ],
        panel: makeSamplePanel(0, 1),
        generation_run_id: 'b'.repeat(64),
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
    if (pathname.startsWith('/api/moves/')) return jsonRes([{ block: 2, move: 'context' }]);
    if (pathname.startsWith('/api/corrections/')) return jsonRes([]);
    return jsonRes({ error: 'not found' }, 404);
  };

  const { demoState } = await import(`../demo/app.js?${caseTag}`);
  for (let i = 0; i < 300 && !(demoState.editor && /^Loaded/.test(document.getElementById('status')?.textContent ?? '')); i += 1) {
    await wait(10);
  }
  await wait(40);
  assert.ok(demoState.editor, `editor should mount (${caseTag})`);

  return {
    demoState,
    streamRequests,
    legacyRequests,
    postedEditLogs,
    cleanup: () => {
      globalThis.fetch = REAL_FETCH;
    },
  };
}

// ---------------------------------------------------------------------------
// 1. Server I6 default-OFF and GET /api/proposals/status streaming flag
// ---------------------------------------------------------------------------
test('D211-M4b server I6 default-OFF: POST /api/proposals/stream returns 403 and status reports streaming=false', async () => {
  const dir = makeTempSamplesDir('m4b-srv-off-');
  const srv = await startDemoServer({ dir, port: 0 });
  try {
    const statusRes = await REAL_FETCH(`${srv.url}api/proposals/status`);
    assert.equal(statusRes.status, 200);
    const statusBody = await statusRes.json();
    assert.equal(statusBody.enabled, false);
    assert.equal(statusBody.mode, 'disabled');
    assert.equal(statusBody.streaming, false);

    const streamRes = await REAL_FETCH(`${srv.url}api/proposals/stream`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ from: 1, to: 10, text: 'Initial synthetic' }),
    });
    assert.equal(streamRes.status, 403);
    const body = await streamRes.json();
    assert.equal(body.enabled, false);
  } finally {
    await srv.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

// ---------------------------------------------------------------------------
// 2. Server SSE streaming in offline-stub mode + M4 request validation + I8 rejection
// ---------------------------------------------------------------------------
test('D211-M4b server opt-in: GET status exposes streaming=true, POST /api/proposals/stream emits token+result SSE frames, rejects I8 signals_context and invalid M4 options', async () => {
  const dir = makeTempSamplesDir('m4b-srv-on-');
  const srv = await startDemoServer({ dir, port: 0, enableProposals: true });
  try {
    const statusRes = await REAL_FETCH(`${srv.url}api/proposals/status`);
    assert.equal(statusRes.status, 200);
    const statusBody = await statusRes.json();
    assert.equal(statusBody.enabled, true);
    assert.equal(statusBody.mode, 'offline-stub');
    assert.equal(statusBody.streaming, true);

    // Reject I8 forbidden aggregate key in signals_context (400)
    const i8Res = await REAL_FETCH(`${srv.url}api/proposals/stream`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        from: 1,
        to: 20,
        text: 'Initial synthetic text.',
        signals_context: { nested: { overall_score: 0.9 } },
      }),
    });
    assert.equal(i8Res.status, 400);

    // Reject invalid prompt_format, prefer_support_preserved, dedup_cutoff, oversized signals_context
    const badM4Payloads = [
      { from: 1, to: 20, text: 'Initial text.', prompt_format: 'unknown_format' },
      { from: 1, to: 20, text: 'Initial text.', prefer_support_preserved: 'yes' },
      { from: 1, to: 20, text: 'Initial text.', dedup_cutoff: 0 },
      { from: 1, to: 20, text: 'Initial text.', dedup_cutoff: 1.5 },
      { from: 1, to: 20, text: 'Initial text.', signals_context: 'not-an-object' },
      { from: 1, to: 20, text: 'Initial text.', signals_context: { big: 'x'.repeat(70 * 1024) } },
    ];
    for (const payload of badM4Payloads) {
      const badRes = await REAL_FETCH(`${srv.url}api/proposals/stream`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(payload),
      });
      assert.equal(badRes.status, 400, `expected 400 for ${JSON.stringify(payload).slice(0, 120)}`);
    }

    // Valid SSE stream request -> token frame(s) + validated result frame
    const original = 'Initial synthetic paragraph for testing streaming proposals.';
    const streamRes = await REAL_FETCH(`${srv.url}api/proposals/stream`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        from: 10,
        to: 68,
        text: original,
        prompt_format: 'structured_text',
        prefer_support_preserved: true,
        dedup_cutoff: 0.990,
        signals_context: { move: 'context', support_flags: 0 },
      }),
    });
    assert.equal(streamRes.status, 200);
    assert.match(streamRes.headers.get('content-type') ?? '', /text\/event-stream/);
    assert.equal(streamRes.headers.get('cache-control'), 'no-cache');
    assert.equal(streamRes.headers.get('x-accel-buffering'), 'no');

    const rawSse = await streamRes.text();
    const frames = parseSseFrames(rawSse);
    const tokenFrames = frames.filter((f) => f.event === 'token');
    const resultFrames = frames.filter((f) => f.event === 'result');
    assert.ok(tokenFrames.length >= 1, 'expected at least 1 SSE token frame');
    assert.equal(resultFrames.length, 1, 'expected exactly 1 SSE result frame');
    const result = resultFrames[0].data;
    assert.equal(result.from, 10);
    assert.equal(result.to, 68);
    assert.equal(result.original, original);
    assert.equal(typeof result.candidate, 'string');
    assert.ok(Array.isArray(result.ops) && result.ops.length > 0);
    assert.equal(result.panel?.axes?.length, 6);
    assert.equal(FORBIDDEN_I8_KEY_RE.test(JSON.stringify(result)), false);
  } finally {
    await srv.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

// ---------------------------------------------------------------------------
// 3. Server GE-05 cancellation: client abort terminates spawned proposal_bridge child
// ---------------------------------------------------------------------------
test('D211-M4b server GE-05 cancellation: client disconnect kills in-flight proposal_bridge child cleanly', async () => {
  const dir = makeTempSamplesDir('m4b-srv-cancel-');
  let upstreamClosed = false;
  let upstreamStartedResolve;
  const upstreamStarted = new Promise((r) => { upstreamStartedResolve = r; });

  // Fake local LLM SSE server that emits 1 token and then stalls until client disconnects
  const llmServer = createHttpServer((req, res) => {
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      res.writeHead(200, { 'content-type': 'text/event-stream; charset=utf-8' });
      res.write(`data: ${JSON.stringify({ choices: [{ delta: { content: 'Streamed ' } }] })}\n\n`);
      upstreamStartedResolve();
      req.on('close', () => { upstreamClosed = true; });
      res.on('close', () => { upstreamClosed = true; });
    });
  });
  await new Promise((resolveStart, rejectStart) => {
    llmServer.once('error', rejectStart);
    llmServer.listen(0, '127.0.0.1', () => resolveStart());
  });
  const llmPort = /** @type {import('node:net').AddressInfo} */ (llmServer.address()).port;

  const srv = await startDemoServer({
    dir,
    port: 0,
    enableProposals: true,
    proposalLlmUrl: `http://127.0.0.1:${llmPort}/v1`,
    proposalLlmModel: 'test-stream-model',
    proposalCandidates: 1,
    proposalTimeoutMs: 15_000,
  });

  try {
    const ac = new AbortController();
    const fetchPromise = REAL_FETCH(`${srv.url}api/proposals/stream`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      signal: ac.signal,
      body: JSON.stringify({
        from: 10,
        to: 40,
        text: 'Initial synthetic paragraph.',
      }),
    });

    await upstreamStarted;
    const response = await fetchPromise;
    assert.equal(response.status, 200);
    const reader = response.body.getReader();
    const firstChunk = await reader.read();
    assert.equal(firstChunk.done, false);
    const chunkText = new TextDecoder().decode(firstChunk.value);
    assert.match(chunkText, /event: token/);

    // Abort client mid-stream
    ac.abort();
    try { await reader.cancel(); } catch { /* expected */ }

    for (let i = 0; i < 60 && !upstreamClosed; i += 1) await wait(50);
    assert.equal(upstreamClosed, true, 'aborting SSE client must terminate proposal_bridge child and close upstream LLM socket');
  } finally {
    await srv.close();
    llmServer.closeAllConnections?.();
    await new Promise((r) => llmServer.close(() => r()));
    rmSync(dir, { recursive: true, force: true });
  }
});

// ---------------------------------------------------------------------------
// 4. Client jsdom UI: streaming preview, mid-stream Cancel (0 doc mutations),
//    completion -> word-diff + 6-axis VF-07 panel + EL-02 I7 Accept + Undo
// ---------------------------------------------------------------------------
test('D211-M4b client jsdom: streaming preview -> Cancel (0 doc steps) -> stream to result -> VF-07 panel -> Accept -> EL-02 I7 + Undo', async () => {
  let holdStreamResolve = null;
  let streamCall = 0;
  let firstRequestAborted = false;

  const ctx = await bootMockedDemo('m4b-client-stream-flow', {
    proposalsEnabled: true,
    proposalsStreaming: true,
    editLogEnabled: true,
    streamHandler: (body, init) => {
      streamCall += 1;
      if (streamCall === 1) {
        // First call: ReadableStream that yields one token then waits for abort
        const encoder = new TextEncoder();
        const stream = new ReadableStream({
          start(controller) {
            controller.enqueue(encoder.encode(`event: token\ndata: ${JSON.stringify({ candidate_index: 0, delta: 'Drafting partial ' })}\n\n`));
            init?.signal?.addEventListener('abort', () => {
              firstRequestAborted = true;
              try { controller.error(new DOMException('Aborted', 'AbortError')); } catch { /* closed */ }
              holdStreamResolve?.();
            });
          },
        });
        return new Response(stream, {
          status: 200,
          headers: { 'content-type': 'text/event-stream; charset=utf-8' },
        });
      }
      // Second call: stream two tokens then final result
      const candidate = body.text.replace('Initial', 'Revised');
      const encoder = new TextEncoder();
      const stream = new ReadableStream({
        start(controller) {
          controller.enqueue(encoder.encode(`event: token\ndata: ${JSON.stringify({ candidate_index: 0, delta: 'Revised ' })}\n\n`));
          controller.enqueue(encoder.encode(`event: token\ndata: ${JSON.stringify({ candidate_index: 0, delta: 'synthetic paragraph' })}\n\n`));
          controller.enqueue(encoder.encode(`event: result\ndata: ${JSON.stringify({
            from: body.from,
            to: body.to,
            original: body.text,
            candidate,
            ops: [
              { kind: 'replace', original_text: 'Initial ', candidate_text: 'Revised ' },
              { kind: 'equal', original_text: body.text.slice('Initial '.length), candidate_text: body.text.slice('Initial '.length) },
            ],
            panel: makeSamplePanel(0, 0),
            generation_run_id: 'c'.repeat(64),
          })}\n\n`));
          controller.close();
        },
      });
      return new Response(stream, {
        status: 200,
        headers: { 'content-type': 'text/event-stream; charset=utf-8' },
      });
    },
  });

  try {
    const { demoState, streamRequests, postedEditLogs } = ctx;
    assert.equal(demoState.proposalsEnabled, true);
    assert.equal(demoState.proposalsStreaming, true);

    const view = demoState.editor.view;
    const origMd = demoState.editor.getMarkdown();
    const origHash = sha256(origMd);

    const target = 'Initial synthetic paragraph for testing streaming proposals.';
    const range = findTextRange(view.state.doc, target);
    assert.ok(range);
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, range.from, range.to)));

    // 1. Trigger Mod-Shift-P -> streaming preview mounts immediately with Cancel button
    pressModShiftP(view);
    for (let i = 0; i < 100 && !document.querySelector('[data-proposal-cancel]'); i += 1) await wait(10);

    const cancelBtn = /** @type {HTMLButtonElement | null} */ (document.querySelector('[data-proposal-cancel]'));
    assert.ok(cancelBtn, 'streaming preview must mount Cancel button [data-proposal-cancel]');
    // Wait for first streamed token text to appear
    for (let i = 0; i < 100 && !(document.querySelector('.proposal-streaming')?.textContent ?? '').includes('Drafting partial'); i += 1) {
      await wait(10);
    }
    const streamingEl = document.querySelector('.proposal-streaming');
    assert.ok(streamingEl, 'streaming preview box must exist');
    assert.match(streamingEl.textContent ?? '', /Drafting partial/);
    // Zero inline styles (I3)
    const inlineStyled = [streamingEl, ...streamingEl.querySelectorAll('*')].filter((el) => Boolean(el.getAttribute('style')));
    assert.equal(inlineStyled.length, 0, 'streaming preview must have zero inline styles (I3)');
    // Verify neighbours were extracted and sent
    assert.equal(streamRequests.length, 1);
    assert.deepEqual(streamRequests[0].body.neighbours_before, ['Leading context paragraph before the target.']);
    assert.deepEqual(streamRequests[0].body.neighbours_after, ['Trailing context paragraph after the target.']);
    assert.equal(streamRequests[0].body.prompt_format, 'structured_text');
    assert.equal(streamRequests[0].body.prefer_support_preserved, true);

    // 2. Click Cancel -> aborts fetch, clears preview, 0 doc mutations
    const abortDone = new Promise((r) => { holdStreamResolve = r; });
    cancelBtn.click();
    await abortDone;
    await wait(20);
    assert.equal(firstRequestAborted, true, 'Cancel must abort activeProposalAbortController');
    assert.equal(document.querySelector('.proposal-streaming'), null);
    assert.equal(demoState.activeProposalPanel, null);
    assert.equal(demoState.editor.getMarkdown(), origMd);
    assert.equal(undo(demoState.editor), false, '0 doc steps on mid-stream Cancel');

    // 3. Second Mod-Shift-P -> completes to diff + 6-axis VF-07 panel
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, range.from, range.to)));
    pressModShiftP(view);
    for (let i = 0; i < 100 && !demoState.activeProposalPanel; i += 1) await wait(10);

    assert.ok(demoState.activeProposalPanel, 'completed stream must mount proposal panel');
    assert.equal(document.querySelector('.proposal-streaming'), null, 'streaming preview must be replaced');
    assert.ok(demoState.activeProposalPanel.querySelector('.diff del'));
    assert.ok(demoState.activeProposalPanel.querySelector('.diff ins'));
    assert.equal(demoState.activeProposalPanel.querySelectorAll('.proposal-verification-panel .proposal-axis').length, 6);

    // 4. Accept -> EL-02 I7 provenance logged + Undo restores exact SHA-256
    /** @type {HTMLButtonElement} */ (demoState.activeProposalPanel.querySelector('button[data-action="accept"]')).click();
    await demoState.flushEditLog();
    assert.equal(postedEditLogs.length, 1);
    assert.equal(postedEditLogs[0].action, 'accept');
    assert.equal(postedEditLogs[0].generation_run_id, 'c'.repeat(64));
    assert.equal(postedEditLogs[0].panel_values['Support preserved']?.status, 'ok');
    assert.equal(postedEditLogs[0].panel_values['Length delta']?.status, 'ok');
    assert.equal(undo(demoState.editor), true);
    assert.equal(sha256(demoState.editor.getMarkdown()), origHash);
  } finally {
    ctx.cleanup();
  }
});

// ---------------------------------------------------------------------------
// 5. Client fallback: 404 on /api/proposals/stream falls back cleanly to POST /api/proposals
// ---------------------------------------------------------------------------
test('D211-M4b client jsdom: 404 from /api/proposals/stream falls back to POST /api/proposals', async () => {
  const ctx = await bootMockedDemo('m4b-client-404-fallback', {
    proposalsEnabled: true,
    proposalsStreaming: true,
    streamHandler: () => jsonRes({ error: 'not found' }, 404),
  });
  try {
    const { demoState, streamRequests, legacyRequests } = ctx;
    const view = demoState.editor.view;
    const target = 'Initial synthetic paragraph for testing streaming proposals.';
    const range = findTextRange(view.state.doc, target);
    assert.ok(range);
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, range.from, range.to)));

    pressModShiftP(view);
    for (let i = 0; i < 100 && !demoState.activeProposalPanel; i += 1) await wait(10);

    assert.equal(streamRequests.length, 1);
    assert.equal(legacyRequests.length, 1);
    assert.ok(demoState.activeProposalPanel);
    assert.match(/** @type {HTMLTextAreaElement} */ (demoState.activeProposalPanel.querySelector('textarea')).value, /^Fallback/);
  } finally {
    ctx.cleanup();
  }
});
