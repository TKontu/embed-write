// @ts-check
// R313/A894 (LY-08, D-210 Priority #1, I3, I5, I6, I8, I9, D-197):
// Live debug panel & DisagreementMonitor wiring in editor/demo/app.js backed by
// GET /api/analysis/debug -> Python service.analysis_handler.TwoLayerAnalysisHandler /v1/debug:
// - Live demo mounts #debug-panel-host collapsed by default (aria-expanded="false") when live
//   analysis is enabled, fetches /api/analysis/debug, updates demoState.lastDebugPayload, and
//   renders per-kind DisagreementMonitor rows with 0 ProseMirror doc steps (I5).
// - demoState.refreshLiveDebugPanel() refreshes while preserving open toggle state, auto-refreshes
//   on panel expansion and after applyLiveSignals(), and ignores out-of-order responses via
//   monotonic debugFetchToken.
// - Graceful degradation on 503/404/network error/malformed/I8-polluted payload (0 console errors,
//   0 thrown exceptions, editing unaffected, demoState.lastDebugPayload unchanged on failure).
// - Static build (buildStaticPage), placement mode, and live-analysis-disabled mode keep
//   #debug-panel-host hidden with 0 /api/analysis/debug requests and lastDebugPayload === null.
// - Real offline Python (create_analysis_service + TwoLayerAnalysisHandler + DisagreementMonitor)
//   <-> Node (editor/demo/server.js --analysis-url) <-> editor/demo/app.js loopback round-trip.
// - XSS-safe rendering via textContent, 0 inline colour styles (I3), 0 mutation controls (I5),
//   0 "undefined" strings, and 0 I8/D-197 banned terms.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { setupDom } from './dom.js';
import { buildStaticPage } from '../demo/build-static.js';
import { DEFAULT_DIR, startDemoServer } from '../demo/server.js';

const DEMO_DIR = fileURLToPath(new URL('../demo/', import.meta.url));
const DATA_DIR = fileURLToPath(new URL('../../examples/demo/', import.meta.url));
const REPO_DIR = resolve(fileURLToPath(new URL('../..', import.meta.url)));
const SHARED_VENV_PYTHON = '/work/embed-write/.venv/bin/python';
const LEGEND = JSON.parse(readFileSync(join(DATA_DIR, 'legend.json'), 'utf8'));
const GENRE = JSON.parse(readFileSync(join(DATA_DIR, 'genre.json'), 'utf8'));

const REAL_FETCH = globalThis.fetch;
const sha256 = (text) => createHash('sha256').update(Buffer.from(text, 'utf8')).digest('hex');
const jsonRes = (body, status = 200, headers = {}) => new Response(JSON.stringify(body), {
  status,
  headers: { 'content-type': 'application/json', ...headers },
});
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

const DIRECTIVE_RE = /\b(filler|fluff|cuttable|trim|keep|cut|delete|remove|rewrite|bloat|bloated|verbose|verbosity|wordy|shorten|condense|eliminate|must[_ -]fix|should[_ -](?:cut|trim|delete|remove|rewrite|shorten))\b/i;
const AGGREGATE_KEY_RE = /\b(quality_score|overall_score|combined_score|aggregate_score|overall_disagreement|composite_score|total_score|overall_quality|document_score|writing_score)\b/i;
const COMBINED_DISAGREE_RE = /\b(overall|combined|aggregate|composite)\b/i;

/**
 * Resolve a Python executable portably across local worktrees and CI runners (LP-16).
 */
function resolvePythonBin() {
  const fromEnv = typeof process.env.PYTHON_BIN === 'string' ? process.env.PYTHON_BIN.trim() : '';
  if (fromEnv) return fromEnv;
  const localVenv = resolve(REPO_DIR, '.venv', 'bin', 'python');
  if (existsSync(localVenv)) return localVenv;
  if (existsSync(SHARED_VENV_PYTHON)) return SHARED_VENV_PYTHON;
  return 'python3';
}

const PYTHON_BIN = resolvePythonBin();

function currentBodyHtml() {
  const html = readFileSync(join(DEMO_DIR, 'index.html'), 'utf8');
  return /<body>([\s\S]*)<\/body>/.exec(html)[1].replace(/<script[\s\S]*?<\/script>/g, '');
}

/** @returns {any} */
function makeDebugPayload(overrides = {}) {
  return {
    caches: [
      {
        name: 'slow_cache',
        hits: 3,
        misses: 1,
        evictions: 0,
        size: 2,
        lookups: 4,
        hit_rate: 0.75,
      },
    ],
    latency: [
      {
        operation: 'analysis_on_dirty',
        count: 2,
        total_recorded: 2,
        min_ms: 4.5,
        p50_ms: 6.0,
        p95_ms: 7.5,
        max_ms: 7.5,
        mean_ms: 6.0,
        window_size: 200,
      },
    ],
    disagreement: [
      {
        kind: 'move',
        total: 4,
        disagreements: 1,
        rate: 0.25,
        window_size: 200,
      },
      {
        kind: 'register',
        total: 0,
        disagreements: 0,
        rate: null,
        window_size: 200,
      },
    ],
    gates: {
      gates: [
        {
          gate: 'G-03',
          result_exists: true,
          passed: true,
          verdict: 'passed',
          bound_signals: [],
          bound_flags: [],
        },
      ],
      flags: [
        {
          name: 'signal_move',
          gates: ['G-01', 'G-04'],
          enabled: false,
          source: 'signal_flags',
          reason: '',
          compliant: true,
        },
      ],
      violations: [],
      passed_count: 1,
      total_gates: 1,
      results_dir_present: true,
      note: 'Read-only debug panel (I5/I6): all flags compliant; no flags modified.',
    },
    ...overrides,
  };
}

/** Assert strict I3, I5, I8/D-197, and no-"undefined" invariants on a rendered .debug-panel aside. */
function assertDebugPanelInvariants(panel) {
  assert.ok(panel, 'aside.debug-panel must exist');
  const styledNodes = [panel, ...panel.querySelectorAll('[style]')].filter((el) => el.hasAttribute('style'));
  assert.equal(styledNodes.length, 0, 'I3: .debug-panel must have 0 inline style attributes');

  const mutationControls = panel.querySelectorAll('button, input, select, textarea, form');
  assert.equal(mutationControls.length, 0, 'I5: .debug-panel must have 0 mutation/form controls');

  const fullText = panel.textContent ?? '';
  assert.equal(/\bundefined\b/i.test(fullText), false, 'rendered debug panel must contain 0 "undefined" strings');
  assert.equal(DIRECTIVE_RE.test(fullText), false, 'D-197: rendered debug panel must contain 0 directive terms');
  assert.equal(AGGREGATE_KEY_RE.test(fullText), false, 'I8: rendered debug panel must contain 0 aggregate score keys');

  const disagreeSec = panel.querySelector('section[data-debug-section="disagreement"]');
  assert.ok(disagreeSec, 'disagreement section must exist');
  assert.equal(
    COMBINED_DISAGREE_RE.test(disagreeSec.textContent ?? ''),
    false,
    'I8: disagreement section must contain 0 combined/overall/aggregate rate terms',
  );
}

/**
 * Boot an isolated instance of editor/demo/app.js in jsdom with a mock server.
 * @param {string} caseTag
 * @param {{
 *   analysisEnabled?: boolean,
 *   debugHandler?: (reqIndex: number) => Promise<Response> | Response,
 *   batchHandler?: (items: any[]) => Promise<Response> | Response,
 *   samples?: Record<string, string>,
 *   placements?: Record<string, Record<string, unknown>>,
 * }} [opts]
 */
async function bootDemo(caseTag, opts = {}) {
  setupDom({ url: 'http://localhost/?autosave=0&watch=0' });
  document.head.innerHTML = '<style id="legend-css"></style>';
  document.body.innerHTML = currentBodyHtml();

  const samples = opts.samples ?? {
    'alpha.md': '# Alpha Document\n\nFirst synthetic paragraph.\n\nSecond synthetic paragraph.\n',
  };
  const placements = opts.placements ?? {};
  const analysisEnabled = opts.analysisEnabled ?? true;
  const debugRequests = [];
  const batchRequests = [];
  const consoleErrors = [];
  const origConsoleError = console.error;
  console.error = (...args) => { consoleErrors.push(args.join(' ')); origConsoleError(...args); };

  globalThis.fetch = async (url, init) => {
    const rawUrl = String(url);
    const parsed = new URL(rawUrl, 'http://localhost');
    const pathname = parsed.pathname;

    if (pathname === '/api/legend') return jsonRes(LEGEND);
    if (pathname === '/api/genre') return jsonRes(GENRE);
    if (pathname === '/api/samples') return jsonRes({ samples: Object.keys(samples) });
    if (pathname === '/api/analysis/status') {
      return jsonRes({ enabled: analysisEnabled, url: analysisEnabled ? 'http://127.0.0.1:9999' : null });
    }
    if (pathname === '/api/analysis/debug') {
      const idx = debugRequests.length;
      debugRequests.push({ idx, url: rawUrl });
      if (opts.debugHandler) return opts.debugHandler(idx);
      if (!analysisEnabled) return jsonRes({ error: 'disabled' }, 503);
      return jsonRes(makeDebugPayload());
    }
    if (pathname === '/api/analysis/batch') {
      const items = JSON.parse(String(init?.body ?? '[]'));
      batchRequests.push(items);
      if (opts.batchHandler) return opts.batchHandler(items);
      return jsonRes({
        results: items.map((item) => ({
          node_id: item.node_id,
          content_hash: item.content_hash,
          signals: [
            {
              node_id: item.node_id,
              level: 'paragraph',
              kind: 'move',
              value: 'context',
              confidence: 0.85,
              method_ref: 'synth@1',
              layer: 'confirmed',
              computed_at: '2026-12-27T15:00:00Z',
            },
          ],
        })),
      });
    }
    if (pathname.startsWith('/api/sample/')) {
      const name = decodeURIComponent(pathname.slice('/api/sample/'.length));
      if (name in samples) return new Response(samples[name], { status: 200 });
      return jsonRes({ error: 'not found' }, 404);
    }
    if (pathname.startsWith('/api/placement/')) {
      const name = decodeURIComponent(pathname.slice('/api/placement/'.length));
      if (name in placements) return jsonRes(placements[name]);
      return new Response(null, { status: 404 });
    }
    if (pathname.startsWith('/api/sidecar/')) return new Response(null, { status: 204 });
    if (pathname.startsWith('/api/moves/')) return jsonRes([{ block: 1, move: 'context' }]);
    if (pathname.startsWith('/api/corrections/')) return jsonRes([]);
    if (pathname === '/api/edit-log') return jsonRes({ enabled: false }, 503);
    return jsonRes({ error: 'not found' }, 404);
  };

  const { demoState } = await import(`../demo/app.js?${caseTag}`);
  for (let i = 0; i < 300 && !(demoState.editor && /^(Loaded|Live analysis)/.test(document.getElementById('status')?.textContent ?? '')); i += 1) {
    await wait(10);
  }
  await wait(40);
  assert.ok(demoState.editor, `editor should mount (${caseTag})`);

  return {
    demoState,
    debugRequests,
    batchRequests,
    consoleErrors,
    restore: () => {
      console.error = origConsoleError;
      globalThis.fetch = REAL_FETCH;
    },
  };
}

// ---------------------------------------------------------------------------
// 1. Live demo mounts collapsed debug panel, fetches /api/analysis/debug,
//    updates demoState.lastDebugPayload, renders DisagreementMonitor rows, 0 doc steps
// ---------------------------------------------------------------------------
test('LY-08: live demo mounts collapsed debug panel, populates lastDebugPayload & disagreement rows with 0 doc steps', async () => {
  const payload = makeDebugPayload();
  const ctx = await bootDemo('ly08-live-mount', {
    debugHandler: () => jsonRes(payload),
  });
  try {
    const { demoState, debugRequests, consoleErrors } = ctx;
    const host = document.getElementById('debug-panel-host');
    assert.ok(host, '#debug-panel-host must exist');
    assert.equal(host.hidden, false, '#debug-panel-host must be visible when live analysis is enabled');

    const toggle = /** @type {HTMLButtonElement | null} */ (host.querySelector('button.debug-panel-toggle'));
    assert.ok(toggle, 'toggle button must be mounted');
    assert.equal(toggle.getAttribute('aria-expanded'), 'false', 'debug panel must start collapsed by default');

    const body = /** @type {HTMLElement | null} */ (host.querySelector('.debug-panel-body'));
    assert.ok(body);
    assert.equal(body.hidden, true, 'debug panel body must start hidden');

    assert.ok(debugRequests.length >= 1, 'should fetch /api/analysis/debug on live startup');
    assert.equal(typeof demoState.refreshLiveDebugPanel, 'function', 'demoState.refreshLiveDebugPanel must be exposed');
    assert.deepEqual(demoState.lastDebugPayload, payload);
    assert.equal(Object.isFrozen(demoState.lastDebugPayload), true, 'lastDebugPayload must be read-only (frozen)');

    const panel = host.querySelector('aside.debug-panel');
    assertDebugPanelInvariants(panel);

    const rows = [...panel.querySelectorAll('section[data-debug-section="disagreement"] tbody tr')].map((tr) => (
      [...tr.querySelectorAll('td')].map((td) => td.textContent)
    ));
    assert.deepEqual(rows, [
      ['move', '1/4', '25.0%', '200'],
      ['register', '0/0', 'n/a', '200'],
    ]);

    // Refreshing the panel dispatches 0 ProseMirror doc steps (I5)
    let docSteps = 0;
    const view = demoState.editor.view;
    const origDispatch = view.dispatch.bind(view);
    view.dispatch = (tr) => {
      docSteps += tr.steps.length;
      return origDispatch(tr);
    };
    const mdBefore = demoState.editor.getMarkdown();
    const returned = await demoState.refreshLiveDebugPanel();
    assert.deepEqual(returned, payload);
    assert.equal(docSteps, 0, 'I5: refreshLiveDebugPanel must dispatch 0 ProseMirror doc steps');
    assert.equal(demoState.editor.getMarkdown(), mdBefore);
    assert.deepEqual(consoleErrors, []);
  } finally {
    ctx.restore();
  }
});

// ---------------------------------------------------------------------------
// 2. Toggle state preserved across refreshes, auto-refresh on expand &
//    applyLiveSignals(), and out-of-order responses ignored via debugFetchToken
// ---------------------------------------------------------------------------
test('LY-08: refreshLiveDebugPanel preserves open toggle state, refreshes on expand, and ignores out-of-order responses', async () => {
  const payload1 = makeDebugPayload({
    disagreement: [{ kind: 'move', total: 2, disagreements: 1, rate: 0.5, window_size: 200 }],
  });
  const payload2 = makeDebugPayload({
    disagreement: [{ kind: 'move', total: 5, disagreements: 2, rate: 0.4, window_size: 200 }],
  });
  const payloadStale = makeDebugPayload({
    disagreement: [{ kind: 'move', total: 1, disagreements: 1, rate: 1.0, window_size: 200 }],
  });
  const payloadFresh = makeDebugPayload({
    disagreement: [{ kind: 'move', total: 8, disagreements: 1, rate: 0.125, window_size: 200 }],
  });

  let activePayload = payload1;
  /** @type {Array<(res: Response) => void>} */
  const deferredResolvers = [];
  let deferNext = false;

  const ctx = await bootDemo('ly08-toggle-race', {
    debugHandler: () => {
      if (deferNext) {
        deferNext = false;
        return new Promise((resolve) => { deferredResolvers.push(resolve); });
      }
      return jsonRes(activePayload);
    },
  });
  try {
    const { demoState, debugRequests, consoleErrors } = ctx;
    const host = document.getElementById('debug-panel-host');
    const toggle = /** @type {HTMLButtonElement} */ (host.querySelector('button.debug-panel-toggle'));
    const body = /** @type {HTMLElement} */ (host.querySelector('.debug-panel-body'));

    // Expand panel -> triggers automatic refresh
    activePayload = payload2;
    const beforeExpandCount = debugRequests.length;
    toggle.click();
    assert.equal(toggle.getAttribute('aria-expanded'), 'true');
    assert.equal(body.hidden, false);
    await wait(30);
    assert.ok(debugRequests.length > beforeExpandCount, 'expanding panel must trigger automatic refresh');
    assert.equal(toggle.getAttribute('aria-expanded'), 'true', 'open toggle state preserved after expand refresh');
    assert.deepEqual(demoState.lastDebugPayload, payload2);

    // Out-of-order response test: start slow req A, then fast req B; A resolves after B and must be ignored
    deferNext = true;
    const reqA = demoState.refreshLiveDebugPanel();
    assert.equal(deferredResolvers.length, 1);

    activePayload = payloadFresh;
    const resB = await demoState.refreshLiveDebugPanel();
    assert.deepEqual(resB, payloadFresh);
    assert.deepEqual(demoState.lastDebugPayload, payloadFresh);

    // Now resolve stale req A
    deferredResolvers[0](jsonRes(payloadStale));
    await reqA;

    assert.deepEqual(demoState.lastDebugPayload, payloadFresh, 'stale out-of-order response must not overwrite lastDebugPayload');
    const moveRow = host.querySelector('section[data-debug-section="disagreement"] tbody tr[data-disagreement-kind="move"]');
    assert.ok(moveRow?.textContent?.includes('1/8'));
    assert.ok(moveRow?.textContent?.includes('12.5%'));
    // Automatic refresh after applyLiveSignals() (triggered by a document edit -> /api/analysis/batch)
    const payloadAfterBatch = makeDebugPayload({
      disagreement: [{ kind: 'move', total: 10, disagreements: 3, rate: 0.3, window_size: 200 }],
    });
    activePayload = payloadAfterBatch;
    const beforeBatchDebugCount = debugRequests.length;
    const view = demoState.editor.view;
    const insertAt = view.state.doc.content.size - 1;
    view.dispatch(view.state.tr.insertText(' Updated. ', insertAt));
    view.dom.dispatchEvent(new window.FocusEvent('blur'));
    for (let i = 0; i < 120 && debugRequests.length <= beforeBatchDebugCount; i += 1) {
      await wait(15);
    }
    await wait(30);
    assert.ok(debugRequests.length > beforeBatchDebugCount, 'applyLiveSignals must trigger automatic debug panel refresh');
    assert.deepEqual(demoState.lastDebugPayload, payloadAfterBatch);
    assert.equal(toggle.getAttribute('aria-expanded'), 'true', 'open toggle state preserved after applyLiveSignals refresh');
    assert.equal(body.hidden, false);
    assert.deepEqual(consoleErrors, []);
  } finally {
    ctx.restore();
  }
});

// ---------------------------------------------------------------------------
// 3. Graceful degradation on 503, 404, network error, malformed, and I8-polluted payloads
// ---------------------------------------------------------------------------
test('LY-08: graceful degradation on 503, 404, network error, malformed JSON, and I8-polluted payload', async () => {
  const validPayload = makeDebugPayload();
  /** @type {'ok' | '503' | '404' | 'throw' | 'malformed' | 'i8'} */
  let mode = 'ok';

  const ctx = await bootDemo('ly08-degrade', {
    debugHandler: () => {
      if (mode === '503') return jsonRes({ error: 'unavailable' }, 503);
      if (mode === '404') return jsonRes({ error: 'not found' }, 404);
      if (mode === 'throw') throw new Error('synthetic network failure');
      if (mode === 'malformed') return jsonRes({ caches: 'not-an-array' });
      if (mode === 'i8') {
        const polluted = makeDebugPayload();
        polluted.disagreement[0].overall_disagreement = 0.5;
        return jsonRes(polluted);
      }
      return jsonRes(validPayload);
    },
  });
  try {
    const { demoState, consoleErrors } = ctx;
    assert.deepEqual(demoState.lastDebugPayload, validPayload);

    for (const badMode of /** @type {const} */ (['503', '404', 'throw', 'malformed', 'i8'])) {
      mode = badMode;
      const result = await demoState.refreshLiveDebugPanel();
      assert.deepEqual(
        result,
        validPayload,
        `mode=${badMode}: refreshLiveDebugPanel must leave lastDebugPayload unchanged`,
      );
      assert.deepEqual(demoState.lastDebugPayload, validPayload);
    }

    // Editing remains unaffected (wait past 150ms liveAnalysisClient debounce so timer does not leak into next test)
    const view = demoState.editor.view;
    const beforeMd = demoState.editor.getMarkdown();
    view.dispatch(view.state.tr.insertText(' Still editable.', view.state.doc.content.size - 1));
    assert.notEqual(demoState.editor.getMarkdown(), beforeMd);
    await wait(220);
    assert.deepEqual(consoleErrors, []);
  } finally {
    ctx.restore();
  }
});

// ---------------------------------------------------------------------------
// 4. Static build, placement mode, and live-analysis-disabled mode:
//    #debug-panel-host stays hidden, 0 /api/analysis/debug requests, lastDebugPayload === null
// ---------------------------------------------------------------------------
test('LY-08: live-analysis-disabled keeps #debug-panel-host hidden with 0 /api/analysis/debug requests', async () => {
  const ctx = await bootDemo('ly08-disabled', { analysisEnabled: false });
  try {
    const { demoState, debugRequests, consoleErrors } = ctx;
    const host = document.getElementById('debug-panel-host');
    assert.ok(host);
    assert.equal(host.hidden, true);
    assert.equal(host.querySelector('.debug-panel'), null);
    assert.equal(demoState.lastDebugPayload, null);
    assert.equal(debugRequests.length, 0);

    const res = await demoState.refreshLiveDebugPanel();
    assert.equal(res, null);
    assert.equal(demoState.lastDebugPayload, null);
    assert.equal(debugRequests.length, 0);
    assert.deepEqual(consoleErrors, []);
  } finally {
    ctx.restore();
  }
});

test('LY-08: static build (buildStaticPage) keeps #debug-panel-host hidden with 0 requests and lastDebugPayload === null', async () => {
  const source = [
    '# Synthetic Static Report',
    '',
    'First synthetic static paragraph for LY-08.',
    '',
    'Second synthetic static paragraph for LY-08.',
    '',
  ].join('\n');
  const target = 'First synthetic static paragraph for LY-08.';
  const other = 'Second synthetic static paragraph for LY-08.';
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

  const tmp = mkdtempSync(join(tmpdir(), 'ly08-static-'));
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

    const { demoState } = await import('../demo/app.js?ly08-static-page');
    for (let i = 0; i < 300 && !(demoState.editor && document.querySelector('.placement-mark')); i += 1) {
      await wait(10);
    }
    const res = await demoState.refreshLiveDebugPanel();

    assert.ok(demoState.editor);
    assert.equal(res, null);
    assert.deepEqual(requests, [], 'I9: static page must make 0 network requests');
    assert.equal(document.getElementById('debug-panel-host')?.hidden, true);
    assert.equal(document.querySelector('.debug-panel'), null);
    assert.equal(demoState.lastDebugPayload, null);
  } finally {
    globalThis.fetch = REAL_FETCH;
    rmSync(tmp, { recursive: true, force: true });
  }
});

test('LY-08: placement mode (even when live analysis is enabled) keeps #debug-panel-host hidden with 0 debug requests', async () => {
  const source = [
    '# Placement Report',
    '',
    'First placement paragraph.',
    '',
    'Second placement paragraph.',
    '',
  ].join('\n');
  const target = 'First placement paragraph.';
  const other = 'Second placement paragraph.';
  const placement = {
    schema: 1,
    row: 'DE-08',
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

  const ctx = await bootDemo('ly08-placement-mode', {
    analysisEnabled: true,
    samples: { 'placed.md': source },
    placements: { 'placed.md': placement },
  });
  try {
    const { demoState, debugRequests, consoleErrors } = ctx;
    assert.ok(document.querySelector('.placement-mark'), 'placement mode must be active');
    const host = document.getElementById('debug-panel-host');
    assert.ok(host);
    assert.equal(host.hidden, true, '#debug-panel-host must stay hidden in placement mode');
    assert.equal(host.querySelector('.debug-panel'), null);
    assert.equal(demoState.lastDebugPayload, null);
    assert.equal(debugRequests.length, 0, '0 /api/analysis/debug requests during placement load');

    const res = await demoState.refreshLiveDebugPanel();
    assert.equal(res, null);
    assert.equal(debugRequests.length, 0, '0 /api/analysis/debug requests on refreshLiveDebugPanel in placement mode');
    assert.equal(demoState.lastDebugPayload, null);
    assert.deepEqual(consoleErrors, []);
  } finally {
    ctx.restore();
  }
});

// ---------------------------------------------------------------------------
// 5. XSS-safe rendering of hostile kind/cache/gate strings via textContent
// ---------------------------------------------------------------------------
test('LY-08: hostile kind/cache/gate strings render safely via textContent with 0 injected elements and strict I3/I5/I8/D-197', async () => {
  const hostileKind = '<img src=x onerror=alert(1)><script>window.__xss=1</script>';
  const hostileCache = '<svg onload=alert(2)>';
  const hostileVerdict = '<iframe src="javascript:alert(3)"></iframe>';
  const xssPayload = makeDebugPayload({
    caches: [
      { name: hostileCache, hits: 1, misses: 1, evictions: 0, size: 1, lookups: 2, hit_rate: 0.5 },
    ],
    disagreement: [
      { kind: hostileKind, total: 2, disagreements: 1, rate: 0.5, window_size: 200 },
    ],
    gates: {
      ...makeDebugPayload().gates,
      gates: [
        {
          gate: 'G-03',
          result_exists: true,
          passed: true,
          verdict: hostileVerdict,
          bound_signals: [],
          bound_flags: [],
        },
      ],
    },
  });

  const ctx = await bootDemo('ly08-xss', {
    debugHandler: () => jsonRes(xssPayload),
  });
  try {
    const { demoState, consoleErrors } = ctx;
    const host = document.getElementById('debug-panel-host');
    const panel = host?.querySelector('aside.debug-panel');
    assertDebugPanelInvariants(panel);
    assert.equal(panel.querySelectorAll('script, img, svg, iframe').length, 0);
    assert.equal(/** @type {any} */ (window).__xss, undefined);

    const kindCell = panel.querySelector('section[data-debug-section="disagreement"] tbody tr td:first-child');
    assert.equal(kindCell?.textContent, hostileKind);
    assert.equal(demoState.lastDebugPayload?.disagreement[0]?.kind, hostileKind);
    assert.deepEqual(consoleErrors, []);
  } finally {
    ctx.restore();
  }
});

// ---------------------------------------------------------------------------
// 6. Real offline Python (create_analysis_service + TwoLayerAnalysisHandler +
//    DisagreementMonitor) <-> Node (server.js --analysis-url) <-> app.js loopback
// ---------------------------------------------------------------------------
test('LY-08: real offline Python create_analysis_service <-> Node server.js <-> app.js loopback round-trip', async () => {
  const pyScript = [
    'import json, signal, sys, time',
    'from dataclasses import replace',
    'from pathlib import Path',
    'from analysis.fast_path import DirtyNode',
    'from analysis.signal_gates import default_flags',
    'from analysis.signals import Signal, registered_kinds',
    'from service.analysis_handler import create_analysis_service',
    'from service.debug_panel import LatencyTracker, build_debug_panel, panel_to_dict',
    '',
    'tracker = LatencyTracker(window_size=100)',
    'def embed_fn(nodes):',
    '    return [[0.1, 0.2] for _ in nodes]',
    'def classify_fn(nodes, _embs):',
    '    out = []',
    '    for n in nodes:',
    '        out.append(Signal(',
    '            node_id=n.node_id, level="paragraph", kind="move", value="context",',
    '            confidence=0.60, method_ref="fast-synth@1", layer="provisional",',
    '            computed_at="2026-12-27T15:00:00Z",',
    '        ))',
    '    return out',
    'def slow_review_fn(section_text, context):',
    '    # Emit deterministic confirmed signals for two known synthetic nodes: 1 disagree, 1 agree',
    '    return [',
    '        Signal(node_id="s-1", level="paragraph", kind="move", value="method",',
    '               confidence=0.92, method_ref="slow-synth@1", layer="confirmed",',
    '               computed_at="2026-12-27T15:00:01Z"),',
    '        Signal(node_id="s-2", level="paragraph", kind="move", value="context",',
    '               confidence=0.92, method_ref="slow-synth@1", layer="confirmed",',
    '               computed_at="2026-12-27T15:00:01Z"),',
    '    ]',
    'flags = default_flags(registered_kinds())',
    'flags["move"] = replace(flags["move"], enabled=True)',
    'svc, handler = create_analysis_service(',
    '    embed_fn, classify_fn,',
    '    slow_review_fn=slow_review_fn,',
    '    signal_flags=flags,',
    '    triage_cutoff=0.95,',
    '    enforce_gates=False,',
    '    results_dir=Path("experiments/results"),',
    '    latency_tracker=tracker,',
    '    disagreement_window=100,',
    ')',
    '# Record real fast-vs-slow comparisons through TwoLayerAnalysisHandler._MonitoringReconciler:',
    '# move: 1/2 (50.0%), register: 1/1 (100.0%)',
    'n1 = DirtyNode(node_id="s-1", text="Synthetic paragraph one.")',
    'n2 = DirtyNode(node_id="s-2", text="Synthetic paragraph two.")',
    'handler.on_dirty([n1, n2])',
    '# Offer confirmed signals through handler.reconciler (the real _MonitoringReconciler)',
    'handler.reconciler.offer(',
    '    Signal(node_id="s-1", level="paragraph", kind="move", value="method",',
    '           confidence=0.92, method_ref="slow-synth@1", layer="confirmed",',
    '           computed_at="2026-12-27T15:00:01Z"),',
    '    n1.resolved_hash(),',
    ')',
    'handler.reconciler.offer(',
    '    Signal(node_id="s-2", level="paragraph", kind="move", value="context",',
    '           confidence=0.92, method_ref="slow-synth@1", layer="confirmed",',
    '           computed_at="2026-12-27T15:00:01Z"),',
    '    n2.resolved_hash(),',
    ')',
    '# Also record a second kind ("register_fit") via reconciler to prove per-kind rows with 0 combined rate',
    'handler.reconciler.offer(',
    '    Signal(node_id="s-1", level="paragraph", kind="register_fit", value="formal",',
    '           confidence=0.60, method_ref="fast-synth@1", layer="provisional",',
    '           computed_at="2026-12-27T15:00:00Z"),',
    '    n1.resolved_hash(),',
    ')',
    'handler.reconciler.offer(',
    '    Signal(node_id="s-1", level="paragraph", kind="register_fit", value="informal",',
    '           confidence=0.90, method_ref="slow-synth@1", layer="confirmed",',
    '           computed_at="2026-12-27T15:00:01Z"),',
    '    n1.resolved_hash(),',
    ')',
    'def debug_handler():',
    '    caches = {}',
    '    if handler.slow_path is not None:',
    '        sc = getattr(handler.slow_path, "cache", None) or getattr(handler.slow_path, "_cache", None)',
    '        if sc is not None:',
    '            caches["slow_cache"] = sc',
    '    panel = build_debug_panel(',
    '        caches=caches,',
    '        latency=tracker,',
    '        disagreement=handler.monitor,',
    '        results_dir=Path("experiments/results"),',
    '        flags=handler.flags,',
    '    )',
    '    return panel_to_dict(panel)',
    'svc._debug_handler = debug_handler',
    'svc.start()',
    'host, port = svc.address',
    'print(json.dumps({"url": f"http://{host}:{port}"}), flush=True)',
    'stop = False',
    'def _sig(_s, _f):',
    '    global stop',
    '    stop = True',
    'signal.signal(signal.SIGTERM, _sig)',
    'signal.signal(signal.SIGINT, _sig)',
    'try:',
    '    while not stop:',
    '        time.sleep(0.05)',
    'finally:',
    '    svc.stop()',
    '    handler.shutdown(wait=True)',
  ].join('\n');

  const workDir = mkdtempSync(join(tmpdir(), 'ly08-loopback-'));
  const samplesDir = join(workDir, 'samples');
  mkdirSync(samplesDir, { recursive: true });
  writeFileSync(
    join(samplesDir, 'sample-a.md'),
    '# Loopback Sample\n\nSynthetic paragraph one.\n\nSynthetic paragraph two.\n',
    'utf8',
  );
  copyFileSync(join(DEFAULT_DIR, 'genre.json'), join(samplesDir, 'genre.json'));
  copyFileSync(join(DEFAULT_DIR, 'legend.json'), join(samplesDir, 'legend.json'));

  const pyProc = spawn(PYTHON_BIN, ['-c', pyScript], {
    cwd: REPO_DIR,
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  let pyStderr = '';
  pyProc.stderr.on('data', (chunk) => { pyStderr += chunk.toString(); });

  const pyUrl = await new Promise((resolveUrl, rejectUrl) => {
    let buf = '';
    const timer = setTimeout(() => rejectUrl(new Error(`Python service startup timeout: ${pyStderr}`)), 15_000);
    pyProc.stdout.on('data', (chunk) => {
      buf += chunk.toString();
      const nl = buf.indexOf('\n');
      if (nl >= 0) {
        clearTimeout(timer);
        try {
          const parsed = JSON.parse(buf.slice(0, nl));
          resolveUrl(parsed.url);
        } catch (err) {
          rejectUrl(err);
        }
      }
    });
    pyProc.once('exit', (code) => {
      clearTimeout(timer);
      rejectUrl(new Error(`Python service exited early (${code}): ${pyStderr}`));
    });
  });

  const server = await startDemoServer({
    dir: samplesDir,
    port: 0,
    analysisUrl: pyUrl,
    correctionsDir: join(workDir, 'corr'),
    sectionCorrectionsDir: join(workDir, 'sec'),
  });

  const consoleErrors = [];
  const origConsoleError = console.error;
  console.error = (...args) => { consoleErrors.push(args.join(' ')); origConsoleError(...args); };

  try {
    setupDom({ url: `${server.url}?autosave=0&watch=0` });
    document.head.innerHTML = '<style id="legend-css"></style>';
    document.body.innerHTML = currentBodyHtml();

    globalThis.fetch = (url, init) => REAL_FETCH(new URL(String(url), server.url), init);

    const { demoState } = await import('../demo/app.js?ly08-real-loopback');
    for (let i = 0; i < 400 && !(demoState.editor && demoState.lastDebugPayload); i += 1) {
      await wait(15);
    }
    assert.ok(demoState.editor, 'editor mounted against real Node+Python loopback');
    assert.ok(demoState.lastDebugPayload, 'demoState.lastDebugPayload populated from real Python /v1/debug');

    const host = document.getElementById('debug-panel-host');
    assert.ok(host && host.hidden === false);
    const panel = host.querySelector('aside.debug-panel');
    assertDebugPanelInvariants(panel);

    const rows = [...panel.querySelectorAll('section[data-debug-section="disagreement"] tbody tr')].map((tr) => (
      [...tr.querySelectorAll('td')].map((td) => td.textContent)
    ));
    assert.deepEqual(rows, [
      ['move', '1/2', '50.0%', '100'],
      ['register_fit', '1/1', '100.0%', '100'],
    ]);
    assert.deepEqual(
      demoState.lastDebugPayload.disagreement,
      [
        { kind: 'move', total: 2, disagreements: 1, rate: 0.5, window_size: 100 },
        { kind: 'register_fit', total: 1, disagreements: 1, rate: 1.0, window_size: 100 },
      ],
    );
    assert.deepEqual(consoleErrors, []);
  } finally {
    console.error = origConsoleError;
    globalThis.fetch = REAL_FETCH;
    await server.close();
    pyProc.kill('SIGTERM');
    await new Promise((r) => pyProc.once('exit', r));
    rmSync(workDir, { recursive: true, force: true });
  }
});
