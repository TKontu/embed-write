// @ts-check
// R313/A899 (CE-03, AP-05, D-210 Priority #1, I3, I5, I6, I8, I9, D-197):
// TDD Node/jsdom integration & contract tests for CE-03 gate statuses in the live debug panel:
// - Pure validation/assertion helpers exported by editor/bench/ce03-gate-debug-panel-browser.js
//   (TDD RED before bench implementation).
// - Real offline Python (service.analysis_handler.create_analysis_service +
//   TwoLayerAnalysisHandler reading tracked experiments/results/) <-> Node
//   (editor/demo/server.js --analysis-url, /api/analysis/debug) <-> jsdom (editor/demo/app.js):
//   * #debug-panel-host starts collapsed (aria-expanded="false"), expands cleanly on click,
//     renders Gates section (CE-03) with all 12 ALL_GATES (G-01..G-12), G-03 & G-04 marked
//     data-gate-status="passed" (2/12 passed), 0 violation(s), and all flag rows compliant
//     (data-flag-compliant="true").
//   * Strict I3 (0 inline colour styles), I5 (0 ProseMirror doc steps, 0 mutation controls
//     inside .debug-panel), I8/D-197 (0 aggregate score keys or directive terms), and 0
//     "undefined" strings.
// - Strict I6: STATIC build, placementActive, and live-disabled keep #debug-panel-host hidden
//   with 0 /api/analysis/debug requests and demoState.lastDebugPayload === null.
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
import {
  ALL_GATES,
  EXPECTED_PASSED_GATES,
  buildCe03ReportRecord,
  evaluateCe03GateProbe,
  inspectGateDebugPanelDom,
} from '../bench/ce03-gate-debug-panel-browser.js';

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
function makePassingProbe(overrides = {}) {
  return {
    host_visible: true,
    starts_collapsed: true,
    open_after_click: true,
    panel_visible: true,
    gates_section_visible: true,
    gates_table_visible: true,
    flags_table_visible: true,
    gate_ids: [...ALL_GATES],
    passed_gate_ids: [...EXPECTED_PASSED_GATES],
    total_gates_count: 12,
    passed_gates_count: 2,
    flags_count: 6,
    compliant_flags_count: 6,
    violations_count: 0,
    summary_text: '2/12 gates passed, 0 violation(s)',
    prosemirror_doc_steps: 0,
    inline_colour_styles_count: 0,
    mutation_controls_count: 0,
    undefined_text_count: 0,
    banned_i8_d197_terms_count: 0,
    horizontal_overflow_px: 0,
    ...overrides,
  };
}

// ---------------------------------------------------------------------------
// 1. Pure helper contract tests (ce03-gate-debug-panel-browser.js exports)
// ---------------------------------------------------------------------------
test('CE-03 helpers: ALL_GATES and EXPECTED_PASSED_GATES match tracked gate registry', () => {
  assert.deepEqual(
    ALL_GATES,
    ['G-01', 'G-02', 'G-03', 'G-04', 'G-05', 'G-06', 'G-07', 'G-08', 'G-09', 'G-10', 'G-11', 'G-12'],
  );
  assert.deepEqual(EXPECTED_PASSED_GATES, ['G-03', 'G-04']);
});

test('CE-03 helpers: evaluateCe03GateProbe accepts clean probe and rejects every invariant breach', () => {
  const clean = evaluateCe03GateProbe(makePassingProbe(), {
    viewport: '1440x900',
    theme: 'light',
    consoleErrorsCount: 0,
    externalRequestsCount: 0,
  });
  assert.equal(clean.passed, true);
  assert.equal(clean.passed_gates_count, 2);
  assert.equal(clean.total_gates_count, 12);
  assert.equal(clean.violations_count, 0);
  assert.equal(clean.all_flags_compliant, true);
  assert.equal(clean.i3_clean, true);
  assert.equal(clean.i5_clean, true);
  assert.equal(clean.i6_clean, true);
  assert.equal(clean.i8_clean, true);
  assert.equal(clean.i9_clean, true);

  const failingCases = [
    ['not collapsed initially', { starts_collapsed: false }, {}],
    ['wrong passed gate list', { passed_gate_ids: ['G-03'], passed_gates_count: 1 }, {}],
    ['missing gate row', { gate_ids: ALL_GATES.slice(0, 11), total_gates_count: 11 }, {}],
    ['flag violation', { violations_count: 1, compliant_flags_count: 5 }, {}],
    ['zero flags', { flags_count: 0, compliant_flags_count: 0 }, {}],
    ['I3 inline style', { inline_colour_styles_count: 1 }, {}],
    ['I5 doc step', { prosemirror_doc_steps: 1 }, {}],
    ['I5 mutation control', { mutation_controls_count: 1 }, {}],
    ['undefined text', { undefined_text_count: 1 }, {}],
    ['I8/D-197 banned term', { banned_i8_d197_terms_count: 1 }, {}],
    ['horizontal overflow', { horizontal_overflow_px: 4 }, {}],
    ['console error', {}, { consoleErrorsCount: 1 }],
    ['I9 external request', {}, { externalRequestsCount: 1 }],
  ];
  for (const [label, probePatch, metaPatch] of failingCases) {
    const res = evaluateCe03GateProbe(makePassingProbe(probePatch), {
      viewport: '1440x900',
      theme: 'light',
      consoleErrorsCount: 0,
      externalRequestsCount: 0,
      ...metaPatch,
    });
    assert.equal(res.passed, false, `expected failure for: ${label}`);
  }
});

test('CE-03 helpers: buildCe03ReportRecord sets required provenance and counts-only metadata', () => {
  const c1 = evaluateCe03GateProbe(makePassingProbe(), {
    viewport: '1440x900',
    theme: 'light',
    consoleErrorsCount: 0,
    externalRequestsCount: 0,
  });
  const record = buildCe03ReportRecord([c1, c1, c1, c1]);
  assert.equal(record.check, 'CE-03-gate-debug-panel-browser');
  assert.equal(record.assignment, 'R313/A899');
  assert.equal(record.provenance, 'LLM-built / synthetic browser verification (provisional)');
  assert.equal(record.expert_count, 0);
  assert.equal(record.all_passed, true);
  assert.equal(record.cases_total, 4);
  assert.equal(record.cases_passed, 4);
});

// ---------------------------------------------------------------------------
// 2. Real offline Python (create_analysis_service + TwoLayerAnalysisHandler
//    reading tracked experiments/results/) <-> Node server.js <-> jsdom app.js
// ---------------------------------------------------------------------------
test('CE-03 E2E (jsdom): real Python /v1/debug -> Node /api/analysis/debug -> app.js renders all 12 gates, G-03/G-04 passed, 0 violations, strict I3/I5/I8/D-197', async () => {
  const pyScript = [
    'import json, signal, time',
    'from pathlib import Path',
    'from analysis.signals import Signal',
    'from service.analysis_handler import create_analysis_service',
    'from service.debug_panel import LatencyTracker, build_debug_panel, panel_to_dict',
    '',
    'tracker = LatencyTracker(window_size=100)',
    'def embed_fn(nodes):',
    '    return [[0.1, 0.2] for _ in nodes]',
    'def classify_fn(nodes, _embs):',
    '    return [',
    '        Signal(',
    '            node_id=n.node_id, level="paragraph", kind="move", value="context",',
    '            confidence=0.80, method_ref="fast-synth@1", layer="provisional",',
    '            computed_at="2026-12-27T17:00:00Z",',
    '        )',
    '        for n in nodes',
    '    ]',
    'svc, handler = create_analysis_service(',
    '    embed_fn, classify_fn,',
    '    results_dir=Path("experiments/results"),',
    '    latency_tracker=tracker,',
    '    disagreement_window=100,',
    ')',
    'def debug_handler():',
    '    panel = build_debug_panel(',
    '        caches={},',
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

  const workDir = mkdtempSync(join(tmpdir(), 'ce03-loopback-'));
  const samplesDir = join(workDir, 'samples');
  mkdirSync(samplesDir, { recursive: true });
  writeFileSync(
    join(samplesDir, 'sample-a.md'),
    '# Synthetic CE-03 Sample\n\nFirst synthetic paragraph.\n\nSecond synthetic paragraph.\n',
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
    const timer = setTimeout(() => rejectUrl(new Error(`Python service timeout: ${pyStderr}`)), 15_000);
    pyProc.stdout.on('data', (chunk) => {
      buf += chunk.toString();
      const nl = buf.indexOf('\n');
      if (nl >= 0) {
        clearTimeout(timer);
        try {
          const parsed = JSON.parse(buf.slice(0, nl));
          resolveUrl(String(parsed.url));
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

    const { demoState } = await import('../demo/app.js?ce03-real-loopback');
    for (let i = 0; i < 400 && !(demoState.editor && demoState.lastDebugPayload); i += 1) {
      await wait(15);
    }
    assert.ok(demoState.editor, 'editor must mount');
    assert.ok(demoState.lastDebugPayload, 'demoState.lastDebugPayload must populate from /api/analysis/debug');

    const host = document.getElementById('debug-panel-host');
    assert.ok(host && host.hidden === false, '#debug-panel-host must be visible');
    const toggle = /** @type {HTMLButtonElement | null} */ (host.querySelector('button.debug-panel-toggle'));
    const body = /** @type {HTMLElement | null} */ (host.querySelector('.debug-panel-body'));
    assert.ok(toggle && body);
    assert.equal(toggle.getAttribute('aria-expanded'), 'false', '#debug-panel-host must start collapsed');
    assert.equal(body.hidden, true, 'debug panel body must start hidden');

    // Track ProseMirror doc steps across click-to-expand + refresh (I5: 0 steps)
    let docSteps = 0;
    const view = demoState.editor.view;
    const origDispatch = view.dispatch.bind(view);
    view.dispatch = (tr) => {
      docSteps += tr.steps.length;
      return origDispatch(tr);
    };
    const mdBefore = demoState.editor.getMarkdown();

    toggle.click();
    await demoState.refreshLiveDebugPanel();
    assert.equal(toggle.getAttribute('aria-expanded'), 'true', 'debug panel must expand on click');
    assert.equal(body.hidden, false, 'debug panel body must be visible when expanded');
    assert.equal(docSteps, 0, 'I5: expanding & refreshing debug panel must dispatch 0 ProseMirror doc steps');
    assert.equal(demoState.editor.getMarkdown(), mdBefore);

    const panel = host.querySelector('aside.debug-panel');
    const domMetrics = inspectGateDebugPanelDom(panel, demoState.lastDebugPayload);

    assert.deepEqual(domMetrics.gate_ids, [...ALL_GATES]);
    assert.deepEqual(domMetrics.passed_gate_ids, [...EXPECTED_PASSED_GATES]);
    assert.equal(domMetrics.total_gates_count, 12);
    assert.equal(domMetrics.passed_gates_count, 2);
    assert.equal(domMetrics.violations_count, 0);
    assert.ok(domMetrics.flags_count >= 1, 'must render at least 1 flag compliance row');
    assert.equal(domMetrics.compliant_flags_count, domMetrics.flags_count, 'all flags must have data-flag-compliant="true"');
    assert.ok(domMetrics.summary_text.includes('2/12 gates passed'));
    assert.ok(domMetrics.summary_text.includes('0 violation(s)'));
    assert.equal(domMetrics.inline_colour_styles_count, 0, 'I3: 0 inline colour styles');
    assert.equal(domMetrics.mutation_controls_count, 0, 'I5: 0 mutation controls inside .debug-panel');
    assert.equal(domMetrics.undefined_text_count, 0, '0 "undefined" strings');
    assert.equal(domMetrics.banned_i8_d197_terms_count, 0, 'I8/D-197: 0 banned terms');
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

// ---------------------------------------------------------------------------
// 3. Strict I6: STATIC, placementActive, and live-disabled modes keep
//    #debug-panel-host hidden with 0 /api/analysis/debug requests
// ---------------------------------------------------------------------------
async function bootMockDemo(caseTag, opts = {}) {
  setupDom({ url: 'http://localhost/?autosave=0&watch=0' });
  document.head.innerHTML = '<style id="legend-css"></style>';
  document.body.innerHTML = currentBodyHtml();

  const samples = opts.samples ?? {
    'alpha.md': '# Alpha\n\nFirst paragraph.\n\nSecond paragraph.\n',
  };
  const placements = opts.placements ?? {};
  const analysisEnabled = opts.analysisEnabled ?? true;
  const debugRequests = [];
  const consoleErrors = [];
  const origConsoleError = console.error;
  console.error = (...args) => { consoleErrors.push(args.join(' ')); origConsoleError(...args); };

  globalThis.fetch = async (url) => {
    const pathname = new URL(String(url), 'http://localhost').pathname;
    if (pathname === '/api/legend') return jsonRes(LEGEND);
    if (pathname === '/api/genre') return jsonRes(GENRE);
    if (pathname === '/api/samples') return jsonRes({ samples: Object.keys(samples) });
    if (pathname === '/api/analysis/status') {
      return jsonRes({ enabled: analysisEnabled, url: analysisEnabled ? 'http://127.0.0.1:9999' : null });
    }
    if (pathname === '/api/analysis/debug') {
      debugRequests.push(String(url));
      return jsonRes({ error: 'unexpected debug fetch' }, 500);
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
    consoleErrors,
    restore: () => {
      console.error = origConsoleError;
      globalThis.fetch = REAL_FETCH;
    },
  };
}

test('CE-03 I6: live-disabled keeps #debug-panel-host hidden with 0 /api/analysis/debug requests', async () => {
  const ctx = await bootMockDemo('ce03-live-disabled', { analysisEnabled: false });
  try {
    const host = document.getElementById('debug-panel-host');
    assert.ok(host);
    assert.equal(host.hidden, true);
    assert.equal(host.querySelector('.debug-panel'), null);
    assert.equal(ctx.demoState.lastDebugPayload, null);
    assert.equal(ctx.debugRequests.length, 0);
    assert.equal(await ctx.demoState.refreshLiveDebugPanel(), null);
    assert.equal(ctx.debugRequests.length, 0);
    assert.deepEqual(ctx.consoleErrors, []);
  } finally {
    ctx.restore();
  }
});

test('CE-03 I6: placementActive keeps #debug-panel-host hidden with 0 /api/analysis/debug requests', async () => {
  const source = '# Placement\n\nFirst synthetic placement sentence.\n\nSecond synthetic placement sentence.\n';
  const target = 'First synthetic placement sentence.';
  const other = 'Second synthetic placement sentence.';
  const placement = {
    schema: 1,
    row: 'DE-08',
    list: 'N',
    report_sha256: sha256(source),
    wording: { label: 'machine suggestion', limits: 'Synthetic limits.' },
    items: [
      {
        list: 'N',
        score: 0.41,
        sentence: { paragraph: 0, start: source.indexOf(target), end: source.indexOf(target) + target.length },
        other: { paragraph: 1, start: source.indexOf(other), end: source.indexOf(other) + other.length },
      },
    ],
  };

  const ctx = await bootMockDemo('ce03-placement-active', {
    analysisEnabled: true,
    samples: { 'placed.md': source },
    placements: { 'placed.md': placement },
  });
  try {
    assert.ok(document.querySelector('.placement-mark'), 'placement mode must be active');
    const host = document.getElementById('debug-panel-host');
    assert.ok(host);
    assert.equal(host.hidden, true);
    assert.equal(host.querySelector('.debug-panel'), null);
    assert.equal(ctx.demoState.lastDebugPayload, null);
    assert.equal(ctx.debugRequests.length, 0);
    assert.equal(await ctx.demoState.refreshLiveDebugPanel(), null);
    assert.equal(ctx.debugRequests.length, 0);
    assert.deepEqual(ctx.consoleErrors, []);
  } finally {
    ctx.restore();
  }
});

test('CE-03 I6: STATIC build (buildStaticPage) keeps #debug-panel-host hidden with 0 requests', async () => {
  const source = '# Static Report\n\nFirst static paragraph.\n\nSecond static paragraph.\n';
  const target = 'First static paragraph.';
  const other = 'Second static paragraph.';
  const side = {
    schema: 1,
    row: 'DE-11',
    list: 'N',
    report_sha256: sha256(source),
    wording: { label: 'machine suggestion', limits: 'Synthetic limits.' },
    items: [
      {
        list: 'N',
        score: 0.42,
        sentence: { paragraph: 0, start: source.indexOf(target), end: source.indexOf(target) + target.length },
        other: { paragraph: 1, start: source.indexOf(other), end: source.indexOf(other) + other.length },
      },
    ],
  };

  const tmp = mkdtempSync(join(tmpdir(), 'ce03-static-'));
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

    const { demoState } = await import('../demo/app.js?ce03-static-page');
    for (let i = 0; i < 300 && !(demoState.editor && document.querySelector('.placement-mark')); i += 1) {
      await wait(10);
    }
    assert.ok(demoState.editor);
    assert.equal(await demoState.refreshLiveDebugPanel(), null);
    assert.deepEqual(requests, []);
    assert.equal(document.getElementById('debug-panel-host')?.hidden, true);
    assert.equal(document.querySelector('.debug-panel'), null);
    assert.equal(demoState.lastDebugPayload, null);
  } finally {
    globalThis.fetch = REAL_FETCH;
    rmSync(tmp, { recursive: true, force: true });
  }
});
