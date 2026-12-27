// @ts-check
// CE-03 live Workbench gate statuses debug panel real-browser E2E bench (R313/A899):
// Verifies the full live Python (service.analysis_handler.create_analysis_service +
// TwoLayerAnalysisHandler reading tracked experiments/results/ on /v1/debug) <-> Node
// (editor/demo/server.js --analysis-url, /api/analysis/debug) <-> Browser (editor/demo/app.js +
// mountCollapsibleDebugPanel) path in real Headless Chromium across 4 cases (1440x900 & 390x844
// x light & dark):
// - Verifies #debug-panel-host is visible and button.debug-panel-toggle starts collapsed
//   (aria-expanded="false"), expands cleanly on click, and renders aside.debug-panel.
// - Verifies Gates table is visible with all 12 ALL_GATES rows (G-01..G-12), G-03 and G-04
//   marked data-gate-status="passed" (passed_gates_count === 2, total_gates_count === 12).
// - Verifies Flag compliance table is visible with >= 1 rows, violations_count === 0, and
//   all_flags_compliant === true (every row has data-flag-compliant="true").
// - Verifies 0 ProseMirror doc steps (I5), 0 inline colour styles (I3), 0 mutation controls
//   inside .debug-panel (I5), 0 "undefined" strings, 0 banned I8/D-197 terms, 0 px horizontal
//   overflow, 0 unexpected console/page errors, and external_requests_count === 0 via CDP
//   Network.requestWillBeSent (I9).
// - Writes counts-only JSON to experiments/results/CE-03-gate-debug-panel-browser.json.
// Developer bench, unwired from CI by design (CI has no browser).
import { spawn } from 'node:child_process';
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { connect, findChrome, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';
import { DEFAULT_DIR, REPO_DIR, startDemoServer } from '../demo/server.js';

export const ALL_GATES = Object.freeze([
  'G-01', 'G-02', 'G-03', 'G-04', 'G-05', 'G-06',
  'G-07', 'G-08', 'G-09', 'G-10', 'G-11', 'G-12',
]);
export const EXPECTED_PASSED_GATES = Object.freeze(['G-03', 'G-04']);

const DEFAULT_OUT = join(REPO_DIR, 'experiments', 'results', 'CE-03-gate-debug-panel-browser.json');
const SHARED_VENV_PYTHON = '/work/embed-write/.venv/bin/python';
const VIEWPORTS = [
  { name: 'desktop', width: 1440, height: 900 },
  { name: 'mobile', width: 390, height: 844 },
];
const THEMES = ['light', 'dark'];

const DIRECTIVE_RE = /\b(filler|fluff|cuttable|trim|keep|cut|delete|remove|rewrite|bloat|bloated|verbose|verbosity|wordy|shorten|condense|eliminate|must[_ -]fix|should[_ -](?:cut|trim|delete|remove|rewrite|shorten))\b/gi;
const AGGREGATE_KEY_RE = /\b(quality_score|overall_score|combined_score|aggregate_score|overall_disagreement|composite_score|total_score|overall_quality|document_score|writing_score)\b/gi;

const SAMPLE_MD = [
  '# Synthetic CE-03 Gate Statuses Workbench Sample',
  '',
  'Synthetic context paragraph for CE-03 browser verification.',
  '',
  'Synthetic method paragraph for CE-03 browser verification.',
  '',
].join('\n');

const PY_LOOPBACK_SCRIPT = [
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

/**
 * Inspect a rendered `<aside class="debug-panel">` DOM element (in jsdom or browser)
 * and return structured CE-03 gate/flag/invariant metrics.
 * @param {Element | null} panel
 * @param {any} [payload]
 */
export function inspectGateDebugPanelDom(panel, payload = null) {
  if (!panel) {
    throw new TypeError('aside.debug-panel element is required');
  }
  const gatesSec = panel.querySelector('section[data-debug-section="gates"]');
  const gateRows = gatesSec ? Array.from(gatesSec.querySelectorAll('tbody tr[data-gate-id]')) : [];
  const flagRows = gatesSec ? Array.from(gatesSec.querySelectorAll('tbody tr[data-flag-name]')) : [];
  const summaryEl = gatesSec ? gatesSec.querySelector('.debug-panel-summary') : null;
  const violationItems = gatesSec ? Array.from(gatesSec.querySelectorAll('.debug-panel-violations li')) : [];

  const gateIds = gateRows.map((tr) => tr.getAttribute('data-gate-id') || '');
  const passedGateIds = gateRows
    .filter((tr) => tr.getAttribute('data-gate-status') === 'passed')
    .map((tr) => tr.getAttribute('data-gate-id') || '');
  const compliantFlagsCount = flagRows
    .filter((tr) => tr.getAttribute('data-flag-compliant') === 'true')
    .length;

  const styledNodes = [panel, ...Array.from(panel.querySelectorAll('[style]'))]
    .filter((el) => el.hasAttribute('style'));
  const mutationControlsCount = panel.querySelectorAll('button, input, select, textarea, form').length;
  const fullText = panel.textContent || '';
  const undefinedTextCount = (fullText.match(/\bundefined\b/gi) || []).length;
  const bannedTermsCount = (fullText.match(DIRECTIVE_RE) || []).length
    + (fullText.match(AGGREGATE_KEY_RE) || []).length;

  const payloadViolationsCount = Array.isArray(payload?.gates?.violations)
    ? payload.gates.violations.length
    : violationItems.length;

  return {
    gate_ids: gateIds,
    passed_gate_ids: passedGateIds,
    total_gates_count: gateRows.length,
    passed_gates_count: passedGateIds.length,
    flags_count: flagRows.length,
    compliant_flags_count: compliantFlagsCount,
    violations_count: Math.max(violationItems.length, payloadViolationsCount),
    summary_text: summaryEl?.textContent || '',
    inline_colour_styles_count: styledNodes.length,
    mutation_controls_count: mutationControlsCount,
    undefined_text_count: undefinedTextCount,
    banned_i8_d197_terms_count: bannedTermsCount,
  };
}

/**
 * Evaluate a single CE-03 probe snapshot into a counts-only case result object.
 * @param {any} probe
 * @param {{ viewport: string, theme: string, consoleErrorsCount: number, externalRequestsCount: number }} meta
 */
export function evaluateCe03GateProbe(probe, meta) {
  const allGatesMatch = JSON.stringify(probe.gate_ids) === JSON.stringify(ALL_GATES);
  const passedGatesMatch = JSON.stringify(probe.passed_gate_ids) === JSON.stringify(EXPECTED_PASSED_GATES);
  const gatesCountsOk = probe.total_gates_count === ALL_GATES.length
    && probe.passed_gates_count === EXPECTED_PASSED_GATES.length;
  const allFlagsCompliant = probe.flags_count >= 1
    && probe.compliant_flags_count === probe.flags_count
    && probe.violations_count === 0;
  const boxesOk = Boolean(
    probe.host_visible
    && probe.panel_visible
    && probe.gates_section_visible
    && probe.gates_table_visible
    && probe.flags_table_visible,
  );
  const i3Clean = probe.inline_colour_styles_count === 0;
  const i5Clean = probe.prosemirror_doc_steps === 0 && probe.mutation_controls_count === 0;
  const i6Clean = allGatesMatch && passedGatesMatch && gatesCountsOk && allFlagsCompliant;
  const i8Clean = probe.banned_i8_d197_terms_count === 0;
  const i9Clean = meta.externalRequestsCount === 0;

  const passed = Boolean(
    probe.starts_collapsed
    && probe.open_after_click
    && boxesOk
    && i3Clean
    && i5Clean
    && i6Clean
    && i8Clean
    && i9Clean
    && probe.undefined_text_count === 0
    && probe.horizontal_overflow_px === 0
    && meta.consoleErrorsCount === 0,
  );

  return {
    viewport: meta.viewport,
    theme: meta.theme,
    passed,
    host_visible: Boolean(probe.host_visible),
    starts_collapsed: Boolean(probe.starts_collapsed),
    open_after_click: Boolean(probe.open_after_click),
    panel_visible: Boolean(probe.panel_visible),
    gates_section_visible: Boolean(probe.gates_section_visible),
    gates_table_visible: Boolean(probe.gates_table_visible),
    flags_table_visible: Boolean(probe.flags_table_visible),
    all_gates_match_expected: allGatesMatch,
    passed_gates_match_expected: passedGatesMatch,
    total_gates_count: probe.total_gates_count,
    passed_gates_count: probe.passed_gates_count,
    flags_count: probe.flags_count,
    compliant_flags_count: probe.compliant_flags_count,
    violations_count: probe.violations_count,
    all_flags_compliant: allFlagsCompliant,
    prosemirror_doc_steps: probe.prosemirror_doc_steps,
    undefined_text_count: probe.undefined_text_count,
    inline_colour_styles_count: probe.inline_colour_styles_count,
    mutation_controls_count: probe.mutation_controls_count,
    banned_i8_d197_terms_count: probe.banned_i8_d197_terms_count,
    horizontal_overflow_px: probe.horizontal_overflow_px,
    console_or_page_errors_count: meta.consoleErrorsCount,
    external_requests_count: meta.externalRequestsCount,
    i3_clean: i3Clean,
    i5_clean: i5Clean,
    i6_clean: i6Clean,
    i8_clean: i8Clean,
    i9_clean: i9Clean,
  };
}

/**
 * Build the counts-only CE-03 browser verification JSON report record.
 * @param {ReturnType<typeof evaluateCe03GateProbe>[]} cases
 */
export function buildCe03ReportRecord(cases) {
  const casesPassed = cases.filter((c) => c.passed).length;
  return {
    check: 'CE-03-gate-debug-panel-browser',
    assignment: 'R313/A899',
    provenance: 'LLM-built / synthetic browser verification (provisional)',
    expert_count: 0,
    all_passed: cases.length === 4 && casesPassed === cases.length,
    cases_total: cases.length,
    cases_passed: casesPassed,
    cases,
  };
}

function resolvePythonBin() {
  const fromEnv = typeof process.env.PYTHON_BIN === 'string' ? process.env.PYTHON_BIN.trim() : '';
  if (fromEnv) return fromEnv;
  const localVenv = resolve(REPO_DIR, '.venv', 'bin', 'python');
  if (existsSync(localVenv)) return localVenv;
  if (existsSync(SHARED_VENV_PYTHON)) return SHARED_VENV_PYTHON;
  return 'python3';
}

/** @param {string} flag */
function argValue(flag) {
  const idx = process.argv.indexOf(flag);
  return idx >= 0 ? process.argv[idx + 1] : undefined;
}

function prepareCaseFixtures(root, tag) {
  const caseDir = join(root, tag);
  const samplesDir = join(caseDir, 'samples');
  mkdirSync(samplesDir, { recursive: true });
  writeFileSync(join(samplesDir, 'sample-a.md'), SAMPLE_MD, 'utf8');
  copyFileSync(join(DEFAULT_DIR, 'genre.json'), join(samplesDir, 'genre.json'));
  copyFileSync(join(DEFAULT_DIR, 'legend.json'), join(samplesDir, 'legend.json'));
  return { caseDir, samplesDir };
}

async function startPythonAnalysisService(pythonBin) {
  const proc = spawn(pythonBin, ['-c', PY_LOOPBACK_SCRIPT], {
    cwd: REPO_DIR,
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  let stderr = '';
  proc.stderr.on('data', (chunk) => { stderr += chunk.toString(); });

  const url = await new Promise((resolveUrl, rejectUrl) => {
    let buf = '';
    const timer = setTimeout(() => rejectUrl(new Error(`Python analysis service timeout: ${stderr}`)), 15_000);
    proc.stdout.on('data', (chunk) => {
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
    proc.once('exit', (code) => {
      clearTimeout(timer);
      rejectUrl(new Error(`Python analysis service exited early (${code}): ${stderr}`));
    });
  });

  return {
    url,
    close: async () => {
      proc.kill('SIGTERM');
      await new Promise((r) => proc.once('exit', r));
    },
  };
}

async function stopBrowser() {
  const { chrome, profile, ws } = res;
  res.ws = null;
  res.chrome = null;
  res.profile = null;
  try { ws?.close(); } catch { /* closed */ }
  await stopChrome(chrome);
  if (profile) removeDir(profile);
}

/**
 * Run one (viewport, theme) CE-03 gate statuses debug panel E2E case in Headless Chromium.
 * @param {import('../demo/cdp.js').Cdp} cdp
 * @param {string[]} errors
 * @param {string} root
 * @param {string} pythonBin
 * @param {{ name: string, width: number, height: number }} vp
 * @param {string} theme
 */
async function runCase(cdp, errors, root, pythonBin, vp, theme) {
  const tag = `${vp.name}-${theme}`;
  const fixtures = prepareCaseFixtures(root, tag);
  const pySvc = await startPythonAnalysisService(pythonBin);
  const server = await startDemoServer({
    dir: fixtures.samplesDir,
    port: 0,
    analysisUrl: pySvc.url,
    correctionsDir: join(fixtures.caseDir, 'corr'),
    sectionCorrectionsDir: join(fixtures.caseDir, 'sec'),
  });

  /** @type {string[]} */
  const requestedUrls = [];
  const onNetwork = (method, params) => {
    if (method === 'Network.requestWillBeSent' && params?.request?.url) {
      requestedUrls.push(String(params.request.url));
    }
  };
  cdp.listeners.push(onNetwork);
  await cdp.send('Network.enable');

  try {
    const errStart = errors.length;
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: vp.width,
      height: vp.height,
      deviceScaleFactor: 1,
      mobile: vp.width <= 480,
    });
    await cdp.send('Emulation.setEmulatedMedia', {
      features: [{ name: 'prefers-color-scheme', value: theme }],
    });

    await cdp.send('Page.navigate', { url: `${server.url}?theme=${theme}&watch=0&autosave=0` });
    await cdp.send('Page.bringToFront');

    await waitFor(cdp, async () => Boolean(await cdp.eval(`
      (async () => {
        if (document.readyState !== 'complete') return false;
        const m = await import('/@app/demo/app.js');
        if (!m.demoState?.editor?.view || m.demoState.sample !== 'sample-a.md') return false;
        const host = document.getElementById('debug-panel-host');
        if (!host || host.hidden) return false;
        const toggle = host.querySelector('button.debug-panel-toggle');
        return Boolean(toggle && m.demoState.lastDebugPayload);
      })()
    `)), `live workbench CE-03 debug panel ready (${tag})`);

    const probe = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        const host = document.getElementById('debug-panel-host');
        const toggle = host ? host.querySelector('button.debug-panel-toggle') : null;
        const body = host ? host.querySelector('.debug-panel-body') : null;
        if (!host || !toggle || !body) throw new Error('debug panel host, toggle, or body missing');

        const hasBox = (el) => {
          if (!el) return false;
          const r = el.getBoundingClientRect();
          return r.width > 0 && r.height > 0;
        };

        const hostVisible = !host.hidden && hasBox(host);
        const startsCollapsed = toggle.getAttribute('aria-expanded') === 'false' && body.hidden === true;
        const overflowCollapsedPx = Math.max(0, document.documentElement.scrollWidth - window.innerWidth);

        const view = m.demoState.editor.view;
        let docSteps = 0;
        const origDispatch = view.dispatch.bind(view);
        view.dispatch = (tr) => {
          docSteps += tr.steps.length;
          return origDispatch(tr);
        };

        toggle.click();
        await m.demoState.refreshLiveDebugPanel();
        const openAfterClick = toggle.getAttribute('aria-expanded') === 'true' && body.hidden === false;
        const overflowExpandedPx = Math.max(0, document.documentElement.scrollWidth - window.innerWidth);

        const panel = host.querySelector('aside.debug-panel');
        const gatesSec = panel ? panel.querySelector('section[data-debug-section="gates"]') : null;
        const tables = gatesSec ? Array.from(gatesSec.querySelectorAll('table.debug-panel-table')) : [];
        const gatesTable = tables[0] || null;
        const flagsTable = tables[1] || null;

        const gateRows = gatesSec ? Array.from(gatesSec.querySelectorAll('tbody tr[data-gate-id]')) : [];
        const flagRows = gatesSec ? Array.from(gatesSec.querySelectorAll('tbody tr[data-flag-name]')) : [];
        const violationItems = gatesSec ? Array.from(gatesSec.querySelectorAll('.debug-panel-violations li')) : [];
        const summaryEl = gatesSec ? gatesSec.querySelector('.debug-panel-summary') : null;

        const gateIds = gateRows.map((tr) => tr.getAttribute('data-gate-id') || '');
        const passedGateIds = gateRows
          .filter((tr) => tr.getAttribute('data-gate-status') === 'passed')
          .map((tr) => tr.getAttribute('data-gate-id') || '');
        const compliantFlagsCount = flagRows
          .filter((tr) => tr.getAttribute('data-flag-compliant') === 'true')
          .length;

        const allText = panel ? (panel.textContent || '') : '';
        const undefinedCount = (allText.match(/\\bundefined\\b/gi) || []).length;
        const styledNodes = panel
          ? [panel, ...Array.from(panel.querySelectorAll('[style]'))].filter((el) => el.hasAttribute('style'))
          : [];
        const mutationControlsCount = panel
          ? panel.querySelectorAll('button, input, select, textarea, form').length
          : -1;

        const directiveRe = /\\b(filler|fluff|cuttable|trim|keep|cut|delete|remove|rewrite|bloat|bloated|verbose|verbosity|wordy|shorten|condense|eliminate|must[_ -]fix|should[_ -](?:cut|trim|delete|remove|rewrite|shorten))\\b/gi;
        const aggregateKeyRe = /\\b(quality_score|overall_score|combined_score|aggregate_score|overall_disagreement|composite_score|total_score|overall_quality|document_score|writing_score)\\b/gi;
        const bannedTermsCount = (allText.match(directiveRe) || []).length
          + (allText.match(aggregateKeyRe) || []).length;

        const payload = m.demoState.lastDebugPayload;
        const payloadViolationsCount = Array.isArray(payload?.gates?.violations)
          ? payload.gates.violations.length
          : violationItems.length;

        return {
          host_visible: hostVisible,
          starts_collapsed: startsCollapsed,
          open_after_click: openAfterClick,
          panel_visible: hasBox(panel),
          gates_section_visible: hasBox(gatesSec),
          gates_table_visible: hasBox(gatesTable),
          flags_table_visible: hasBox(flagsTable),
          gate_ids: gateIds,
          passed_gate_ids: passedGateIds,
          total_gates_count: gateRows.length,
          passed_gates_count: passedGateIds.length,
          flags_count: flagRows.length,
          compliant_flags_count: compliantFlagsCount,
          violations_count: Math.max(violationItems.length, payloadViolationsCount),
          summary_text: summaryEl ? (summaryEl.textContent || '') : '',
          prosemirror_doc_steps: docSteps,
          undefined_text_count: undefinedCount,
          inline_colour_styles_count: styledNodes.length,
          mutation_controls_count: mutationControlsCount,
          banned_i8_d197_terms_count: bannedTermsCount,
          horizontal_overflow_px: Math.max(overflowCollapsedPx, overflowExpandedPx),
        };
      })()
    `);

    const expectedNoise = (error) => (
      /^log: Failed to load resource: the server responded with a status of (404|503) .*\/api\/(sections|placement|moves|support|register|suppressions|settings|genre-selection|edit-log|sidecar|recent-files)/.test(error)
    );
    const caseErrors = errors.slice(errStart).filter((e) => !expectedNoise(e));

    const externalUrls = requestedUrls.filter((u) => {
      if (u.startsWith('data:') || u.startsWith('blob:') || u.startsWith('about:')) return false;
      try {
        const parsed = new URL(u);
        return parsed.hostname !== '127.0.0.1' && parsed.hostname !== 'localhost';
      } catch {
        return true;
      }
    });

    const result = evaluateCe03GateProbe(probe, {
      viewport: `${vp.width}x${vp.height}`,
      theme,
      consoleErrorsCount: caseErrors.length,
      externalRequestsCount: externalUrls.length,
    });

    if (!result.passed) {
      console.error(`[${tag}] failed probe:`, { probe, result, caseErrors, externalUrls });
    }
    return result;
  } finally {
    const idx = cdp.listeners.indexOf(onNetwork);
    if (idx >= 0) cdp.listeners.splice(idx, 1);
    await server.close();
    await pySvc.close();
  }
}

async function main() {
  const outPath = resolve(argValue('--out') ?? DEFAULT_OUT);
  const chromeBin = findChrome();
  if (!chromeBin) throw new Error('Chromium binary not found (set CHROME_BIN or install playwright chromium)');
  const pythonBin = resolvePythonBin();

  const root = mkdtempSync(join(tmpdir(), 'ce03-gate-debug-panel-'));
  const cases = [];
  try {
    const { cdp, errors } = await connect(chromeBin, 'ce03-gate-debug-panel-chrome-');
    for (const vp of VIEWPORTS) {
      for (const theme of THEMES) {
        cases.push(await runCase(cdp, errors, root, pythonBin, vp, theme));
      }
    }
  } finally {
    await stopBrowser();
    rmSync(root, { recursive: true, force: true });
  }

  const record = buildCe03ReportRecord(cases);
  mkdirSync(dirname(outPath), { recursive: true });
  writeFileSync(outPath, `${JSON.stringify(record, null, 2)}\n`);
  console.log(`CE-03 gate debug panel browser check: ${record.cases_passed}/${record.cases_total} passed -> ${outPath}`);
  if (!record.all_passed) {
    console.error(JSON.stringify(cases.filter((c) => !c.passed), null, 2));
    process.exitCode = 1;
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch((err) => {
    console.error(err);
    process.exitCode = 1;
  });
}
