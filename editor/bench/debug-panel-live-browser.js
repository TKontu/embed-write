// @ts-check
// LY-08 live Workbench debug panel & DisagreementMonitor real-browser E2E bench (R313/A894):
// Verifies the full live Python (service.analysis_handler.create_analysis_service +
// TwoLayerAnalysisHandler + DisagreementMonitor on /v1/debug) <-> Node (editor/demo/server.js
// --analysis-url, /api/analysis/debug) <-> Browser (editor/demo/app.js + mountCollapsibleDebugPanel)
// path in real Headless Chromium across 4 cases (1440x900 & 390x844 x light & dark):
// - Verifies #debug-panel-host is visible and button.debug-panel-toggle starts collapsed
//   (aria-expanded="false"), expands cleanly on click, and renders aside.debug-panel with
//   non-zero bounding box.
// - Verifies per-kind DisagreementMonitor rows match expected disagreements/total, formatted rate,
//   window_size, and demoState.lastDebugPayload with 0 combined/overall disagreement rate (I8).
// - Verifies 0 ProseMirror doc steps (I5), 0 inline colour styles (I3), 0 mutation controls
//   inside .debug-panel (I5), 0 "undefined" strings, 0 banned I8/D-197 terms, 0 px horizontal
//   overflow, 0 unexpected console/page errors, and external_requests_count === 0 (I9).
// - Writes counts-only JSON to experiments/results/LY-08-live-debug-panel-browser.json.
// Developer bench, unwired from CI by design (CI has no browser).
import { spawn } from 'node:child_process';
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { connect, findChrome, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';
import { DEFAULT_DIR, REPO_DIR, startDemoServer } from '../demo/server.js';

const DEFAULT_OUT = join(REPO_DIR, 'experiments', 'results', 'LY-08-live-debug-panel-browser.json');
const SHARED_VENV_PYTHON = '/work/embed-write/.venv/bin/python';
const VIEWPORTS = [
  { name: 'desktop', width: 1440, height: 900 },
  { name: 'mobile', width: 390, height: 844 },
];
const THEMES = ['light', 'dark'];

const SAMPLE_MD = [
  '# Synthetic Debug Panel Workbench Sample',
  '',
  'Synthetic context paragraph for LY-08 browser verification.',
  '',
  'Synthetic method paragraph for LY-08 browser verification.',
  '',
].join('\n');

const EXPECTED_DISAGREEMENT_ROWS = [
  ['move', '1/2', '50.0%', '100'],
  ['register_fit', '1/1', '100.0%', '100'],
];

const EXPECTED_DISAGREEMENT_PAYLOAD = [
  { kind: 'move', total: 2, disagreements: 1, rate: 0.5, window_size: 100 },
  { kind: 'register_fit', total: 1, disagreements: 1, rate: 1.0, window_size: 100 },
];

const PY_LOOPBACK_SCRIPT = [
  'import json, signal, time',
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
  '    return [',
  '        Signal(',
  '            node_id=n.node_id, level="paragraph", kind="move", value="context",',
  '            confidence=0.60, method_ref="fast-synth@1", layer="provisional",',
  '            computed_at="2026-12-27T15:00:00Z",',
  '        )',
  '        for n in nodes',
  '    ]',
  'def slow_review_fn(section_text, context):',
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
  'n1 = DirtyNode(node_id="s-1", text="Synthetic context paragraph for LY-08 browser verification.")',
  'n2 = DirtyNode(node_id="s-2", text="Synthetic method paragraph for LY-08 browser verification.")',
  'handler.on_dirty([n1, n2])',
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
 * Run one (viewport, theme) LY-08 live debug panel E2E case in Headless Chromium.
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
    `)), `live workbench debug panel ready (${tag})`);

    const probe = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        const host = document.getElementById('debug-panel-host');
        const toggle = host ? host.querySelector('button.debug-panel-toggle') : null;
        const body = host ? host.querySelector('.debug-panel-body') : null;
        if (!host || !toggle || !body) throw new Error('debug panel host, toggle, or body missing');

        const hostVisible = !host.hidden && host.getBoundingClientRect().width > 0 && host.getBoundingClientRect().height > 0;
        const startsCollapsed = toggle.getAttribute('aria-expanded') === 'false' && body.hidden === true;
        const overflowCollapsedPx = Math.max(0, document.documentElement.scrollWidth - window.innerWidth);

        // Track ProseMirror doc steps during expand + explicit refresh (I5: must be 0)
        const view = m.demoState.editor.view;
        let docSteps = 0;
        const origDispatch = view.dispatch.bind(view);
        view.dispatch = (tr) => {
          docSteps += tr.steps.length;
          return origDispatch(tr);
        };

        toggle.click();
        await m.demoState.refreshLiveDebugPanel();
        const openAfterRefresh = toggle.getAttribute('aria-expanded') === 'true' && body.hidden === false;
        const overflowExpandedPx = Math.max(0, document.documentElement.scrollWidth - window.innerWidth);

        const hasBox = (el) => {
          if (!el) return false;
          const r = el.getBoundingClientRect();
          return r.width > 0 && r.height > 0;
        };

        const panel = host.querySelector('aside.debug-panel');
        const disagreeSec = panel ? panel.querySelector('section[data-debug-section="disagreement"]') : null;
        const rows = disagreeSec ? Array.from(disagreeSec.querySelectorAll('tbody tr')) : [];
        const rowTexts = rows.map((tr) => Array.from(tr.querySelectorAll('td')).map((td) => td.textContent || ''));

        const allText = panel ? (panel.textContent || '') : '';
        const disagreeText = disagreeSec ? (disagreeSec.textContent || '') : '';
        const undefinedCount = (allText.match(/\\bundefined\\b/gi) || []).length;

        const styledNodes = panel
          ? [panel, ...Array.from(panel.querySelectorAll('[style]'))].filter((el) => el.hasAttribute('style'))
          : [];
        const inlineColorViolations = styledNodes.length;

        const mutationControlsCount = panel
          ? panel.querySelectorAll('button, input, select, textarea, form').length
          : -1;

        const directiveRe = /\\b(filler|fluff|cuttable|trim|keep|cut|delete|remove|rewrite|bloat|bloated|verbose|verbosity|wordy|shorten|condense|eliminate|must[_ -]fix|should[_ -](?:cut|trim|delete|remove|rewrite|shorten))\\b/gi;
        const aggregateKeyRe = /\\b(quality_score|overall_score|combined_score|aggregate_score|overall_disagreement|composite_score|total_score|overall_quality|document_score|writing_score)\\b/gi;
        const combinedDisagreeRe = /\\b(overall|combined|aggregate|composite)\\b/gi;

        const bannedTermsCount = (allText.match(directiveRe) || []).length
          + (allText.match(aggregateKeyRe) || []).length;
        const combinedDisagreeCount = (disagreeText.match(combinedDisagreeRe) || []).length;

        const payload = m.demoState.lastDebugPayload;
        return {
          host_visible: hostVisible,
          starts_collapsed: startsCollapsed,
          open_after_refresh: openAfterRefresh,
          panel_visible: hasBox(panel),
          disagreement_section_visible: hasBox(disagreeSec),
          disagreement_rows_count: rows.length,
          disagreement_rows_visible_count: rows.filter(hasBox).length,
          disagreement_row_texts: rowTexts,
          payload_disagreement: payload ? payload.disagreement : null,
          prosemirror_doc_steps: docSteps,
          undefined_text_count: undefinedCount,
          inline_colour_styles_count: inlineColorViolations,
          mutation_controls_count: mutationControlsCount,
          banned_i8_d197_terms_count: bannedTermsCount,
          combined_disagreement_terms_count: combinedDisagreeCount,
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

    const rowsMatch = JSON.stringify(probe.disagreement_row_texts) === JSON.stringify(EXPECTED_DISAGREEMENT_ROWS);
    const payloadMatch = JSON.stringify(probe.payload_disagreement) === JSON.stringify(EXPECTED_DISAGREEMENT_PAYLOAD);
    const boxesOk = probe.host_visible
      && probe.panel_visible
      && probe.disagreement_section_visible
      && probe.disagreement_rows_count === 2
      && probe.disagreement_rows_visible_count === 2;
    const i3Clean = probe.inline_colour_styles_count === 0;
    const i5Clean = probe.prosemirror_doc_steps === 0 && probe.mutation_controls_count === 0;
    const i8Clean = probe.banned_i8_d197_terms_count === 0 && probe.combined_disagreement_terms_count === 0;
    const i9Clean = externalUrls.length === 0;

    const passed = probe.starts_collapsed
      && probe.open_after_refresh
      && boxesOk
      && rowsMatch
      && payloadMatch
      && probe.undefined_text_count === 0
      && probe.horizontal_overflow_px === 0
      && caseErrors.length === 0
      && i3Clean
      && i5Clean
      && i8Clean
      && i9Clean;

    if (!passed) {
      console.error(`[${tag}] failed probe:`, { probe, rowsMatch, payloadMatch, caseErrors, externalUrls });
    }

    return {
      viewport: `${vp.width}x${vp.height}`,
      theme,
      passed,
      host_visible: probe.host_visible,
      starts_collapsed: probe.starts_collapsed,
      open_after_refresh: probe.open_after_refresh,
      panel_visible: probe.panel_visible,
      disagreement_section_visible: probe.disagreement_section_visible,
      disagreement_rows_count: probe.disagreement_rows_count,
      disagreement_rows_visible_count: probe.disagreement_rows_visible_count,
      disagreement_rows_match_expected: rowsMatch,
      payload_disagreement_match_expected: payloadMatch,
      prosemirror_doc_steps: probe.prosemirror_doc_steps,
      undefined_text_count: probe.undefined_text_count,
      inline_colour_styles_count: probe.inline_colour_styles_count,
      mutation_controls_count: probe.mutation_controls_count,
      banned_i8_d197_terms_count: probe.banned_i8_d197_terms_count,
      combined_disagreement_terms_count: probe.combined_disagreement_terms_count,
      horizontal_overflow_px: probe.horizontal_overflow_px,
      console_or_page_errors_count: caseErrors.length,
      external_requests_count: externalUrls.length,
      i3_clean: i3Clean,
      i5_clean: i5Clean,
      i8_clean: i8Clean,
      i9_clean: i9Clean,
    };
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

  const root = mkdtempSync(join(tmpdir(), 'ly08-live-debug-panel-'));
  const cases = [];
  try {
    const { cdp, errors } = await connect(chromeBin, 'ly08-live-debug-panel-chrome-');
    for (const vp of VIEWPORTS) {
      for (const theme of THEMES) {
        cases.push(await runCase(cdp, errors, root, pythonBin, vp, theme));
      }
    }
  } finally {
    await stopBrowser();
    rmSync(root, { recursive: true, force: true });
  }

  const allPassed = cases.length === 4 && cases.every((c) => c.passed);
  const record = {
    check: 'LY-08-live-debug-panel-browser',
    assignment: 'R313/A894',
    provenance: 'LLM-built / synthetic browser verification (provisional)',
    expert_count: 0,
    all_passed: allPassed,
    cases_total: cases.length,
    cases_passed: cases.filter((c) => c.passed).length,
    cases,
  };

  mkdirSync(dirname(outPath), { recursive: true });
  writeFileSync(outPath, `${JSON.stringify(record, null, 2)}\n`);
  console.log(`LY-08 live debug panel browser check: ${record.cases_passed}/${record.cases_total} passed -> ${outPath}`);
  if (!allPassed) {
    console.error(JSON.stringify(cases.filter((c) => !c.passed), null, 2));
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
