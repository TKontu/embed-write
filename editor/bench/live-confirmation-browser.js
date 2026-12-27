// @ts-check
// LY-04 / LY-05 / LY-06 / LY-07 live provisional-to-confirmed polling real-browser E2E bench (R313/A898):
// Verifies the full live Python (service.analysis_handler.create_analysis_service +
// TwoLayerAnalysisHandler + SlowPath + LayerReconciler + DisagreementMonitor) <->
// Node (editor/demo/server.js --analysis-url) <-> Browser (editor/demo/app.js?confirmPollMs=200)
// path in real Headless Chromium across 4 cases (1440x900 & 390x844 x light & dark):
// - Loads live Workbench with ?confirmPollMs=200&watch=0&autosave=0.
// - Verifies initial provisional signals render in the DOM ([data-signal-layer="provisional"]).
// - Waits WITHOUT any user input for automatic confirmation polling to transition rendered signals
//   to [data-signal-layer="confirmed"].
// - Verifies 0 ProseMirror doc steps (I5), 0 px block bounding-box layout shift (RE-07),
//   0 inline colour styles (I3), 0 "undefined" strings, 0 banned I8/D-197 terms,
//   0 px horizontal overflow, 0 unexpected console/page errors, and external_requests_count === 0 (I9).
// - Writes counts-only JSON to experiments/results/LY-04-live-confirmation-browser.json.
// Developer bench, unwired from CI by design (CI has no browser).
import { spawn } from 'node:child_process';
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { connect, findChrome, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';
import { DEFAULT_DIR, REPO_DIR, startDemoServer } from '../demo/server.js';

const DEFAULT_OUT = join(REPO_DIR, 'experiments', 'results', 'LY-04-live-confirmation-browser.json');
const SHARED_VENV_PYTHON = '/work/embed-write/.venv/bin/python';
const VIEWPORTS = [
  { name: 'desktop', width: 1440, height: 900 },
  { name: 'mobile', width: 390, height: 844 },
];
const THEMES = ['light', 'dark'];

const SAMPLE_MD = [
  '# Synthetic Confirmation Polling Sample',
  '',
  'First synthetic paragraph for provisional to confirmed polling verification.',
  '',
  'Second synthetic paragraph for provisional to confirmed polling verification.',
  '',
].join('\n');

const PY_LOOPBACK_SCRIPT = [
  'import json, signal, threading, time',
  'from dataclasses import replace',
  'from pathlib import Path',
  'from analysis.signal_gates import default_flags',
  'from analysis.signals import Signal, registered_kinds',
  'from service.analysis_handler import create_analysis_service',
  'from service.debug_panel import LatencyTracker, build_debug_panel, panel_to_dict',
  '',
  'tracker = LatencyTracker(window_size=100)',
  'lock = threading.Lock()',
  'node_by_text = {}',
  'ordered_nodes = []',
  '',
  'def embed_fn(nodes):',
  '    return {n.node_id: (float(len(n.text)), 1.0) for n in nodes}',
  '',
  'def classify_fn(nodes, _embs):',
  '    with lock:',
  '        ordered_nodes.clear()',
  '        for n in nodes:',
  '            node_by_text[n.text] = n.node_id',
  '            ordered_nodes.append((n.node_id, n.text))',
  '    return [',
  '        Signal(',
  '            node_id=n.node_id, level=n.level, kind="move", value="context",',
  '            confidence=0.60, method_ref="fast-synth@1", layer="provisional",',
  '            computed_at="2026-12-27T16:30:00Z",',
  '        )',
  '        for n in nodes',
  '    ]',
  '',
  'def slow_review_fn(section_text, _context):',
  '    time.sleep(0.9)',
  '    with lock:',
  '        direct_nid = node_by_text.get(section_text)',
  '        snapshot = list(ordered_nodes)',
  '    if direct_nid is not None:',
  '        return [',
  '            Signal(',
  '                node_id=direct_nid, level="paragraph", kind="move", value="method",',
  '                confidence=0.94, method_ref="slow-synth@1", layer="confirmed",',
  '                computed_at="2026-12-27T16:30:01Z",',
  '            )',
  '        ]',
  '    return [',
  '        Signal(',
  '            node_id=nid, level="paragraph", kind="move", value="method",',
  '            confidence=0.94, method_ref="slow-synth@1", layer="confirmed",',
  '            computed_at="2026-12-27T16:30:01Z",',
  '        )',
  '        for nid, _txt in snapshot',
  '    ]',
  '',
  'flags = default_flags(registered_kinds())',
  'flags["move"] = replace(flags["move"], enabled=True)',
  'svc, handler = create_analysis_service(',
  '    embed_fn, classify_fn,',
  '    slow_review_fn=slow_review_fn,',
  '    signal_flags=flags,',
  '    enforce_gates=False,',
  '    results_dir=Path("experiments/results"),',
  '    show_cautious=True,',
  '    triage_cutoff=0.95,',
  '    max_workers=4,',
  '    latency_tracker=tracker,',
  '    disagreement_window=100,',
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
  const proc = spawn(pythonBin, ['-u', '-c', PY_LOOPBACK_SCRIPT], {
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
 * Run one (viewport, theme) LY-04 live confirmation polling E2E case in Headless Chromium.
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

    await cdp.send('Page.navigate', { url: `${server.url}?theme=${theme}&confirmPollMs=200&watch=0&autosave=0` });
    await cdp.send('Page.bringToFront');

    // Step 1: wait for initial provisional signals to render in DOM
    try {
      await waitFor(cdp, async () => Boolean(await cdp.eval(`
        (async () => {
          if (document.readyState !== 'complete') return false;
          const m = await import('/@app/demo/app.js');
          if (!m.demoState?.editor?.view || m.demoState.sample !== 'sample-a.md') return false;
          const prov = document.querySelectorAll('#editor [data-signal-layer="provisional"]');
          return prov.length >= 2;
        })()
      `)), `initial provisional signals rendered (${tag})`, 10_000);
    } catch (err) {
      const diag = await cdp.eval(`
        (async () => {
          const m = await import('/@app/demo/app.js').catch(() => null);
          return {
            readyState: document.readyState,
            sample: m?.demoState?.sample ?? null,
            status: document.getElementById('status')?.textContent ?? null,
            prov: document.querySelectorAll('#editor [data-signal-layer="provisional"]').length,
            conf: document.querySelectorAll('#editor [data-signal-layer="confirmed"]').length,
            editorHtml: (document.getElementById('editor')?.innerHTML ?? '').slice(0, 400),
          };
        })()
      `).catch(() => null);
      console.error(`[${tag}] Step 1 diagnostic:`, diag, 'errors:', errors.slice(errStart));
      throw err;
    }

    // Step 2: snapshot provisional state, block bounding boxes, and attach ProseMirror doc-step counter
    const before = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        const view = m.demoState.editor.view;
        window.__ly04DocSteps = 0;
        const origDispatch = view.dispatch.bind(view);
        view.dispatch = (tr) => {
          window.__ly04DocSteps += tr.steps.length;
          return origDispatch(tr);
        };
        const blocks = Array.from(view.dom.children).map((el) => {
          const r = el.getBoundingClientRect();
          return { top: r.top, left: r.left, width: r.width, height: r.height };
        });
        window.__ly04BeforeBlocks = blocks;
        return {
          provisional_count: document.querySelectorAll('#editor [data-signal-layer="provisional"]').length,
          confirmed_count: document.querySelectorAll('#editor [data-signal-layer="confirmed"]').length,
          block_count: blocks.length,
          overflow_px: Math.max(0, document.documentElement.scrollWidth - window.innerWidth),
        };
      })()
    `);

    // Step 3: wait WITHOUT any user input for automatic confirmation poll to promote to confirmed
    await waitFor(cdp, async () => Boolean(await cdp.eval(`
      (() => {
        const conf = document.querySelectorAll('#editor [data-signal-layer="confirmed"]');
        const prov = document.querySelectorAll('#editor [data-signal-layer="provisional"]');
        return conf.length >= 2 && prov.length === 0;
      })()
    `)), `automatic confirmation promotion (${tag})`, 10_000);

    // Step 4: inspect final DOM state, layout shift, doc steps, I3, I8/D-197, overflow
    const after = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        const view = m.demoState.editor.view;
        const beforeBlocks = Array.isArray(window.__ly04BeforeBlocks) ? window.__ly04BeforeBlocks : [];
        const afterBlocks = Array.from(view.dom.children).map((el) => {
          const r = el.getBoundingClientRect();
          return { top: r.top, left: r.left, width: r.width, height: r.height };
        });
        let maxShiftPx = 0;
        if (beforeBlocks.length !== afterBlocks.length) {
          maxShiftPx = 9999;
        } else {
          for (let i = 0; i < beforeBlocks.length; i += 1) {
            const a = beforeBlocks[i];
            const b = afterBlocks[i];
            maxShiftPx = Math.max(
              maxShiftPx,
              Math.abs(a.top - b.top),
              Math.abs(a.left - b.left),
              Math.abs(a.width - b.width),
              Math.abs(a.height - b.height),
            );
          }
        }

        const signalRoots = [
          document.getElementById('editor'),
          document.getElementById('paired-signals-panel'),
          document.getElementById('descriptive-signals-panel'),
          document.getElementById('debug-panel-host'),
          document.getElementById('status'),
          document.querySelector('.inspector'),
        ].filter(Boolean);

        const inlineColorViolations = signalRoots.reduce((acc, root) => {
          const nodes = [root, ...Array.from(root.querySelectorAll('[style]'))].filter((el) => el.hasAttribute('style'));
          return acc + nodes.filter((el) => {
            const st = el.getAttribute('style') || '';
            return /(?:^|;)\\s*(?:color|background|background-color|border-color|outline-color|fill|stroke)\\s*:/i.test(st);
          }).length;
        }, 0);

        const signalText = signalRoots.map((el) => el.textContent || '').join('\\n');
        const undefinedCount = (signalText.match(/\\bundefined\\b/gi) || []).length;

        const directiveRe = /\\b(filler|fluff|cuttable|trim|keep|cut|delete|remove|rewrite|bloat|bloated|verbose|verbosity|wordy|shorten|condense|eliminate|must[_ -]fix|should[_ -](?:cut|trim|delete|remove|rewrite|shorten))\\b/gi;
        const aggregateKeyRe = /\\b(quality_score|overall_score|combined_score|aggregate_score|overall_disagreement|composite_score|total_score|overall_quality|document_score|writing_score)\\b/gi;
        const bannedTermsCount = (signalText.match(directiveRe) || []).length
          + (signalText.match(aggregateKeyRe) || []).length;

        return {
          provisional_count: document.querySelectorAll('#editor [data-signal-layer="provisional"]').length,
          confirmed_count: document.querySelectorAll('#editor [data-signal-layer="confirmed"]').length,
          prosemirror_doc_steps: Number(window.__ly04DocSteps || 0),
          max_layout_shift_px: Number(maxShiftPx.toFixed(3)),
          inline_colour_styles_count: inlineColorViolations,
          undefined_text_count: undefinedCount,
          banned_i8_d197_terms_count: bannedTermsCount,
          overflow_px: Math.max(0, document.documentElement.scrollWidth - window.innerWidth),
        };
      })()
    `);

    const batchRequestsCount = requestedUrls.filter((u) => {
      try {
        return new URL(u).pathname === '/api/analysis/batch';
      } catch {
        return false;
      }
    }).length;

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

    const horizontalOverflowPx = Math.max(before.overflow_px, after.overflow_px);
    const i3Clean = after.inline_colour_styles_count === 0;
    const i5Clean = after.prosemirror_doc_steps === 0;
    const re07Clean = after.max_layout_shift_px === 0;
    const i8Clean = after.banned_i8_d197_terms_count === 0;
    const i9Clean = externalUrls.length === 0;

    const passed = before.provisional_count >= 2
      && after.confirmed_count >= 2
      && after.provisional_count === 0
      && batchRequestsCount >= 2
      && after.undefined_text_count === 0
      && horizontalOverflowPx === 0
      && caseErrors.length === 0
      && i3Clean
      && i5Clean
      && re07Clean
      && i8Clean
      && i9Clean;

    if (!passed) {
      console.error(`[${tag}] failed probe:`, { before, after, batchRequestsCount, caseErrors, externalUrls });
    }

    return {
      viewport: `${vp.width}x${vp.height}`,
      theme,
      passed,
      initial_provisional_count: before.provisional_count,
      final_provisional_count: after.provisional_count,
      final_confirmed_count: after.confirmed_count,
      batch_requests_count: batchRequestsCount,
      prosemirror_doc_steps: after.prosemirror_doc_steps,
      max_layout_shift_px: after.max_layout_shift_px,
      inline_colour_styles_count: after.inline_colour_styles_count,
      undefined_text_count: after.undefined_text_count,
      banned_i8_d197_terms_count: after.banned_i8_d197_terms_count,
      horizontal_overflow_px: horizontalOverflowPx,
      console_or_page_errors_count: caseErrors.length,
      external_requests_count: externalUrls.length,
      i3_clean: i3Clean,
      i5_clean: i5Clean,
      re07_clean: re07Clean,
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

  const root = mkdtempSync(join(tmpdir(), 'ly04-live-confirmation-'));
  const cases = [];
  try {
    const { cdp, errors } = await connect(chromeBin, 'ly04-live-confirmation-chrome-');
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
    check: 'LY-04-live-confirmation-browser',
    assignment: 'R313/A898',
    provenance: 'LLM-built / synthetic browser verification (provisional)',
    expert_count: 0,
    all_passed: allPassed,
    cases_total: cases.length,
    cases_passed: cases.filter((c) => c.passed).length,
    cases,
  };

  mkdirSync(dirname(outPath), { recursive: true });
  writeFileSync(outPath, `${JSON.stringify(record, null, 2)}\n`);
  console.log(`LY-04 live confirmation browser check: ${record.cases_passed}/${record.cases_total} passed -> ${outPath}`);
  if (!allPassed) {
    console.error(JSON.stringify(cases.filter((c) => !c.passed), null, 2));
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
