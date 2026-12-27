// @ts-check
// LY-09 frontend deleted_sections wiring real-browser E2E bench (R313/A901):
// Verifies the full live Python (service.analysis_handler.create_analysis_service +
// TwoLayerAnalysisHandler + SlowPath + LayerReconciler + DisagreementMonitor) <->
// Node (editor/demo/server.js --analysis-url) <-> Browser (editor/demo/app.js?confirmPollMs=200)
// path in real Headless Chromium across 4 cases (1440x900 & 390x844 x light & dark):
// - Loads a 2-section document and waits for both sections to reach [data-signal-layer="confirmed"].
// - Deletes the second section via ProseMirror transaction.
// - Verifies POST /api/analysis/batch carries non-empty deleted_sections for the removed section.
// - Verifies confirmed signals for the deleted section disappear while surviving section stays confirmed.
// - Verifies GET /api/analysis/debug reports forgotten_sections_total >= 1 with zero I8 aggregate keys.
// - Verifies 0 inline colour styles (I3), 0 "undefined" strings, 0 banned I8/D-197 terms,
//   0 px horizontal overflow, 0 unexpected console/page errors, and external_requests_count === 0 (I9).
// - Writes counts-only JSON to experiments/results/LY-09-deleted-sections-browser.json.
// Developer bench, unwired from CI by design (CI has no browser).
import { spawn } from 'node:child_process';
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { connect, findChrome, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';
import { DEFAULT_DIR, REPO_DIR, startDemoServer } from '../demo/server.js';

const DEFAULT_OUT = join(REPO_DIR, 'experiments', 'results', 'LY-09-deleted-sections-browser.json');
const SHARED_VENV_PYTHON = '/work/embed-write/.venv/bin/python';
const FORBIDDEN_I8_KEY_RE = /quality|score|coherence|correct/i;
const VIEWPORTS = [
  { name: 'desktop', width: 1440, height: 900 },
  { name: 'mobile', width: 390, height: 844 },
];
const THEMES = ['light', 'dark'];

const SAMPLE_MD = [
  '# Section One',
  '',
  'First synthetic paragraph in section one for deleted section verification.',
  '',
  '# Section Two',
  '',
  'Second synthetic paragraph in section two for deleted section verification.',
  '',
].join('\n');

const PY_LOOPBACK_SCRIPT = [
  'import json, signal, threading, time',
  'from dataclasses import replace',
  'from pathlib import Path',
  'from analysis.signal_gates import default_flags',
  'from analysis.signals import Signal, registered_kinds',
  'from service.analysis_handler import create_analysis_service',
  '',
  'lock = threading.Lock()',
  'nodes_by_heading = {}',
  'nodes_by_section = {}',
  '',
  'def embed_fn(nodes):',
  '    return {n.node_id: (float(len(n.text)), 1.0) for n in nodes}',
  '',
  'def classify_fn(nodes, _embs):',
  '    with lock:',
  '        by_sec = {}',
  '        for n in nodes:',
  '            if n.section_id:',
  '                by_sec.setdefault(n.section_id, []).append((n.node_id, n.text))',
  '        for sec_id, pairs in by_sec.items():',
  '            nids = [nid for nid, _t in pairs]',
  '            nodes_by_section[sec_id] = nids',
  '            joined = " ".join(t for _nid, t in pairs)',
  '            if "Section One" in joined:',
  '                nodes_by_heading["Section One"] = nids',
  '            if "Section Two" in joined:',
  '                nodes_by_heading["Section Two"] = nids',
  '    return [',
  '        Signal(',
  '            node_id=n.node_id, level=n.level, kind="move", value="context",',
  '            confidence=0.60, method_ref="fast-ly09@1", layer="provisional",',
  '            computed_at="2026-12-27T18:00:00Z",',
  '        )',
  '        for n in nodes',
  '    ]',
  '',
  'def slow_review_fn(section_text, context):',
  '    time.sleep(0.05)',
  '    heading = context.get("section_heading", "")',
  '    with lock:',
  '        if "Section One" in heading or "Section One" in section_text:',
  '            target_ids = list(nodes_by_heading.get("Section One", []))',
  '        elif "Section Two" in heading or "Section Two" in section_text:',
  '            target_ids = list(nodes_by_heading.get("Section Two", []))',
  '        else:',
  '            target_ids = [nid for nids in nodes_by_section.values() for nid in nids]',
  '    return [',
  '        Signal(',
  '            node_id=nid, level="paragraph", kind="move", value="method",',
  '            confidence=0.94, method_ref="slow-ly09@1", layer="confirmed",',
  '            computed_at="2026-12-27T18:00:01Z",',
  '        )',
  '        for nid in target_ids',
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
  '    disagreement_window=100,',
  ')',
  'svc._debug_handler = handler.debug_payload',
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

/** @param {unknown} val @returns {number} */
function countI8Keys(val) {
  if (val === null || typeof val !== 'object') return 0;
  if (Array.isArray(val)) {
    return val.reduce((acc, item) => acc + countI8Keys(item), 0);
  }
  let count = 0;
  for (const [k, v] of Object.entries(val)) {
    if (FORBIDDEN_I8_KEY_RE.test(k)) count += 1;
    count += countI8Keys(v);
  }
  return count;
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
 * Run one (viewport, theme) LY-09 deleted_sections E2E case in Headless Chromium.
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
  /** @type {Array<any>} */
  const batchPayloads = [];
  const onNetwork = (method, params) => {
    if (method === 'Network.requestWillBeSent' && params?.request?.url) {
      const reqUrl = String(params.request.url);
      requestedUrls.push(reqUrl);
      try {
        if (new URL(reqUrl).pathname === '/api/analysis/batch' && typeof params.request.postData === 'string') {
          batchPayloads.push(JSON.parse(params.request.postData));
        }
      } catch { /* ignore malformed */ }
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

    // Step 1: wait for both sections' paragraphs to reach confirmed
    try {
      await waitFor(cdp, async () => Boolean(await cdp.eval(`
        (async () => {
          if (document.readyState !== 'complete') return false;
          const m = await import('/@app/demo/app.js');
          if (!m.demoState?.editor?.view || m.demoState.sample !== 'sample-a.md') return false;
          const confParas = document.querySelectorAll('#editor p[data-signal-layer="confirmed"]');
          return confParas.length >= 2;
        })()
      `)), `initial 2 sections confirmed (${tag})`, 12_000);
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
            confParas: document.querySelectorAll('#editor p[data-signal-layer="confirmed"]').length,
            editorHtml: (document.getElementById('editor')?.innerHTML ?? '').slice(0, 600),
          };
        })()
      `).catch(() => null);
      console.error(`[${tag}] Step 1 diagnostic:`, diag, 'batchPayloads:', batchPayloads.length, 'errors:', errors.slice(errStart));
      throw err;
    }

    const before = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        const view = m.demoState.editor.view;
        let sec2Pos = -1;
        let sec2Id = '';
        view.state.doc.descendants((node, pos) => {
          if (node.type.name === 'heading' && node.textContent.trim() === 'Section Two') {
            sec2Pos = pos;
            sec2Id = String(node.attrs?.id || '').trim();
            return false;
          }
          return true;
        });
        return {
          confirmed_count: document.querySelectorAll('#editor p[data-signal-layer="confirmed"]').length,
          sec2_pos: sec2Pos,
          sec2_id: sec2Id,
          overflow_px: Math.max(0, document.documentElement.scrollWidth - window.innerWidth),
        };
      })()
    `);
    if (before.sec2_pos < 0 || !before.sec2_id) {
      throw new Error(`[${tag}] could not locate Section Two heading in ProseMirror doc`);
    }

    // Step 2: delete Section Two (heading + paragraph) via ProseMirror transaction
    await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        const view = m.demoState.editor.view;
        const tr = view.state.tr.delete(${before.sec2_pos}, view.state.doc.content.size);
        view.dispatch(tr);
        return view.state.doc.childCount;
      })()
    `);

    // Step 3: wait for POST /api/analysis/batch carrying deleted_sections and DOM update
    await waitFor(cdp, async () => {
      const hasDeletePost = batchPayloads.some(
        (p) => p && !Array.isArray(p) && Array.isArray(p.deleted_sections) && p.deleted_sections.includes(before.sec2_id),
      );
      if (!hasDeletePost) return false;
      return Boolean(await cdp.eval(`
        (() => {
          const confParas = document.querySelectorAll('#editor p[data-signal-layer="confirmed"]');
          const text = document.getElementById('editor')?.textContent || '';
          return confParas.length === 1 && !text.includes('Section Two') && text.includes('Section One');
        })()
      `));
    }, `deleted_sections forwarded and surviving section confirmed (${tag})`, 12_000);

    // Step 4: check GET /api/analysis/debug for forgotten_sections_total >= 1 and 0 I8 keys
    const debugRes = await fetch(new URL('/api/analysis/debug', server.url));
    const debugJson = debugRes.ok ? await debugRes.json() : null;
    const forgottenTotal = typeof debugJson?.forgotten_sections_total === 'number'
      ? debugJson.forgotten_sections_total
      : 0;
    const debugI8KeysCount = debugJson ? countI8Keys(debugJson) : 1;

    // Step 5: inspect DOM invariants (I3, I8/D-197, undefined, overflow)
    const after = await cdp.eval(`
      (() => {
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
          confirmed_count: document.querySelectorAll('#editor p[data-signal-layer="confirmed"]').length,
          provisional_count: document.querySelectorAll('#editor p[data-signal-layer="provisional"]').length,
          inline_colour_styles_count: inlineColorViolations,
          undefined_text_count: undefinedCount,
          banned_i8_d197_terms_count: bannedTermsCount,
          overflow_px: Math.max(0, document.documentElement.scrollWidth - window.innerWidth),
        };
      })()
    `);

    const deletedSectionPostsCount = batchPayloads.filter(
      (p) => p && !Array.isArray(p) && Array.isArray(p.deleted_sections) && p.deleted_sections.includes(before.sec2_id),
    ).length;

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
    const i8Clean = after.banned_i8_d197_terms_count === 0 && debugI8KeysCount === 0;
    const i9Clean = externalUrls.length === 0;

    const passed = before.confirmed_count === 2
      && after.confirmed_count === 1
      && after.provisional_count === 0
      && deletedSectionPostsCount === 1
      && forgottenTotal >= 1
      && after.undefined_text_count === 0
      && horizontalOverflowPx === 0
      && caseErrors.length === 0
      && i3Clean
      && i8Clean
      && i9Clean;

    if (!passed) {
      console.error(`[${tag}] failed probe:`, {
        before,
        after,
        deletedSectionPostsCount,
        forgottenTotal,
        debugI8KeysCount,
        caseErrors,
        externalUrls,
      });
    }

    return {
      viewport: `${vp.width}x${vp.height}`,
      theme,
      passed,
      initial_confirmed_count: before.confirmed_count,
      post_delete_confirmed_count: after.confirmed_count,
      post_delete_provisional_count: after.provisional_count,
      deleted_section_posts_count: deletedSectionPostsCount,
      forgotten_sections_total: forgottenTotal,
      debug_i8_keys_count: debugI8KeysCount,
      inline_colour_styles_count: after.inline_colour_styles_count,
      undefined_text_count: after.undefined_text_count,
      banned_i8_d197_terms_count: after.banned_i8_d197_terms_count,
      horizontal_overflow_px: horizontalOverflowPx,
      console_or_page_errors_count: caseErrors.length,
      external_requests_count: externalUrls.length,
      i3_clean: i3Clean,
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

  const root = mkdtempSync(join(tmpdir(), 'ly09-deleted-sections-'));
  const cases = [];
  try {
    const { cdp, errors } = await connect(chromeBin, 'ly09-deleted-sections-chrome-');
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
    check: 'LY-09-deleted-sections-browser',
    assignment: 'R313/A901',
    basis: 'LLM-built / synthetic browser verification (provisional)',
    provenance: 'LLM-built / synthetic browser verification (provisional)',
    expert_count: 0,
    offline: true,
    all_passed: allPassed,
    cases_total: cases.length,
    cases_passed: cases.filter((c) => c.passed).length,
    cases,
  };

  mkdirSync(dirname(outPath), { recursive: true });
  writeFileSync(outPath, `${JSON.stringify(record, null, 2)}\n`);
  console.log(`LY-09 deleted sections browser check: ${record.cases_passed}/${record.cases_total} passed -> ${outPath}`);
  if (!allPassed) {
    console.error(JSON.stringify(cases.filter((c) => !c.passed), null, 2));
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
