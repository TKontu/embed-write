// @ts-check
// RD-03 live Workbench redundancy suppression mark -> reload -> unmark -> reload real-browser E2E bench (R313/A896):
// Verifies the full live Node (editor/demo/server.js --suppression-store + loopback analysis server) <->
// Browser (editor/demo/app.js + renderPairedPanel) <-> Python (analysis.redundancy_suppression.SuppressionStore)
// path in real Headless Chromium across 4 cases (1440x900 & 390x844 x light & dark):
// - Initial load shows active redundancy pair card (.paired-signal-card) with "Mark intentional" button.
// - Clicking "Mark intentional" hides active card, keeps #paired-signals-panel visible with collapsed
//   <details class="paired-suppressed-details"> ("Marked intentional (1)"), makes 0 ProseMirror doc steps (I5),
//   and persists to suppressions.jsonl (verified via Python SuppressionStore).
// - Reloading the page preserves the suppressed state (0 active cards, collapsed "Marked intentional (1)").
// - Expanding <details> and clicking "Show again" sends DELETE /api/suppressions, restores the active card,
//   removes "Marked intentional", makes 0 ProseMirror doc steps (I5), and persists unmark to suppressions.jsonl
//   (verified via Python SuppressionStore).
// - Reloading the page again preserves the restored state (1 active card, no "Marked intentional" details).
// - Verifies 0 ProseMirror doc steps (I5), 0 inline colour styles (I3), 0 "undefined" strings,
//   0 banned I8/D-197 terms, 0 px horizontal overflow, 0 unexpected console/page errors, and
//   external_requests_count === 0 via CDP Network.requestWillBeSent (I9).
// - Writes counts-only JSON to experiments/results/RD-03-live-suppression-browser.json.
// Developer bench, unwired from CI by design (CI has no browser).
import { spawnSync } from 'node:child_process';
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { createServer as createHttpServer } from 'node:http';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { sidecarPath } from 'docmodel';
import { connect, findChrome, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';
import { DEFAULT_DIR, REPO_DIR, startDemoServer } from '../demo/server.js';

const DEFAULT_OUT = join(REPO_DIR, 'experiments', 'results', 'RD-03-live-suppression-browser.json');
const SHARED_VENV_PYTHON = '/work/embed-write/.venv/bin/python';
const VIEWPORTS = [
  { name: 'desktop', width: 1440, height: 900 },
  { name: 'mobile', width: 390, height: 844 },
];
const THEMES = ['light', 'dark'];

const SAMPLE_MD = [
  '# Synthetic Section One',
  '',
  'Synthetic observation alpha for RD-03 browser verification.',
  '',
  '# Synthetic Section Two',
  '',
  'Synthetic observation beta for RD-03 browser verification.',
  '',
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

/** @param {string} root @param {string} tag */
function prepareCaseFixtures(root, tag) {
  const caseDir = join(root, tag);
  const samplesDir = join(caseDir, 'samples');
  const storePath = join(caseDir, 'suppressions.jsonl');
  mkdirSync(samplesDir, { recursive: true });
  writeFileSync(join(samplesDir, 'sample-a.md'), SAMPLE_MD, 'utf8');
  copyFileSync(join(DEFAULT_DIR, 'genre.json'), join(samplesDir, 'genre.json'));
  copyFileSync(join(DEFAULT_DIR, 'legend.json'), join(samplesDir, 'legend.json'));
  return { caseDir, samplesDir, storePath };
}

/** Start a local loopback HTTP analysis server emitting one redundancy pair for the two synthetic paragraphs. */
async function startLoopbackAnalysisServer() {
  const srv = createHttpServer((req, resp) => {
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      if (req.url === '/v1/debug') {
        resp.writeHead(200, { 'content-type': 'application/json' });
        resp.end(JSON.stringify({ caches: [], latency: [], disagreement: [], gates: {} }));
        return;
      }
      if (req.url === '/v1/batch' && req.method === 'POST') {
        const payload = JSON.parse(Buffer.concat(chunks).toString('utf8'));
        const items = Array.isArray(payload) ? payload : (Array.isArray(payload?.items) ? payload.items : []);
        const paras = items.filter((it) => typeof it.text === 'string' && it.text.startsWith('Synthetic observation'));
        const results = paras.length >= 2
          ? [{
              id: paras[0].node_id,
              signals: [{
                node_id: paras[0].node_id,
                level: 'paragraph',
                kind: 'redundancy',
                value: {
                  other_node_id: paras[1].node_id,
                  observation: 'repeated_passage',
                  similarity: 0.94,
                  self_text: paras[0].text,
                  other_text: paras[1].text,
                },
                confidence: 0.94,
                method_ref: 'redundancy/cosine',
                layer: 'provisional',
              }],
            }]
          : [];
        resp.writeHead(200, { 'content-type': 'application/json' });
        resp.end(JSON.stringify({ results }));
        return;
      }
      resp.writeHead(404);
      resp.end('not found');
    });
  });
  await new Promise((r) => srv.listen(0, '127.0.0.1', r));
  const port = /** @type {import('node:net').AddressInfo} */ (srv.address()).port;
  return {
    url: `http://127.0.0.1:${port}`,
    close: () => new Promise((r) => srv.close(r)),
  };
}

/**
 * Query Python `analysis.redundancy_suppression.SuppressionStore(storePath).suppressed(docKey)`.
 * @param {string} pythonBin
 * @param {string} storePath
 * @param {string} docKey
 */
function queryPythonSuppressionStore(pythonBin, storePath, docKey) {
  const pyCode = [
    'import json, sys',
    'from analysis.redundancy_suppression import SuppressionStore',
    'store = SuppressionStore(sys.argv[1])',
    'pairs = sorted(sorted(list(p)) for p in store.suppressed(sys.argv[2]))',
    'print(json.dumps({"ok": True, "count": len(pairs)}), end="")',
  ].join('\n');
  const out = spawnSync(pythonBin, ['-c', pyCode, storePath, docKey], {
    cwd: REPO_DIR,
    encoding: 'utf8',
    timeout: 20_000,
  });
  if (out.status !== 0) {
    return { ok: false, count: -1, error: out.stderr.trim() };
  }
  try {
    return JSON.parse(out.stdout);
  } catch (err) {
    return { ok: false, count: -1, error: String(err) };
  }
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
 * Evaluate DOM invariants (I3, I8/D-197, undefined, horizontal overflow) in the active page.
 * @param {import('../demo/cdp.js').Cdp} cdp
 */
async function probePanelInvariants(cdp) {
  return cdp.eval(`
    (() => {
      const panel = document.getElementById('paired-signals-panel');
      const status = document.getElementById('suppressed-pairs-status');
      const text = [panel?.textContent || '', status?.textContent || ''].join(' ');
      const undefinedCount = (text.match(/\\bundefined\\b/gi) || []).length;

      const styledNodes = [
        ...(panel ? [panel, ...Array.from(panel.querySelectorAll('[style]'))] : []),
        ...(status ? [status, ...Array.from(status.querySelectorAll('[style]'))] : []),
      ].filter((el) => el.hasAttribute('style'));

      const i8Re = /quality|score|coherence|correct/gi;
      const d197Re = /\\b(qualities|coherent|fillers?|fluffy?|cuttable|trims?|trimmed|trimming|keeps?|keeping|cuts?|cutting|deletes?|deleted|deleting|removes?|removed|removing|rewrites?|rewritten|rewriting|throat[_ -]clearing|empty[_ -]metadiscourse|bloat(?:ed)?|verbose|verbosity|wordy|shortens?|shortened|shortening|condenses?|condensed|condensing|eliminates?|eliminated|eliminating|must[_ -]fix|should[_ -](?:cut|trim|delete|remove|rewrite|shorten))\\b/gi;
      const bannedCount = (text.match(i8Re) || []).length + (text.match(d197Re) || []).length;
      const overflowPx = Math.max(0, document.documentElement.scrollWidth - window.innerWidth);

      return {
        undefined_count: undefinedCount,
        inline_colour_styles_count: styledNodes.length,
        banned_i8_d197_terms_count: bannedCount,
        horizontal_overflow_px: overflowPx,
      };
    })()
  `);
}

/**
 * Run one (viewport, theme) RD-03 mark -> reload -> unmark -> reload E2E case in Headless Chromium.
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
  const analysisSvc = await startLoopbackAnalysisServer();
  const server = await startDemoServer({
    dir: fixtures.samplesDir,
    port: 0,
    analysisUrl: analysisSvc.url,
    suppressionStorePath: fixtures.storePath,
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

  const pageUrl = `${server.url}?theme=${theme}&watch=0&autosave=0`;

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

    // Step 1: Load live Workbench and verify active redundancy pair card appears
    await cdp.send('Page.navigate', { url: pageUrl });
    await cdp.send('Page.bringToFront');

    await waitFor(cdp, async () => Boolean(await cdp.eval(`
      (async () => {
        if (document.readyState !== 'complete') return false;
        const m = await import('/@app/demo/app.js');
        if (!m.demoState?.editor?.view || m.demoState.sample !== 'sample-a.md') return false;
        const panel = document.getElementById('paired-signals-panel');
        if (!panel || panel.hidden) return false;
        return Boolean(panel.querySelector('button[data-suppress-pair]'));
      })()
    `)), `initial redundancy pair card ready (${tag})`);

    // Persist block-id sidecar to disk so reloads restore identical block IDs (AP-07)
    const sidecarText = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        return m.demoState.editor.snapshot().sidecar || '';
      })()
    `);
    if (sidecarText) {
      writeFileSync(sidecarPath(join(fixtures.samplesDir, 'sample-a.md')), String(sidecarText), 'utf8');
    }

    const invInitial = await probePanelInvariants(cdp);

    // Step 2: Click "Mark intentional" -> active card disappears, collapsed "Marked intentional (1)" stays visible, 0 doc steps
    const markResult = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        const view = m.demoState.editor.view;
        let docSteps = 0;
        const origDispatch = view.dispatch.bind(view);
        view.dispatch = (tr) => {
          docSteps += tr.steps.length;
          return origDispatch(tr);
        };
        const panel = document.getElementById('paired-signals-panel');
        const btn = panel.querySelector('button[data-suppress-pair]');
        btn.click();
        return { clicked: true, getSteps: () => docSteps };
      })()
    `);
    void markResult;

    // Install step counter directly and verify settled DOM after mark
    const afterMark = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        for (let i = 0; i < 60; i += 1) {
          const panel = document.getElementById('paired-signals-panel');
          const details = panel?.querySelector('details.paired-suppressed-details');
          if (details && panel.querySelectorAll('.paired-signal-card').length === 0) break;
          await new Promise((r) => setTimeout(r, 25));
        }
        await new Promise((r) => setTimeout(r, 80));
        const panel = document.getElementById('paired-signals-panel');
        const details = panel?.querySelector('details.paired-suppressed-details');
        const summary = details?.querySelector('summary');
        return {
          panel_visible: Boolean(panel && !panel.hidden),
          active_cards: panel ? panel.querySelectorAll('.paired-signal-card').length : -1,
          details_present: Boolean(details),
          details_collapsed: Boolean(details && !details.open),
          summary_text: summary ? summary.textContent : '',
          suppressed_count: m.demoState.suppressedPairs.length,
        };
      })()
    `);

    const invAfterMark = await probePanelInvariants(cdp);
    const pyAfterMark = queryPythonSuppressionStore(pythonBin, fixtures.storePath, 'sample-a.md');

    // Step 3: Reload page -> verify suppression persisted
    await cdp.send('Page.navigate', { url: pageUrl });
    await waitFor(cdp, async () => Boolean(await cdp.eval(`
      (async () => {
        if (document.readyState !== 'complete') return false;
        const m = await import('/@app/demo/app.js');
        if (!m.demoState?.editor?.view || m.demoState.sample !== 'sample-a.md') return false;
        const panel = document.getElementById('paired-signals-panel');
        const details = panel?.querySelector('details.paired-suppressed-details');
        return Boolean(panel && !panel.hidden && details && m.demoState.suppressedPairs.length === 1);
      })()
    `)), `suppression persisted after reload (${tag})`);

    const afterReload1 = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        const panel = document.getElementById('paired-signals-panel');
        const details = panel?.querySelector('details.paired-suppressed-details');
        const summary = details?.querySelector('summary');
        return {
          panel_visible: Boolean(panel && !panel.hidden),
          active_cards: panel ? panel.querySelectorAll('.paired-signal-card').length : -1,
          details_present: Boolean(details),
          details_collapsed: Boolean(details && !details.open),
          summary_text: summary ? summary.textContent : '',
          suppressed_count: m.demoState.suppressedPairs.length,
        };
      })()
    `);

    // Step 4: Expand <details>, check overflow/invariants, then click "Show again" with step counter
    await cdp.eval(`
      (() => {
        const details = document.querySelector('#paired-signals-panel details.paired-suppressed-details');
        if (details) details.open = true;
      })()
    `);
    const invExpanded = await probePanelInvariants(cdp);

    const afterUnmark = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        const view = m.demoState.editor.view;
        let docSteps = 0;
        const origDispatch = view.dispatch.bind(view);
        view.dispatch = (tr) => {
          docSteps += tr.steps.length;
          return origDispatch(tr);
        };
        const beforeMd = m.demoState.editor.getMarkdown();
        const btn = document.querySelector('#paired-signals-panel button.paired-signal-unsuppress');
        if (!btn) throw new Error('Show again button missing');
        btn.click();
        for (let i = 0; i < 80; i += 1) {
          const panel = document.getElementById('paired-signals-panel');
          if (panel && panel.querySelectorAll('.paired-signal-card').length === 1 && !panel.querySelector('details.paired-suppressed-details')) {
            break;
          }
          await new Promise((r) => setTimeout(r, 25));
        }
        await new Promise((r) => setTimeout(r, 80));
        const panel = document.getElementById('paired-signals-panel');
        return {
          doc_steps: docSteps,
          markdown_unchanged: m.demoState.editor.getMarkdown() === beforeMd,
          panel_visible: Boolean(panel && !panel.hidden),
          active_cards: panel ? panel.querySelectorAll('.paired-signal-card').length : -1,
          details_present: Boolean(panel?.querySelector('details.paired-suppressed-details')),
          suppressed_count: m.demoState.suppressedPairs.length,
        };
      })()
    `);

    const invAfterUnmark = await probePanelInvariants(cdp);
    const pyAfterUnmark = queryPythonSuppressionStore(pythonBin, fixtures.storePath, 'sample-a.md');

    // Step 5: Reload page again -> verify restoration persisted
    await cdp.send('Page.navigate', { url: pageUrl });
    await waitFor(cdp, async () => Boolean(await cdp.eval(`
      (async () => {
        if (document.readyState !== 'complete') return false;
        const m = await import('/@app/demo/app.js');
        if (!m.demoState?.editor?.view || m.demoState.sample !== 'sample-a.md') return false;
        const panel = document.getElementById('paired-signals-panel');
        return Boolean(panel && !panel.hidden && panel.querySelectorAll('.paired-signal-card').length === 1);
      })()
    `)), `restoration persisted after second reload (${tag})`);

    const afterReload2 = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        const panel = document.getElementById('paired-signals-panel');
        return {
          panel_visible: Boolean(panel && !panel.hidden),
          active_cards: panel ? panel.querySelectorAll('.paired-signal-card').length : -1,
          details_present: Boolean(panel?.querySelector('details.paired-suppressed-details')),
          suppressed_count: m.demoState.suppressedPairs.length,
        };
      })()
    `);

    // Also run one more mark with explicit step counter to record mark_doc_steps deterministically
    const markDocSteps = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        const view = m.demoState.editor.view;
        let docSteps = 0;
        const origDispatch = view.dispatch.bind(view);
        view.dispatch = (tr) => {
          docSteps += tr.steps.length;
          return origDispatch(tr);
        };
        const btn = document.querySelector('#paired-signals-panel button[data-suppress-pair]');
        if (btn) btn.click();
        await new Promise((r) => setTimeout(r, 80));
        return docSteps;
      })()
    `);

    const expectedNoise = (error) => (
      /^log: Failed to load resource: the server responded with a status of (404|503) .*\/api\/(sections|placement|moves|support|register|settings|genre-selection|edit-log|sidecar|recent-files)/.test(error)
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

    const allInvs = [invInitial, invAfterMark, invExpanded, invAfterUnmark];
    const undefinedCount = allInvs.reduce((acc, x) => acc + x.undefined_count, 0);
    const inlineColorCount = allInvs.reduce((acc, x) => acc + x.inline_colour_styles_count, 0);
    const bannedTermsCount = allInvs.reduce((acc, x) => acc + x.banned_i8_d197_terms_count, 0);
    const maxOverflowPx = Math.max(...allInvs.map((x) => x.horizontal_overflow_px));
    const totalDocSteps = Number(markDocSteps) + Number(afterUnmark.doc_steps);

    const markOk = afterMark.panel_visible
      && afterMark.active_cards === 0
      && afterMark.details_present
      && afterMark.details_collapsed
      && afterMark.summary_text === 'Marked intentional (1)'
      && afterMark.suppressed_count === 1
      && pyAfterMark.ok === true
      && pyAfterMark.count === 1;

    const reload1Ok = afterReload1.panel_visible
      && afterReload1.active_cards === 0
      && afterReload1.details_present
      && afterReload1.details_collapsed
      && afterReload1.summary_text === 'Marked intentional (1)'
      && afterReload1.suppressed_count === 1;

    const unmarkOk = afterUnmark.markdown_unchanged
      && afterUnmark.panel_visible
      && afterUnmark.active_cards === 1
      && !afterUnmark.details_present
      && afterUnmark.suppressed_count === 0
      && pyAfterUnmark.ok === true
      && pyAfterUnmark.count === 0;

    const reload2Ok = afterReload2.panel_visible
      && afterReload2.active_cards === 1
      && !afterReload2.details_present
      && afterReload2.suppressed_count === 0;

    const i3Clean = inlineColorCount === 0;
    const i5Clean = totalDocSteps === 0 && afterUnmark.markdown_unchanged;
    const i8Clean = bannedTermsCount === 0;
    const i9Clean = externalUrls.length === 0;

    const passed = markOk
      && reload1Ok
      && unmarkOk
      && reload2Ok
      && undefinedCount === 0
      && maxOverflowPx === 0
      && caseErrors.length === 0
      && i3Clean
      && i5Clean
      && i8Clean
      && i9Clean;

    if (!passed) {
      console.error(`[${tag}] failed:`, {
        afterMark,
        pyAfterMark,
        afterReload1,
        afterUnmark,
        pyAfterUnmark,
        afterReload2,
        totalDocSteps,
        undefinedCount,
        inlineColorCount,
        bannedTermsCount,
        maxOverflowPx,
        caseErrors,
        externalUrls,
      });
    }

    return {
      viewport: `${vp.width}x${vp.height}`,
      theme,
      passed,
      mark_persisted_ok: markOk,
      reload_after_mark_ok: reload1Ok,
      unmark_restored_ok: unmarkOk,
      reload_after_unmark_ok: reload2Ok,
      python_store_after_mark_count: pyAfterMark.count,
      python_store_after_unmark_count: pyAfterUnmark.count,
      prosemirror_doc_steps: totalDocSteps,
      undefined_text_count: undefinedCount,
      inline_colour_styles_count: inlineColorCount,
      banned_i8_d197_terms_count: bannedTermsCount,
      horizontal_overflow_px: maxOverflowPx,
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
    await analysisSvc.close();
  }
}

async function main() {
  const outPath = resolve(argValue('--out') ?? DEFAULT_OUT);
  const chromeBin = findChrome();
  if (!chromeBin) throw new Error('Chromium binary not found (set CHROME_BIN or install playwright chromium)');
  const pythonBin = resolvePythonBin();

  const root = mkdtempSync(join(tmpdir(), 'rd03-live-suppression-'));
  const cases = [];
  try {
    const { cdp, errors } = await connect(chromeBin, 'rd03-live-suppression-chrome-');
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
    check: 'RD-03-live-suppression-browser',
    assignment: 'R313/A896',
    provenance: 'LLM-built / synthetic browser verification (provisional)',
    expert_count: 0,
    all_passed: allPassed,
    cases_total: cases.length,
    cases_passed: cases.filter((c) => c.passed).length,
    cases,
  };

  mkdirSync(dirname(outPath), { recursive: true });
  writeFileSync(outPath, `${JSON.stringify(record, null, 2)}\n`);
  console.log(`RD-03 live suppression browser check: ${record.cases_passed}/${record.cases_total} passed -> ${outPath}`);
  if (!allPassed) {
    console.error(JSON.stringify(cases.filter((c) => !c.passed), null, 2));
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
