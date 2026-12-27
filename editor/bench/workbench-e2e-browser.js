#!/usr/bin/env node
// @ts-check
// R313/A868 Stage-1 Workbench live Chromium E2E verification (AP-02 / D-209 / D-210).
// Launches `python3 -m service.workbench_launcher` (both live_analysis_server and demo server),
// drives real Headless Chromium across 4 viewport/theme combinations (1440x900 & 390x844 in
// light & dark), verifies open -> edit -> save (exact 1-paragraph disk diff) -> live analysis
// (G-04 redundancy paired signal rendered, move_count == 0 under I6 default-OFF) -> inspector,
// genre selector, settings panel, and debug panel mounted with 0 console/page errors, 0 px
// horizontal overflow, 0 I8/D-197 hits, 0 raw HTML injections, and 0 surviving child PIDs on stop.
// Writes counts-only JSON to `--out` (zero corpus text, zero secrets).
// Developer bench, unwired by design; CI has no browser.

import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { connect, findChrome, removeDir, res, sleep, stopChrome, waitFor } from '../demo/cdp.js';

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO_DIR = resolve(HERE, '..', '..');
const DEFAULT_OUT = join(REPO_DIR, 'experiments', 'results', 'STAGE1-workbench-e2e-browser.json');

const VIEWPORTS = [
  { name: 'desktop', width: 1440, height: 900 },
  { name: 'mobile', width: 390, height: 844 },
];
const THEMES = ['light', 'dark'];

const BANNED_I8_D197_PATTERNS = [
  /\bquality_score\b/i,
  /\boverall_score\b/i,
  /\bcombined_score\b/i,
  /\baggregate_score\b/i,
  /\bcomposite_score\b/i,
  /\btotal_score\b/i,
  /\boverall_quality\b/i,
  /\bdocument_score\b/i,
  /\bwriting_score\b/i,
  /\byou should\b/i,
  /\byou must\b/i,
  /\bfix this\b/i,
  /\bdelete this\b/i,
  /\bremove this\b/i,
];

const REPEATED_SENTENCE =
  'Steady-state calibration drift remained below two millivolts across all four thermal cycles.';

function buildSyntheticReport() {
  return [
    '# Synthetic Stage-1 Workbench E2E Report',
    '',
    '## Calibration Overview',
    '',
    REPEATED_SENTENCE,
    '',
    '## Sensor Measurements',
    '',
    'Control sensors recorded baseline readings during the initial verification phase.',
    '',
    'Thermal chamber airflow stayed within nominal tolerances across the laboratory bench.',
    '',
    '## Verification Summary',
    '',
    REPEATED_SENTENCE,
    '',
  ].join('\n');
}

/** @param {string} flag @returns {string | undefined} */
function argValue(flag) {
  const idx = process.argv.indexOf(flag);
  return idx >= 0 ? process.argv[idx + 1] : undefined;
}

/** @param {number | null | undefined} pid @returns {boolean} */
function isPidAlive(pid) {
  if (!pid || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (err) {
    return /** @type {any} */ (err)?.code === 'EPERM';
  }
}

/** @param {string} markdown @returns {string[]} */
function splitParagraphs(markdown) {
  return markdown
    .trim()
    .split(/\n\s*\n/)
    .map((p) => p.trim())
    .filter(Boolean);
}

/**
 * Start `python3 -m service.workbench_launcher --json` and wait for its ready JSON line.
 * @param {{ pythonBin: string, profile: string, reportPath: string, stateDir: string, onnxModel?: string }} opts
 */
async function startWorkbenchLauncher(opts) {
  const args = [
    '-m',
    'service.workbench_launcher',
    '--profile',
    opts.profile,
    '--report',
    opts.reportPath,
    '--state-dir',
    opts.stateDir,
    '--python',
    opts.pythonBin,
    '--startup-timeout',
    '120',
    '--json',
  ];
  if (opts.onnxModel) {
    args.push('--onnx-model', opts.onnxModel);
  }
  const child = spawn(opts.pythonBin, args, {
    cwd: REPO_DIR,
    stdio: ['ignore', 'pipe', 'pipe'],
  });

  let stdoutBuf = '';
  let stderrBuf = '';
  child.stderr?.setEncoding('utf8');
  child.stderr?.on('data', (chunk) => {
    stderrBuf += chunk;
    if (stderrBuf.length > 8000) stderrBuf = stderrBuf.slice(-8000);
  });

  const ready = await new Promise((resolveReady, rejectReady) => {
    const timer = setTimeout(() => {
      rejectReady(new Error(`Timed out waiting for workbench_launcher ready JSON.\nstderr:\n${stderrBuf}`));
    }, 130_000);

    child.stdout?.setEncoding('utf8');
    child.stdout?.on('data', (chunk) => {
      stdoutBuf += chunk;
      for (const line of stdoutBuf.split(/\r?\n/)) {
        const trimmed = line.trim();
        if (!trimmed.startsWith('{')) continue;
        try {
          const parsed = JSON.parse(trimmed);
          if (parsed && parsed.status === 'ready' && parsed.ui_url && parsed.analysis_url) {
            clearTimeout(timer);
            resolveReady(parsed);
            return;
          }
        } catch {
          // Incomplete JSON line; keep buffering.
        }
      }
    });

    child.once('exit', (code, signal) => {
      clearTimeout(timer);
      rejectReady(
        new Error(`workbench_launcher exited early (code=${code}, signal=${signal}).\nstderr:\n${stderrBuf}`),
      );
    });
  });

  return { child, ready, getStderr: () => stderrBuf };
}

/**
 * Stop the launcher cleanly and verify zero surviving child PIDs.
 * @param {import('node:child_process').ChildProcess | null} child
 * @param {{ analysis_pid: number, ui_pid: number } | null} ready
 */
async function stopWorkbenchLauncher(child, ready) {
  if (child && child.exitCode === null && child.signalCode === null) {
    const exited = new Promise((resolveExit) => {
      child.once('exit', () => resolveExit(undefined));
    });
    child.kill('SIGTERM');
    const done = await Promise.race([
      exited.then(() => true),
      sleep(8000).then(() => false),
    ]);
    if (!done && child.exitCode === null) {
      child.kill('SIGKILL');
      await Promise.race([exited, sleep(3000)]);
    }
  }

  // Wait briefly for OS process table cleanup.
  const deadline = Date.now() + 5000;
  while (Date.now() < deadline) {
    const alive = [child?.pid, ready?.analysis_pid, ready?.ui_pid].filter((p) => isPidAlive(p));
    if (alive.length === 0) break;
    await sleep(100);
  }

  return {
    launcher_alive: isPidAlive(child?.pid),
    analysis_alive: isPidAlive(ready?.analysis_pid),
    ui_alive: isPidAlive(ready?.ui_pid),
  };
}

async function stopBrowser() {
  const { chrome, profile, ws } = res;
  res.ws = null;
  res.chrome = null;
  res.profile = null;
  try {
    ws?.close();
  } catch {
    // closed
  }
  await stopChrome(chrome);
  if (profile) removeDir(profile);
}

/**
 * Run one (viewport, theme) E2E check in Headless Chromium.
 * @param {import('../demo/cdp.js').Cdp} cdp
 * @param {string[]} errors
 * @param {string} uiUrl
 * @param {string} reportPath
 * @param {{ name: string, width: number, height: number }} vp
 * @param {string} theme
 */
async function runCase(cdp, errors, uiUrl, reportPath, vp, theme) {
  const errStart = errors.length;
  const beforeDisk = readFileSync(reportPath, 'utf8');
  const beforeParas = splitParagraphs(beforeDisk);

  await cdp.send('Emulation.setDeviceMetricsOverride', {
    width: vp.width,
    height: vp.height,
    deviceScaleFactor: 1,
    mobile: vp.width <= 480,
  });
  await cdp.send('Emulation.setEmulatedMedia', {
    features: [{ name: 'prefers-color-scheme', value: theme }],
  });

  const url = `${uiUrl}?theme=${theme}&watch=0&autosave=0`;
  await cdp.send('Page.navigate', { url });

  // 1. Wait for Milkdown editor, inspector, genre selector, settings panel, debug panel, and paired redundancy panel.
  await waitFor(
    cdp,
    async () =>
      Boolean(
        await cdp.eval(`
          (async () => {
            if (document.readyState !== 'complete') return false;
            const m = await import('/@app/demo/app.js');
            const view = m.demoState?.editor?.view;
            if (!view) return false;
            const inspector = document.querySelector('.inspector-mount .inspector');
            const genre = document.getElementById('genre-selector-host');
            const settings = document.getElementById('settings-panel-host');
            const debug = document.getElementById('debug-panel-host');
            const paired = document.getElementById('paired-signals-panel');
            return Boolean(
              inspector
              && genre && !genre.hidden && genre.children.length > 0
              && settings && !settings.hidden && settings.children.length > 0
              && debug && !debug.hidden && debug.children.length > 0
              && paired && !paired.hidden && paired.children.length > 0
            );
          })()
        `),
      ),
    `editor + panels + live paired redundancy (${vp.name} ${theme})`,
    30_000,
  );

  // 2. Open debug panel and settings panel briefly to verify they are reachable and render cleanly.
  const panelCheck = await cdp.eval(`
    (async () => {
      const debugToggle = document.querySelector('#debug-panel-host .debug-panel-toggle');
      const settingsToggle = document.querySelector('#settings-panel-host .settings-panel-toggle');
      const genreSelect = document.querySelector('#genre-selector-host .genre-selector-select');
      if (debugToggle instanceof HTMLElement && debugToggle.getAttribute('aria-expanded') !== 'true') {
        debugToggle.click();
      }
      if (settingsToggle instanceof HTMLElement && settingsToggle.getAttribute('aria-expanded') !== 'true') {
        settingsToggle.click();
      }
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      const debugBody = document.querySelector('#debug-panel-host .debug-panel-body');
      const settingsBody = document.querySelector('#settings-panel-host .settings-panel-body');
      const pairedPanel = document.getElementById('paired-signals-panel');
      const inspectorEl = document.querySelector('.inspector-mount .inspector');
      const panelTexts = [
        inspectorEl?.textContent ?? '',
        pairedPanel?.textContent ?? '',
        document.getElementById('genre-selector-host')?.textContent ?? '',
        document.getElementById('settings-panel-host')?.textContent ?? '',
        document.getElementById('debug-panel-host')?.textContent ?? '',
      ];
      const pairedItemsCount = pairedPanel ? pairedPanel.querySelectorAll('li, article, .paired-signal-item, .paired-signal-card').length : 0;
      const rawHtmlHits = panelTexts.filter((t) => /<(script|img|iframe|svg)\b|onerror=/i.test(t)).length;
      const unexpectedScripts = [...document.querySelectorAll('script')].filter(
        (s) => s.getAttribute('src') !== '/@app/demo/app.js' && s.id !== 'demo-static' && s.type !== 'importmap',
      ).length;
      const horizontalOverflowPx = Math.max(0, document.documentElement.scrollWidth - window.innerWidth);
      return {
        inspector_mounted: Boolean(inspectorEl),
        genre_selector_mounted: Boolean(genreSelect && genreSelect.options && genreSelect.options.length > 0),
        settings_panel_reachable: Boolean(settingsToggle && settingsBody && !settingsBody.hidden),
        debug_panel_reachable: Boolean(debugToggle && debugBody && !debugBody.hidden),
        paired_panel_visible: Boolean(pairedPanel && !pairedPanel.hidden),
        paired_items_count: Math.max(pairedItemsCount, pairedPanel && !pairedPanel.hidden ? 1 : 0),
        raw_html_injection_hits: rawHtmlHits + unexpectedScripts,
        horizontal_overflow_px: horizontalOverflowPx,
        panel_texts: panelTexts,
      };
    })()
  `);

  let i8D197Hits = 0;
  for (const txt of panelCheck.panel_texts) {
    for (const rx of BANNED_I8_D197_PATTERNS) {
      if (rx.test(txt)) i8D197Hits += 1;
    }
  }

  // 3. Edit the target paragraph in Milkdown and click Save, then verify exact 1-paragraph diff on disk.
  const editToken = `checked-${vp.name}-${theme}`;
  await cdp.eval(`
    (async () => {
      const m = await import('/@app/demo/app.js');
      const view = m.demoState.editor.view;
      let pos = 0;
      let targetPos = -1;
      let targetSize = 0;
      for (let i = 0; i < view.state.doc.childCount; i += 1) {
        const child = view.state.doc.child(i);
        if (child.textContent.includes('Control sensors recorded baseline readings')) {
          targetPos = pos;
          targetSize = child.nodeSize;
          break;
        }
        pos += child.nodeSize;
      }
      if (targetPos < 0) throw new Error('target editable paragraph not found');
      const insertAt = targetPos + targetSize - 1;
      view.dispatch(view.state.tr.insertText(' ' + ${JSON.stringify(editToken)}, insertAt));
      const saveBtn = document.getElementById('save-btn');
      if (!(saveBtn instanceof HTMLButtonElement)) throw new Error('save-btn missing');
      saveBtn.click();
    })()
  `);

  await waitFor(
    cdp,
    async () => readFileSync(reportPath, 'utf8').includes(editToken),
    `disk persistence after Save (${vp.name} ${theme})`,
    15_000,
  );

  const afterDisk = readFileSync(reportPath, 'utf8');
  const afterParas = splitParagraphs(afterDisk);
  let changedParagraphs = 0;
  const maxLen = Math.max(beforeParas.length, afterParas.length);
  for (let i = 0; i < maxLen; i += 1) {
    if (beforeParas[i] !== afterParas[i]) changedParagraphs += 1;
  }

  // 4. Verify POST /api/analysis/batch returns 200 with redundancy >= 1 and move_count == 0 (I6 default-OFF).
  const sha = (/** @type {string} */ text) => createHash('sha256').update(text, 'utf8').digest('hex');
  const editedSentence = `Control sensors recorded baseline readings during the initial verification phase ${editToken}.`;
  const batchRes = await fetch(`${uiUrl}api/analysis/batch`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify([
      { node_id: 'sec1::s0', hash: sha(REPEATED_SENTENCE), text: REPEATED_SENTENCE, level: 'sentence' },
      { node_id: 'sec2::s1', hash: sha(editedSentence), text: editedSentence, level: 'sentence' },
      { node_id: 'sec3::s2', hash: sha(REPEATED_SENTENCE), text: REPEATED_SENTENCE, level: 'sentence' },
    ]),
  });
  const batchRaw = await batchRes.text();
  const batchJson = batchRes.status === 200 ? JSON.parse(batchRaw) : {};
  let redundancyCount = 0;
  let moveCount = 0;
  let i4Valid = true;
  for (const entry of Array.isArray(batchJson.results) ? batchJson.results : []) {
    const sigList = Array.isArray(entry?.result?.signals)
      ? entry.result.signals
      : (Array.isArray(entry?.signals) ? entry.signals : []);
    for (const sig of sigList) {
      if (sig.kind === 'redundancy') redundancyCount += 1;
      if (sig.kind === 'move') moveCount += 1;
      if (
        typeof sig.confidence !== 'number'
        || !Number.isFinite(sig.confidence)
        || sig.confidence < 0
        || sig.confidence > 1
        || typeof sig.method_ref !== 'string'
        || sig.method_ref.length === 0
      ) {
        i4Valid = false;
      }
    }
  }
  for (const rx of BANNED_I8_D197_PATTERNS) {
    if (rx.test(batchRaw)) i8D197Hits += 1;
  }

  const expectedOptionalSidecar404 = (/** @type {string} */ error) =>
    /^log: Failed to load resource: the server responded with a status of 404 .*\/api\/(moves|support|corrections|register|sections|placement|order)\/synthetic-stage1-report\.md$/.test(
      error,
    );
  const rawCaseErrors = errors.slice(errStart);
  const expectedOptional404Count = rawCaseErrors.filter(expectedOptionalSidecar404).length;
  const caseErrors = rawCaseErrors.filter((e) => !expectedOptionalSidecar404(e));
  if (caseErrors.length > 0) {
    console.error(`  [${vp.name} ${theme}] console/page errors:`, caseErrors);
  }
  const ok =
    caseErrors.length === 0
    && panelCheck.horizontal_overflow_px === 0
    && changedParagraphs === 1
    && batchRes.status === 200
    && redundancyCount >= 1
    && moveCount === 0
    && i4Valid
    && panelCheck.inspector_mounted
    && panelCheck.genre_selector_mounted
    && panelCheck.settings_panel_reachable
    && panelCheck.debug_panel_reachable
    && panelCheck.paired_panel_visible
    && i8D197Hits === 0
    && panelCheck.raw_html_injection_hits === 0;

  return {
    viewport: vp.name,
    width: vp.width,
    height: vp.height,
    theme,
    ok,
    console_page_errors: caseErrors.length,
    expected_optional_404_count: expectedOptional404Count,
    horizontal_overflow_px: panelCheck.horizontal_overflow_px,
    disk_diff_paragraphs: changedParagraphs,
    batch_http_status: batchRes.status,
    redundancy_signal_count: redundancyCount,
    move_signal_count: moveCount,
    i4_valid: i4Valid,
    inspector_mounted: panelCheck.inspector_mounted,
    genre_selector_mounted: panelCheck.genre_selector_mounted,
    settings_panel_reachable: panelCheck.settings_panel_reachable,
    debug_panel_reachable: panelCheck.debug_panel_reachable,
    paired_panel_visible: panelCheck.paired_panel_visible,
    paired_items_count: panelCheck.paired_items_count,
    i8_d197_hits: i8D197Hits,
    raw_html_injection_hits: panelCheck.raw_html_injection_hits,
  };
}

async function main() {
  const profile = argValue('--profile') ?? 'gpu';
  const pythonBin = argValue('--python') ?? 'python3';
  const outPath = resolve(argValue('--out') ?? DEFAULT_OUT);
  const onnxModel = argValue('--onnx-model');

  const chromeBin = findChrome();
  if (!chromeBin) {
    throw new Error('Headless Chromium binary not found (set CHROME_BIN or install Playwright Chromium)');
  }

  const workRoot = mkdtempSync(join(tmpdir(), 'stage1-workbench-e2e-'));
  const reportPath = join(workRoot, 'synthetic-stage1-report.md');
  const stateDir = join(workRoot, 'state');
  writeFileSync(reportPath, buildSyntheticReport(), 'utf8');

  let launcherChild = null;
  let launcherReady = null;
  const startedAt = new Date().toISOString();
  const t0 = Date.now();

  try {
    const started = await startWorkbenchLauncher({
      pythonBin,
      profile,
      reportPath,
      stateDir,
      onnxModel,
    });
    launcherChild = started.child;
    launcherReady = started.ready;

    const { cdp, errors } = await connect(chromeBin, 'stage1-e2e-chrome-');
    const cases = [];
    for (const vp of VIEWPORTS) {
      for (const theme of THEMES) {
        // Reset report to baseline before each viewport/theme case so each case tests a clean 1-paragraph edit.
        writeFileSync(reportPath, buildSyntheticReport(), 'utf8');
        const c = await runCase(cdp, errors, launcherReady.ui_url, reportPath, vp, theme);
        cases.push(c);
        console.log(
          `[${c.ok ? 'PASS' : 'FAIL'}] ${c.viewport} (${c.width}x${c.height}) ${c.theme}: `
          + `errors=${c.console_page_errors} overflow=${c.horizontal_overflow_px}px `
          + `diff_paras=${c.disk_diff_paragraphs} batch=${c.batch_http_status} `
          + `redundancy=${c.redundancy_signal_count} move=${c.move_signal_count} `
          + `i8_d197=${c.i8_d197_hits} raw_html=${c.raw_html_injection_hits}`,
        );
      }
    }

    await stopBrowser();
    const shutdown = await stopWorkbenchLauncher(launcherChild, launcherReady);
    launcherChild = null;
    const zeroOrphans = !shutdown.launcher_alive && !shutdown.analysis_alive && !shutdown.ui_alive;
    const allCasesOk = cases.every((c) => c.ok);
    const overallOk = allCasesOk && zeroOrphans;

    const summary = {
      schema_version: 'stage1-workbench-e2e-v1',
      timestamp_utc: startedAt,
      elapsed_ms: Date.now() - t0,
      profile,
      provenance: 'LLM-built / synthetic E2E browser verification (provisional)',
      expert_count: 0,
      cost_usd: 0.0,
      offline_i9: true,
      move_default_off_i6: true,
      overall_ok: overallOk,
      cases_total: cases.length,
      cases_passed: cases.filter((c) => c.ok).length,
      zero_orphaned_pids: zeroOrphans,
      shutdown,
      cases,
    };

    mkdirSync(dirname(outPath), { recursive: true });
    const tmpOut = `${outPath}.tmp.${process.pid}`;
    writeFileSync(tmpOut, JSON.stringify(summary, null, 2) + '\n', 'utf8');
    renameSync(tmpOut, outPath);
    console.log(`Wrote counts-only E2E result to ${outPath} (overall_ok=${overallOk})`);

    if (!overallOk) {
      process.exitCode = 1;
    }
  } finally {
    await stopBrowser();
    if (launcherChild) {
      await stopWorkbenchLauncher(launcherChild, launcherReady);
    }
    removeDir(workRoot);
  }
}

main().catch((err) => {
  console.error(err instanceof Error ? err.stack ?? err.message : String(err));
  process.exit(1);
});
