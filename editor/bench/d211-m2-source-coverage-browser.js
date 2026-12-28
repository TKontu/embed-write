#!/usr/bin/env node
// @ts-check
// D-211 M2b: 4/4 light/dark Headless Chromium E2E for --sources, D-192 P3 source-coverage UI,
// SP-04 numeric mismatch details, RD-03 "Mark intentional" suppression persistence, and
// "Export LLM context" (POST /api/analysis/export-context -> stw.signal/v2).
// Launches `python3 -m service.workbench_launcher --preset stage1-live --sources <temp> --profile gpu`.
// Writes counts/metrics-only JSON to experiments/results/D211-M2-source-coverage-browser.json.

import { spawn } from 'node:child_process';
import { mkdirSync, mkdtempSync, renameSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { connect, findChrome, removeDir, res, sleep, stopChrome, waitFor } from '../demo/cdp.js';

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO_DIR = resolve(HERE, '..', '..');
const DEFAULT_OUT = join(REPO_DIR, 'experiments', 'results', 'D211-M2-source-coverage-browser.json');
const DEFAULT_HF_MODEL_DIR = '/work/embed-write/output/hf-rhetorical-moves-v1';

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

function buildSyntheticDoc() {
  return [
    '# Synthetic Source-Coverage E2E Report',
    '',
    '## Instrumentation',
    '',
    'Optical interferometers recorded axial displacement at ten kilohertz without aliasing.',
    '',
    '## Thermal Measurements',
    '',
    'The cooling manifold pressure drop measured 31.2 kPa during steady-state operation.',
    '',
    '## Summary',
    '',
    'Post-run inspection confirmed zero delamination along the ceramic insulator seams.',
    '',
  ].join('\n');
}

function buildSyntheticSources() {
  return [
    '# Synthetic Source Pack',
    '',
    '- Optical interferometers recorded axial displacement at ten kilohertz without aliasing.',
    '- The cooling manifold pressure drop measured 18.5 kPa during steady-state operation.',
    '- Helium mass spectrometry verified vacuum chamber leak rates below ten to the minus nine mbar liters per second.',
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

/**
 * Start `python3 -m service.workbench_launcher --preset stage1-live --sources ... --json`.
 * @param {{ pythonBin: string, profile: string, hfModelDir: string, reportPath: string, sourcesPath: string, stateDir: string }} opts
 */
async function startWorkbenchLauncher(opts) {
  const args = [
    '-m',
    'service.workbench_launcher',
    '--profile',
    opts.profile,
    '--enable-marks',
    '--enable-contextual-density',
    '--enable-section-pacing',
    '--enable-cross-section-consistency',
    '--consistency-claim-roles',
    '--sources',
    opts.sourcesPath,
    '--hf-model-dir',
    opts.hfModelDir,
    '--report',
    opts.reportPath,
    '--state-dir',
    opts.stateDir,
    '--python',
    opts.pythonBin,
    '--startup-timeout',
    '150',
    '--json',
  ];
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
    }, 160_000);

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
          // keep buffering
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
 * @param {string} reportName
 * @param {{ name: string, width: number, height: number }} vp
 * @param {string} theme
 */
async function runCase(cdp, errors, uiUrl, reportName, vp, theme) {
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

  const url = `${uiUrl}?theme=${theme}&watch=0&autosave=0`;
  await cdp.send('Page.navigate', { url });

  // 1. Wait for #source-coverage-panel to render live source_coverage items including SP-04 numeric mismatch
  await waitFor(
    cdp,
    async () =>
      Boolean(
        await cdp.eval(`
          (() => {
            if (document.readyState !== 'complete') return false;
            const panel = document.getElementById('source-coverage-panel');
            if (!panel || panel.hidden) return false;
            const cards = panel.querySelectorAll('.source-coverage-card');
            const mismatches = panel.querySelectorAll('.source-coverage-mismatches li');
            const exportBtn = document.getElementById('export-context-btn');
            return cards.length >= 2 && mismatches.length >= 1 && exportBtn && !exportBtn.hidden;
          })()
        `),
      ),
    `source-coverage panel + SP-04 mismatch (${vp.name} ${theme})`,
    45_000,
  );

  // 2. Inspect initial DOM state, overflow, I3 inline styles, I8/D-197 text
  const initialCheck = await cdp.eval(`
    (() => {
      const panel = document.getElementById('source-coverage-panel');
      const cards = panel ? panel.querySelectorAll('.source-coverage-card').length : 0;
      const mismatches = panel ? panel.querySelectorAll('.source-coverage-mismatches li').length : 0;
      const markBtns = panel ? panel.querySelectorAll('.source-coverage-suppress-btn').length : 0;
      const inlineStyles = panel ? panel.querySelectorAll('[style]').length : 0;
      const overflowPx = Math.max(0, Math.round(document.documentElement.scrollWidth - window.innerWidth));
      const panelText = panel ? (panel.textContent || '') : '';
      return {
        cards,
        mismatches,
        markBtns,
        inlineStyles,
        overflowPx,
        has185And312: panelText.includes('18.5') && panelText.includes('31.2'),
        bodyText: document.body ? (document.body.innerText || '') : '',
      };
    })()
  `);

  let i8D197Hits = 0;
  for (const rx of BANNED_I8_D197_PATTERNS) {
    if (rx.test(initialCheck.bodyText)) i8D197Hits += 1;
  }

  // 3. Click "Export LLM context" and verify stw.signal/v2 envelope renders cleanly
  await cdp.eval(`document.getElementById('export-context-btn')?.click()`);
  await waitFor(
    cdp,
    async () =>
      Boolean(
        await cdp.eval(`
          (() => {
            const p = document.getElementById('export-context-panel');
            return Boolean(p && !p.hidden && (p.textContent || '').includes('stw.signal/v2'));
          })()
        `),
      ),
    `export LLM context panel (${vp.name} ${theme})`,
    15_000,
  );

  const exportCheck = await cdp.eval(`
    (async () => {
      const m = await import('/@app/demo/app.js');
      const env = m.demoState?.lastExportedContext ?? null;
      const panel = document.getElementById('export-context-panel');
      const inlineStyles = panel ? panel.querySelectorAll('[style]').length : 0;
      const overflowPx = Math.max(0, Math.round(document.documentElement.scrollWidth - window.innerWidth));
      return {
        schema: env?.schema ?? null,
        hasEpistemicNotice: typeof env?.epistemic_notice === 'string' && env.epistemic_notice.length > 0,
        groundingCount: Array.isArray(env?.grounding_and_consistency) ? env.grounding_and_consistency.length : 0,
        inlineStyles,
        overflowPx,
      };
    })()
  `);

  // 4. Click "Mark intentional" on first suppressible source-coverage item, verify persistence via API, then restore
  const beforeMarkCount = initialCheck.cards;
  await cdp.eval(`document.querySelector('#source-coverage-panel .source-coverage-suppress-btn')?.click()`);
  await waitFor(
    cdp,
    async () =>
      Boolean(
        await cdp.eval(`
          (() => {
            const panel = document.getElementById('source-coverage-panel');
            const cards = panel ? panel.querySelectorAll('.source-coverage-card').length : 0;
            const restoreBtns = panel ? panel.querySelectorAll('.source-coverage-restore-btn').length : 0;
            return cards === ${beforeMarkCount - 1} && restoreBtns >= 1;
          })()
        `),
      ),
    `Mark intentional suppression (${vp.name} ${theme})`,
    10_000,
  );

  // Verify persisted in GET /api/suppressions
  const supRes = await fetch(`${uiUrl}api/suppressions?doc=${encodeURIComponent(reportName)}`);
  const supJson = supRes.status === 200 ? await supRes.json() : { pairs: [] };
  const persistedSourceCoverageSuppression =
    Array.isArray(supJson.pairs)
    && supJson.pairs.some(
      (/** @type {any} */ pair) =>
        Array.isArray(pair) && pair.some((/** @type {unknown} */ x) => typeof x === 'string' && x.startsWith('source_coverage:')),
    );

  // Restore so subsequent viewport/theme cases start cleanly
  await cdp.eval(`document.querySelector('#source-coverage-panel .source-coverage-restore-btn')?.click()`);
  await waitFor(
    cdp,
    async () =>
      Boolean(
        await cdp.eval(`
          (() => {
            const panel = document.getElementById('source-coverage-panel');
            const cards = panel ? panel.querySelectorAll('.source-coverage-card').length : 0;
            return cards === ${beforeMarkCount};
          })()
        `),
      ),
    `Restore intentional suppression (${vp.name} ${theme})`,
    10_000,
  );

  const expectedOptionalSidecar404 = (/** @type {string} */ error) =>
    new RegExp(
      `^log: Failed to load resource: the server responded with a status of 404 .*/api/(moves|support|corrections|register|sections|placement|order)/${reportName.replace(/\./g, '\\.')}$`,
    ).test(error);
  const rawCaseErrors = errors.slice(errStart);
  const caseErrors = rawCaseErrors.filter((e) => !expectedOptionalSidecar404(e));
  if (caseErrors.length > 0) {
    console.error(`  [${vp.name} ${theme}] console/page errors:`, caseErrors);
  }

  const maxOverflowPx = Math.max(initialCheck.overflowPx, exportCheck.overflowPx);
  const totalInlineStyles = initialCheck.inlineStyles + exportCheck.inlineStyles;
  const ok =
    caseErrors.length === 0
    && maxOverflowPx === 0
    && totalInlineStyles === 0
    && i8D197Hits === 0
    && initialCheck.cards >= 2
    && initialCheck.mismatches >= 1
    && initialCheck.has185And312
    && persistedSourceCoverageSuppression
    && exportCheck.schema === 'stw.signal/v2'
    && exportCheck.hasEpistemicNotice
    && exportCheck.groundingCount >= 1;

  return {
    viewport: vp.name,
    width: vp.width,
    height: vp.height,
    theme,
    ok,
    console_page_errors: caseErrors.length,
    horizontal_overflow_px: maxOverflowPx,
    i3_inline_style_violations: totalInlineStyles,
    i8_d197_hits: i8D197Hits,
    source_coverage_cards: initialCheck.cards,
    sp04_numeric_mismatches: initialCheck.mismatches,
    sp04_values_rendered: initialCheck.has185And312,
    mark_intentional_persisted: persistedSourceCoverageSuppression,
    export_context_schema: exportCheck.schema,
    export_context_grounding_count: exportCheck.groundingCount,
  };
}

async function main() {
  const profile = argValue('--profile') ?? 'gpu';
  const pythonBin = argValue('--python') ?? 'python3';
  const hfModelDir = argValue('--hf-model-dir') ?? DEFAULT_HF_MODEL_DIR;
  const outPath = resolve(argValue('--out') ?? DEFAULT_OUT);
  const gqLeaseId = argValue('--gq-lease-id') ?? process.env.GQ_LEASE_ID ?? 'unspecified';

  const chromeBin = findChrome();
  if (!chromeBin) {
    throw new Error('Headless Chromium binary not found');
  }

  const workRoot = mkdtempSync(join(tmpdir(), 'd211-m2-browser-e2e-'));
  const reportPath = join(workRoot, 'synthetic-source-coverage-report.md');
  const sourcesPath = join(workRoot, 'synthetic-sources.md');
  const stateDir = join(workRoot, 'state');
  writeFileSync(reportPath, buildSyntheticDoc(), 'utf8');
  writeFileSync(sourcesPath, buildSyntheticSources(), 'utf8');

  let launcherChild = null;
  let launcherReady = null;
  const startedAt = new Date().toISOString();
  const t0 = Date.now();

  try {
    const started = await startWorkbenchLauncher({
      pythonBin,
      profile,
      hfModelDir,
      reportPath,
      sourcesPath,
      stateDir,
    });
    launcherChild = started.child;
    launcherReady = started.ready;

    const { cdp, errors } = await connect(chromeBin, 'd211-m2-chrome-');
    const cases = [];
    for (const vp of VIEWPORTS) {
      for (const theme of THEMES) {
        const c = await runCase(cdp, errors, launcherReady.ui_url, basename(reportPath), vp, theme);
        cases.push(c);
        console.log(
          `[${c.ok ? 'PASS' : 'FAIL'}] ${c.viewport} (${c.width}x${c.height}) ${c.theme}: `
          + `errors=${c.console_page_errors} overflow=${c.horizontal_overflow_px}px `
          + `cards=${c.source_coverage_cards} sp04=${c.sp04_numeric_mismatches} `
          + `mark_persisted=${c.mark_intentional_persisted} export=${c.export_context_schema} `
          + `i3=${c.i3_inline_style_violations} i8_d197=${c.i8_d197_hits}`,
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
      schema_version: 'd211-m2-source-coverage-browser-v1',
      timestamp_utc: startedAt,
      elapsed_ms: Date.now() - t0,
      gq_lease_id: gqLeaseId,
      profile,
      preset: 'stage1-live',
      sources_attached: true,
      basis: 'synthetic_public_source_coverage_browser_e2e_provisional',
      expert_count: 0,
      cost_usd: 0.0,
      offline_i9: true,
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
