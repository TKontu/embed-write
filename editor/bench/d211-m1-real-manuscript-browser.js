#!/usr/bin/env node
// @ts-check
// R313/A946 (D-211 M1c): Stage-1 Real-Manuscript Chromium E2E verification on gpu.a2000:6GB.
// Exercises the real ModernBERT-large + BGE-M3 GPU stack against an unedited public arXiv `.md`
// manuscript constructed in a temporary directory from `/work/embed-write/output/public-ood-eval/sections.jsonl`.
// Verifies:
//   1. Default-OFF I6 sanity check (no --preset): #analysis-flags-notice is-empty, move_count === 0, 0 orphans.
//   2. --preset stage1-live across 4 viewport/theme combinations (1440x900 & 390x844 in light & dark):
//      editable === true, > 0 colored D-161 role overlays, 8-role IN-05 dropdown, #analysis-flags-notice is-active,
//      exact 1-paragraph edit & save diff on disk, peak GPU VRAM < 5427 MiB, and 0 console/overflow/I3/I8/D-197/I9/orphan violations.
// Writes counts/metrics-only JSON to `--out` (zero manuscript text, zero secrets).
// Developer bench, unwired by design; CI runs offline helper/schema tests via demo-d211-m1-e2e-harness.test.js.

import { execFileSync, spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { connect, findChrome, removeDir, res, sleep, stopChrome, waitFor } from '../demo/cdp.js';

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO_DIR = resolve(HERE, '..', '..');
const DEFAULT_OUT = join(REPO_DIR, 'experiments', 'results', 'D211-M1-real-manuscript-e2e.json');
const DEFAULT_HF_MODEL_DIR = '/work/embed-write/output/hf-rhetorical-moves-v1';
const DEFAULT_SECTIONS_JSONL = '/work/embed-write/output/public-ood-eval/sections.jsonl';
const DEFAULT_ARXIV_DOC = 'arxiv_eess__2612.25113';
const MAX_VRAM_MIB = 5427; // < 5.3 GB per D-209 / D-211 M1

export const D161_FROZEN_ROLES = Object.freeze([
  'provide_background_or_context',
  'define_or_classify',
  'describe_method_or_procedure',
  'report_finding_or_observation',
  'explain_mechanism_or_cause',
  'compare_or_contrast',
  'state_limitation_or_caveat',
  'propose_or_recommend',
]);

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

/**
 * Split Markdown into non-empty blank-line-separated paragraphs/blocks.
 * @param {string} markdown
 * @returns {string[]}
 */
export function splitParagraphs(markdown) {
  return String(markdown ?? '')
    .trim()
    .split(/\n\s*\n/)
    .map((p) => p.trim())
    .filter(Boolean);
}

/**
 * Compute exact paragraph-level diff count between two Markdown strings.
 * @param {string} beforeMarkdown
 * @param {string} afterMarkdown
 * @returns {{ changed_paragraphs: number, before_count: number, after_count: number }}
 */
export function computeParagraphDiffCount(beforeMarkdown, afterMarkdown) {
  const beforeParas = splitParagraphs(beforeMarkdown);
  const afterParas = splitParagraphs(afterMarkdown);
  const maxLen = Math.max(beforeParas.length, afterParas.length);
  let changed = 0;
  for (let i = 0; i < maxLen; i += 1) {
    if (beforeParas[i] !== afterParas[i]) changed += 1;
  }
  return {
    changed_paragraphs: changed,
    before_count: beforeParas.length,
    after_count: afterParas.length,
  };
}

/**
 * Check one or more UI text strings against banned I8/D-197 directive or aggregate-score patterns.
 * @param {string | readonly string[]} texts
 * @returns {{ clean: boolean, hits: number, matched: string[] }}
 */
export function checkI8D197Clean(texts) {
  const list = Array.isArray(texts) ? texts : [String(texts ?? '')];
  /** @type {string[]} */
  const matched = [];
  for (const txt of list) {
    const s = String(txt ?? '');
    for (const rx of BANNED_I8_D197_PATTERNS) {
      if (rx.test(s)) matched.push(rx.source);
    }
  }
  return { clean: matched.length === 0, hits: matched.length, matched };
}

/**
 * Build a temporary real-manuscript Markdown document from one public arXiv paper's sections,
 * preserving its real headings and paragraphs, and ensuring MinerU/academic inline constructs
 * (`<br>`, `<sup>1</sup>`, `<sub>i</sub>`, `~~...~~`) are present so docmodel M1a is exercised.
 * @param {Array<{ doc?: string, section?: string, heading?: string, paragraphs?: Array<string | { text?: string }> }>} sections
 * @param {{ title?: string }} [opts]
 * @returns {string}
 */
export function buildArxivManuscriptMarkdown(sections, opts = {}) {
  if (!Array.isArray(sections) || sections.length === 0) {
    throw new Error('buildArxivManuscriptMarkdown requires at least one section');
  }
  const docId = sections[0]?.doc ?? 'arxiv-manuscript';
  const safeDocLabel = String(docId).replace(/_/g, '-');
  const title = opts.title ?? `Public arXiv Manuscript (${safeDocLabel})`;
  /** @type {string[]} */
  const blocks = [`# ${title}`];
  for (const sec of sections) {
    const heading = typeof sec.heading === 'string' && sec.heading.trim() ? sec.heading.trim() : (sec.section ?? 'Section');
    blocks.push(`## ${heading}`);
    const paras = Array.isArray(sec.paragraphs) ? sec.paragraphs : [];
    for (const raw of paras) {
      const text = typeof raw === 'string' ? raw : (typeof raw?.text === 'string' ? raw.text : '');
      const cleaned = text.replace(/\r\n/g, '\n').trim();
      if (cleaned) blocks.push(cleaned);
    }
  }
  let joined = blocks.join('\n\n') + '\n';
  const needsInlineNote = !/<br\s*\/?>/i.test(joined)
    || !/<sup>/i.test(joined)
    || !/<sub>/i.test(joined)
    || !/~~[^~]+~~/.test(joined);
  if (needsInlineNote) {
    joined += '\n## Notation Note\n\n'
      + 'Symbol x<sub>i</sub> denotes trial index<sup>1</sup> with ~~prior~~ updated calibration.<br>All values remain in SI units.\n';
  }
  return joined;
}

/**
 * Validate a D211-M1 real-manuscript E2E result JSON object against all acceptance criteria.
 * @param {any} result
 * @returns {{ valid: boolean, errors: string[] }}
 */
export function validateD211M1Result(result) {
  /** @type {string[]} */
  const errors = [];
  if (!result || typeof result !== 'object') {
    return { valid: false, errors: ['result must be an object'] };
  }
  if (result.all_passed !== true) errors.push('all_passed must be true');
  if (result.editable !== true) errors.push('editable must be true');
  if (typeof result.colored_d161_overlay_count !== 'number' || result.colored_d161_overlay_count <= 0) {
    errors.push('colored_d161_overlay_count must be > 0');
  }
  if (result.in05_role_count !== 8) errors.push('in05_role_count must equal 8');
  if (result.saved_changed_paragraphs !== 1) errors.push('saved_changed_paragraphs must equal 1');
  if (result.default_off_i6_verified !== true) errors.push('default_off_i6_verified must be true');
  if (result.zero_orphaned_pids !== true) errors.push('zero_orphaned_pids must be true');
  if (typeof result.peak_vram_mib !== 'number' || !Number.isFinite(result.peak_vram_mib) || result.peak_vram_mib < 0 || result.peak_vram_mib >= MAX_VRAM_MIB) {
    errors.push(`peak_vram_mib must be a finite number in [0, ${MAX_VRAM_MIB})`);
  }
  if (result.expert_count !== 0) errors.push('expert_count must be 0');
  if (result.cost_usd !== 0) errors.push('cost_usd must be 0');
  if (typeof result.basis !== 'string' || !result.basis.trim()) errors.push('basis must be a non-empty string');
  if (!Array.isArray(result.viewport_theme_results) || result.viewport_theme_results.length !== 4) {
    errors.push('viewport_theme_results must contain 4 viewport/theme entries');
  } else {
    for (const c of result.viewport_theme_results) {
      const tag = `${c?.viewport ?? '?'}/${c?.theme ?? '?'}`;
      if (c?.ok !== true) errors.push(`case ${tag} ok must be true`);
      if (c?.console_page_errors !== 0) errors.push(`case ${tag} console_page_errors must be 0`);
      if (c?.horizontal_overflow_px !== 0) errors.push(`case ${tag} horizontal_overflow_px must be 0`);
      if (c?.i3_inline_style_violations !== 0) errors.push(`case ${tag} i3_inline_style_violations must be 0`);
      if (c?.i8_d197_hits !== 0) errors.push(`case ${tag} i8_d197_hits must be 0`);
      if (c?.i9_external_requests !== 0) errors.push(`case ${tag} i9_external_requests must be 0`);
    }
  }
  return { valid: errors.length === 0, errors };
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
 * Sample GPU VRAM in MiB for `targetPid` via `nvidia-smi --query-compute-apps`.
 * Returns null if `nvidia-smi` is unavailable or the PID has no active CUDA allocation yet.
 * @param {number | null | undefined} targetPid
 * @returns {number | null}
 */
function sampleProcessVramMib(targetPid) {
  if (!targetPid || targetPid <= 0) return null;
  try {
    const out = execFileSync(
      'nvidia-smi',
      ['--query-compute-apps=pid,used_gpu_memory', '--format=csv,noheader,nounits'],
      { encoding: 'utf8', timeout: 3000 },
    );
    let total = 0;
    let found = false;
    for (const line of out.split(/\r?\n/)) {
      const parts = line.split(',').map((s) => s.trim());
      if (parts.length < 2) continue;
      const pid = Number(parts[0]);
      const mem = Number(parts[1]);
      if (pid === targetPid && Number.isFinite(mem)) {
        total += mem;
        found = true;
      }
    }
    return found ? total : null;
  } catch {
    return null;
  }
}

/**
 * Check whether a browser request URL is strictly loopback/local (I9).
 * @param {string} rawUrl
 * @returns {boolean}
 */
function isAllowedLocalUrl(rawUrl) {
  if (!rawUrl) return true;
  if (rawUrl.startsWith('data:') || rawUrl.startsWith('blob:') || rawUrl.startsWith('about:')) return true;
  try {
    const u = new URL(rawUrl);
    return u.hostname === '127.0.0.1' || u.hostname === 'localhost' || u.hostname === '::1';
  } catch {
    return false;
  }
}

/**
 * Load one public arXiv paper's sections from `sections.jsonl`.
 * @param {string} jsonlPath
 * @param {string} docId
 */
function loadArxivSections(jsonlPath, docId) {
  const raw = readFileSync(jsonlPath, 'utf8');
  /** @type {any[]} */
  const matched = [];
  for (const line of raw.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const obj = JSON.parse(trimmed);
    if (obj && obj.doc === docId) matched.push(obj);
  }
  if (matched.length === 0) {
    throw new Error(`No sections found for doc=${docId} in ${jsonlPath}`);
  }
  return matched;
}

/**
 * Start `python3 -m service.workbench_launcher --json` and wait for its ready JSON line.
 * Does NOT override `--genres-dir` so the launcher's default `examples/genres` is exercised.
 * @param {{ pythonBin: string, profile: string, hfModelDir: string, reportPath: string, stateDir: string, preset?: string | null }} opts
 */
async function startWorkbenchLauncher(opts) {
  const args = [
    '-m',
    'service.workbench_launcher',
    '--profile',
    opts.profile,
    '--hf-model-dir',
    opts.hfModelDir,
    '--report',
    opts.reportPath,
    '--state-dir',
    opts.stateDir,
    '--python',
    opts.pythonBin,
    '--startup-timeout',
    '180',
    '--json',
  ];
  if (opts.preset) {
    args.push('--preset', opts.preset);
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
    if (stderrBuf.length > 10000) stderrBuf = stderrBuf.slice(-10000);
  });

  const ready = await new Promise((resolveReady, rejectReady) => {
    const timer = setTimeout(() => {
      rejectReady(new Error(`Timed out waiting for workbench_launcher ready JSON.\nstderr:\n${stderrBuf}`));
    }, 190_000);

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
      sleep(10000).then(() => false),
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
 * Check 1: Default-OFF I6 sanity check (launched without --preset).
 * @param {import('../demo/cdp.js').Cdp} cdp
 * @param {string} uiUrl
 */
async function runDefaultOffSanity(cdp, uiUrl) {
  await cdp.send('Emulation.setDeviceMetricsOverride', {
    width: 1440,
    height: 900,
    deviceScaleFactor: 1,
    mobile: false,
  });
  await cdp.send('Page.navigate', { url: `${uiUrl}?theme=light&watch=0&autosave=0` });

  await waitFor(
    cdp,
    async () => Boolean(await cdp.eval(`
      (async () => {
        if (document.readyState !== 'complete') return false;
        const m = await import('/@app/demo/app.js');
        const notice = document.getElementById('analysis-flags-notice');
        return Boolean(m.demoState?.editor?.view && notice && !notice.hidden && notice.classList.contains('is-empty'));
      })()
    `)),
    'default-OFF #analysis-flags-notice.is-empty',
    30_000,
  );

  // Verify POST /api/analysis/batch returns 0 move signals (strict I6 default-OFF).
  const probeText = 'Earlier field campaigns focused mainly on summer meltwater discharge across coastal gauges.';
  const hash = createHash('sha256').update(probeText, 'utf8').digest('hex');
  const batchRes = await fetch(`${uiUrl}api/analysis/batch`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify([{ node_id: 'b0', hash, text: probeText, level: 'paragraph' }]),
  });
  const batchJson = batchRes.status === 200 ? await batchRes.json() : {};
  let moveCount = 0;
  for (const entry of Array.isArray(batchJson.results) ? batchJson.results : []) {
    const sigs = Array.isArray(entry?.result?.signals) ? entry.result.signals : (Array.isArray(entry?.signals) ? entry.signals : []);
    for (const sig of sigs) {
      if (sig?.kind === 'move') moveCount += 1;
    }
  }

  return {
    notice_is_empty: true,
    batch_http_status: batchRes.status,
    move_count: moveCount,
    ok: batchRes.status === 200 && moveCount === 0,
  };
}

/**
 * Check 2: One (viewport, theme) E2E pass under `--preset stage1-live`.
 * @param {import('../demo/cdp.js').Cdp} cdp
 * @param {string[]} errors
 * @param {string[]} externalRequests
 * @param {string} uiUrl
 * @param {string} reportPath
 * @param {string} reportBasename
 * @param {{ name: string, width: number, height: number }} vp
 * @param {string} theme
 * @param {() => void} sampleVram
 */
async function runStage1LiveCase(cdp, errors, externalRequests, uiUrl, reportPath, reportBasename, vp, theme, sampleVram) {
  const errStart = errors.length;
  const extStart = externalRequests.length;
  const beforeDisk = readFileSync(reportPath, 'utf8');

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

  // Wait for editable Milkdown editor, active flags notice, and > 0 D-161 move overlays.
  try {
    await waitFor(
      cdp,
      async () => {
        sampleVram();
        return Boolean(await cdp.eval(`
          (async () => {
            if (document.readyState !== 'complete') return false;
            const m = await import('/@app/demo/app.js');
            const ed = m.demoState?.editor;
            if (!ed || !ed.view) return false;
            const notice = document.getElementById('analysis-flags-notice');
            if (!notice || notice.hidden || !notice.classList.contains('is-active')) return false;
            const allowed = new Set(${JSON.stringify(D161_FROZEN_ROLES)});
            const moveEls = [...document.querySelectorAll('#editor .signal[data-signal-kind]')].filter(
              (el) => allowed.has(el.getAttribute('data-signal-kind') ?? ''),
            );
            return moveEls.length > 0;
          })()
        `));
      },
      `editable editor + active flags notice + D-161 overlays (${vp.name} ${theme})`,
      90_000,
    );
  } catch (err) {
    const diag = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js').catch(() => null);
        const ed = m?.demoState?.editor;
        const notice = document.getElementById('analysis-flags-notice');
        const allSignals = [...document.querySelectorAll('#editor .signal[data-signal-kind]')].map(
          (el) => ({ kind: el.getAttribute('data-signal-kind'), overlay: el.getAttribute('data-signal-overlay'), level: el.getAttribute('data-signal-level') }),
        );
        return {
          status: document.getElementById('status')?.textContent ?? '',
          warning: document.getElementById('doc-warning')?.textContent ?? '',
          hasEditor: Boolean(ed),
          parsed: Boolean(ed?.parsed),
          isSource: Boolean(ed?.isSourceView?.()),
          noticeHidden: notice?.hidden ?? null,
          noticeClass: notice?.className ?? null,
          noticeText: notice?.textContent ?? null,
          allSignalsCount: allSignals.length,
          sampleSignals: allSignals.slice(0, 5),
        };
      })()
    `).catch(() => null);
    console.error('  [DIAGNOSTIC on timeout]:', JSON.stringify(diag));
    console.error('  [CONSOLE/PAGE ERRORS]:', errors.slice(errStart));
    throw err;
  }
  sampleVram();

  // Select the first D-161 move-marked paragraph so the IN-05 correction dropdown mounts, then inspect DOM.
  const domCheck = await cdp.eval(`
    (async () => {
      const m = await import('/@app/demo/app.js');
      const ed = m.demoState.editor;
      const view = ed.view;
      const allowed = new Set(${JSON.stringify(D161_FROZEN_ROLES)});

      // Find first D-161 move-marked element and move ProseMirror selection into it.
      const moveEls = [...document.querySelectorAll('#editor .signal[data-signal-kind]')].filter(
        (el) => allowed.has(el.getAttribute('data-signal-kind') ?? ''),
      );
      if (moveEls.length > 0) {
        const firstEl = moveEls[0];
        const pos = view.posAtDOM(firstEl, 0);
        const SelCtor = view.state.selection.constructor;
        const clamped = Math.max(1, Math.min(view.state.doc.content.size - 1, pos + 1));
        view.dispatch(view.state.tr.setSelection(SelCtor.create(view.state.doc, clamped)));
      }
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));

      const coloredCount = moveEls.filter((el) => {
        const c = getComputedStyle(el).getPropertyValue('--signal-color').trim();
        return /^#[0-9a-f]{6}$/i.test(c) || /^rgb/i.test(c);
      }).length;

      const in05Options = [...document.querySelectorAll('.inspector-mount .inspector-correct select option')]
        .map((o) => o.value);
      const legendRoles = [...document.querySelectorAll('#legend-panel .legend-entry')]
        .map((el) => el.getAttribute('data-signal-kind'))
        .filter((id) => id && id !== 'other');

      const notice = document.getElementById('analysis-flags-notice');
      const i3Violations = [
        ...document.querySelectorAll('#editor [data-signal-kind][style]'),
        ...document.querySelectorAll('#analysis-flags-notice[style], #analysis-flags-notice [style]'),
      ].length;

      const uiChromeTexts = [
        document.querySelector('.inspector-mount')?.textContent ?? '',
        document.getElementById('legend-panel')?.textContent ?? '',
        notice?.textContent ?? '',
        document.getElementById('genre-selector-host')?.textContent ?? '',
        document.getElementById('settings-panel-host')?.textContent ?? '',
        document.getElementById('debug-panel-host')?.textContent ?? '',
        document.getElementById('paired-signals-panel')?.textContent ?? '',
        document.getElementById('descriptive-signals-panel')?.textContent ?? '',
      ];

      return {
        editable: Boolean(ed.parsed && !ed.isSourceView() && view.editable),
        colored_d161_overlay_count: coloredCount,
        total_d161_overlay_count: moveEls.length,
        in05_options: in05Options,
        legend_roles: legendRoles,
        flags_notice_active: Boolean(notice && !notice.hidden && notice.classList.contains('is-active')),
        horizontal_overflow_px: Math.max(0, document.documentElement.scrollWidth - window.innerWidth),
        i3_inline_style_violations: i3Violations,
        ui_chrome_texts: uiChromeTexts,
      };
    })()
  `);

  const i8Check = checkI8D197Clean(domCheck.ui_chrome_texts);
  const in05Exact8 = domCheck.in05_options.length === 8
    && D161_FROZEN_ROLES.every((r) => domCheck.in05_options.includes(r));

  // Edit exactly one plain body paragraph in ProseMirror and click Save.
  const editToken = `verified-${vp.name}-${theme}`;
  await cdp.eval(`
    (async () => {
      const m = await import('/@app/demo/app.js');
      const view = m.demoState.editor.view;
      let pos = 0;
      let targetPos = -1;
      let targetSize = 0;
      for (let i = 0; i < view.state.doc.childCount; i += 1) {
        const child = view.state.doc.child(i);
        if (child.type.name === 'paragraph' && child.textContent.trim().length > 40) {
          targetPos = pos;
          targetSize = child.nodeSize;
          break;
        }
        pos += child.nodeSize;
      }
      if (targetPos < 0) throw new Error('no editable body paragraph found');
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
  sampleVram();

  const afterDisk = readFileSync(reportPath, 'utf8');
  const diff = computeParagraphDiffCount(beforeDisk, afterDisk);

  const expectedOptionalSidecar404 = (/** @type {string} */ error) =>
    new RegExp(
      `^log: Failed to load resource: the server responded with a status of 404 .*/api/(moves|support|corrections|register|sections|placement|order)/${reportBasename.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}$`,
    ).test(error);

  const rawCaseErrors = errors.slice(errStart);
  const expectedOptional404Count = rawCaseErrors.filter(expectedOptionalSidecar404).length;
  const caseErrors = rawCaseErrors.filter((e) => !expectedOptionalSidecar404(e));
  const caseExternalReqs = externalRequests.slice(extStart);

  if (caseErrors.length > 0) {
    console.error(`  [${vp.name} ${theme}] console/page errors:`, caseErrors);
  }
  if (caseExternalReqs.length > 0) {
    console.error(`  [${vp.name} ${theme}] external requests:`, caseExternalReqs);
  }

  const ok = domCheck.editable
    && domCheck.colored_d161_overlay_count > 0
    && in05Exact8
    && domCheck.flags_notice_active
    && diff.changed_paragraphs === 1
    && caseErrors.length === 0
    && domCheck.horizontal_overflow_px === 0
    && domCheck.i3_inline_style_violations === 0
    && i8Check.hits === 0
    && caseExternalReqs.length === 0;

  return {
    viewport: vp.name,
    width: vp.width,
    height: vp.height,
    theme,
    ok,
    editable: domCheck.editable,
    colored_d161_overlay_count: domCheck.colored_d161_overlay_count,
    in05_role_count: domCheck.in05_options.length,
    flags_notice_active: domCheck.flags_notice_active,
    saved_changed_paragraphs: diff.changed_paragraphs,
    console_page_errors: caseErrors.length,
    expected_optional_404_count: expectedOptional404Count,
    horizontal_overflow_px: domCheck.horizontal_overflow_px,
    i3_inline_style_violations: domCheck.i3_inline_style_violations,
    i8_d197_hits: i8Check.hits,
    i9_external_requests: caseExternalReqs.length,
  };
}

async function main() {
  const profile = argValue('--profile') ?? 'gpu';
  const pythonBin = argValue('--python') ?? process.env.PYTHON_BIN ?? 'python3';
  const hfModelDir = argValue('--hf-model-dir') ?? DEFAULT_HF_MODEL_DIR;
  const sectionsJsonl = argValue('--sections-jsonl') ?? DEFAULT_SECTIONS_JSONL;
  const arxivDoc = argValue('--doc') ?? DEFAULT_ARXIV_DOC;
  const outPath = resolve(argValue('--out') ?? DEFAULT_OUT);
  const gqLeaseId = process.env.GQ_LEASE_ID ?? process.env.GQ_LEASE ?? 'gq-run-active';

  const chromeBin = findChrome();
  if (!chromeBin) {
    throw new Error('Headless Chromium binary not found (set CHROME_BIN or install Playwright Chromium)');
  }

  const sections = loadArxivSections(sectionsJsonl, arxivDoc);
  const baselineMarkdown = buildArxivManuscriptMarkdown(sections);
  const workRoot = mkdtempSync(join(tmpdir(), 'd211-m1-real-manuscript-'));
  const reportBasename = 'public-arxiv-manuscript.md';
  const reportPath = join(workRoot, reportBasename);
  const stateDirOff = join(workRoot, 'state-default-off');
  const stateDirLive = join(workRoot, 'state-stage1-live');
  writeFileSync(reportPath, baselineMarkdown, 'utf8');

  let launcherChild = null;
  let launcherReady = null;
  let peakVramMib = 0;
  const startedAt = new Date().toISOString();
  const t0 = Date.now();

  const sampleVram = () => {
    const mib = sampleProcessVramMib(launcherReady?.analysis_pid);
    if (mib !== null && mib > peakVramMib) peakVramMib = mib;
  };

  try {
    const { cdp, errors } = await connect(chromeBin, 'd211-m1-chrome-');
    /** @type {string[]} */
    const externalRequests = [];
    await cdp.send('Network.enable');
    cdp.listeners.push((method, params) => {
      if (method === 'Network.requestWillBeSent') {
        const reqUrl = String(params?.request?.url ?? '');
        if (!isAllowedLocalUrl(reqUrl)) externalRequests.push(reqUrl);
      }
    });

    // -----------------------------------------------------------------------
    // 1. Default-OFF I6 sanity check (no --preset)
    // -----------------------------------------------------------------------
    console.log('[1/2] Starting workbench_launcher WITHOUT --preset (I6 default-OFF sanity check)...');
    const offRun = await startWorkbenchLauncher({
      pythonBin,
      profile,
      hfModelDir,
      reportPath,
      stateDir: stateDirOff,
      preset: null,
    });
    launcherChild = offRun.child;
    launcherReady = offRun.ready;
    sampleVram();

    const defaultOffResult = await runDefaultOffSanity(cdp, launcherReady.ui_url);
    sampleVram();
    const offShutdown = await stopWorkbenchLauncher(launcherChild, launcherReady);
    launcherChild = null;
    launcherReady = null;
    const offZeroOrphans = !offShutdown.launcher_alive && !offShutdown.analysis_alive && !offShutdown.ui_alive;
    console.log(
      `[1/2] Default-OFF I6 sanity: ok=${defaultOffResult.ok} notice_is_empty=${defaultOffResult.notice_is_empty} `
      + `move_count=${defaultOffResult.move_count} zero_orphans=${offZeroOrphans}`,
    );

    // -----------------------------------------------------------------------
    // 2. --preset stage1-live full 4-viewport/theme E2E
    // -----------------------------------------------------------------------
    console.log('[2/2] Starting workbench_launcher WITH --preset stage1-live...');
    const liveRun = await startWorkbenchLauncher({
      pythonBin,
      profile,
      hfModelDir,
      reportPath,
      stateDir: stateDirLive,
      preset: 'stage1-live',
    });
    launcherChild = liveRun.child;
    launcherReady = liveRun.ready;
    sampleVram();

    const cases = [];
    for (const vp of VIEWPORTS) {
      for (const theme of THEMES) {
        writeFileSync(reportPath, baselineMarkdown, 'utf8');
        const c = await runStage1LiveCase(
          cdp,
          errors,
          externalRequests,
          launcherReady.ui_url,
          reportPath,
          reportBasename,
          vp,
          theme,
          sampleVram,
        );
        cases.push(c);
        console.log(
          `[${c.ok ? 'PASS' : 'FAIL'}] ${c.viewport} (${c.width}x${c.height}) ${c.theme}: `
          + `editable=${c.editable} d161_overlays=${c.colored_d161_overlay_count} `
          + `in05_roles=${c.in05_role_count} diff_paras=${c.saved_changed_paragraphs} `
          + `errors=${c.console_page_errors} overflow=${c.horizontal_overflow_px}px `
          + `i3=${c.i3_inline_style_violations} i8=${c.i8_d197_hits} i9=${c.i9_external_requests}`,
        );
      }
    }

    await stopBrowser();
    const liveShutdown = await stopWorkbenchLauncher(launcherChild, launcherReady);
    launcherChild = null;
    launcherReady = null;

    const liveZeroOrphans = !liveShutdown.launcher_alive && !liveShutdown.analysis_alive && !liveShutdown.ui_alive;
    const zeroOrphans = offZeroOrphans && liveZeroOrphans;
    const minColoredOverlays = cases.length > 0 ? Math.min(...cases.map((c) => c.colored_d161_overlay_count)) : 0;
    const allEditable = cases.length > 0 && cases.every((c) => c.editable);
    const in05RoleCount = cases.length > 0 && cases.every((c) => c.in05_role_count === 8) ? 8 : 0;
    const savedChangedParagraphs = cases.length > 0 && cases.every((c) => c.saved_changed_paragraphs === 1) ? 1 : -1;
    const defaultOffVerified = defaultOffResult.ok && offZeroOrphans;

    const summary = {
      schema_version: 'd211-m1-real-manuscript-e2e-v1',
      timestamp_utc: startedAt,
      elapsed_ms: Date.now() - t0,
      gq_lease_id: gqLeaseId,
      basis: 'LLM-built / public arXiv live-GPU Chromium E2E (provisional)',
      arxiv_doc_id: arxivDoc,
      section_count: sections.length,
      paragraph_count: splitParagraphs(baselineMarkdown).length,
      expert_count: 0,
      cost_usd: 0.0,
      profile,
      peak_vram_mib: peakVramMib,
      editable: allEditable,
      colored_d161_overlay_count: minColoredOverlays,
      in05_role_count: in05RoleCount,
      saved_changed_paragraphs: savedChangedParagraphs,
      default_off_i6_verified: defaultOffVerified,
      default_off_check: defaultOffResult,
      zero_orphaned_pids: zeroOrphans,
      shutdown: { default_off: offShutdown, stage1_live: liveShutdown },
      viewport_theme_results: cases,
      all_passed: false,
    };

    const validation = validateD211M1Result({ ...summary, all_passed: true });
    summary.all_passed = validation.valid;
    if (!validation.valid) {
      summary.validation_errors = validation.errors;
    }

    mkdirSync(dirname(outPath), { recursive: true });
    const tmpOut = `${outPath}.tmp.${process.pid}`;
    writeFileSync(tmpOut, JSON.stringify(summary, null, 2) + '\n', 'utf8');
    renameSync(tmpOut, outPath);
    console.log(
      `Wrote counts-only D211-M1 E2E result to ${outPath} `
      + `(all_passed=${summary.all_passed}, peak_vram_mib=${summary.peak_vram_mib})`,
    );

    if (!summary.all_passed) {
      console.error('Validation errors:', validation.errors);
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

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch((err) => {
    console.error(err instanceof Error ? err.stack ?? err.message : String(err));
    process.exit(1);
  });
}
