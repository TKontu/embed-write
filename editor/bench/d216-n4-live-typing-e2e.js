#!/usr/bin/env node
// @ts-check
// R313/A956 D-216 Milestone N4: Live gpu.a2000:6GB 60-WPM keystroke replay E2E gate.
// Launches real `python3 -m service.workbench_launcher --profile gpu --preset stage1-live
// --report <synthetic_manuscript.md> --sources <synthetic_sources.json> --state-dir <tmp> --json`,
// polls GPU VRAM via `nvidia-smi` (< 5.3 GB per D-216/D-209), drives real Headless Chromium at
// 1440x900 and 390x844 in light and dark modes, replays realistic ~60-WPM typing with academic
// abbreviations (Fig. 1, et al., 0.95) and an incomplete mid-sentence fragment, verifies
// completed-sentence-only writing-mode invariants (0 mid-sentence fetches, 0 active-sentence DOM
// flips, <= 1 quiet paragraph guiding-note pill hidden while caret is inside paragraph), warm
// /v1/batch latency (p95 < 100 ms), Sources drawer, Export drawer (format_signals_for_llm_context),
// RD-03 "Mark intentional", calm embed-write-demo geometry (top bar <= 56 px, paper y <= 110 px,
// 0 px [Overlays | Clean] reflow), 0 raw floats (/\b0\.\d{3,}/), 0 <del> tags in peer-context
// popovers (D-213), 0 console/page errors, 0 external network requests (I9), and 0 surviving
// child PIDs on teardown.
// Writes counts-only JSON to `--out` (zero corpus text, zero secrets).
// Developer bench, unwired by design; CI has no browser or GPU.

import { execFileSync, spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, renameSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { performance } from 'node:perf_hooks';
import { connect, findChrome, press, removeDir, res, sleep, stopChrome, waitFor } from '../demo/cdp.js';

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO_DIR = resolve(HERE, '..', '..');
const DEFAULT_OUT = join(REPO_DIR, 'experiments', 'results', 'D216-N4-live-typing-e2e.json');

const VIEWPORTS = [
  { name: 'desktop', width: 1440, height: 900 },
  { name: 'mobile', width: 390, height: 844 },
];
const THEMES = ['light', 'dark'];

const VRAM_LIMIT_MB = 5300;
const WARM_BATCH_P95_LIMIT_MS = 100;
const TOP_BAR_HEIGHT_LIMIT_PX = 56;
const PAPER_TOP_LIMIT_PX = 110;
const TYPING_CHAR_INTERVAL_MS = 185; // ~60 WPM (~324 chars/min)

const RAW_FLOAT_RE = /\b0\.\d{3,}/;
const BANNED_SPAM_PATTERNS = [
  /\bUnlabeled passage\b/i,
  /\b0 synthetic samples\b/i,
];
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

function buildSyntheticManuscript() {
  return [
    '# Synthetic Thermal Calibration Study',
    '',
    '## Introduction',
    '',
    'Prior bench studies by Vance et al. demonstrated that ceramic manifold seals exhibit predictable hysteresis under cyclic loading (Fig. 1).',
    '',
    REPEATED_SENTENCE,
    '',
    '## Methods',
    '',
    'Optical interferometers recorded axial displacement at ten kilohertz without aliasing across the test fixture.',
    '',
    'The cooling manifold pressure drop measured 31.2 kPa during steady-state operation with correlation 0.95 across trials.',
    '',
    '## Results',
    '',
    REPEATED_SENTENCE,
    '',
    '## Discussion',
    '',
    'Post-run inspection confirmed zero delamination along the ceramic insulator seams.',
    '',
  ].join('\n');
}

function buildSyntheticSourcesJson() {
  return JSON.stringify(
    {
      facts: [
        {
          fact_id: 'src-interferometer-01',
          text: 'Optical interferometers recorded axial displacement at ten kilohertz without aliasing across the test fixture.',
          source_id: 'synthetic-bench-log.json',
          heading: 'Instrumentation',
        },
        {
          fact_id: 'src-manifold-pressure-02',
          text: 'The cooling manifold pressure drop measured 18.5 kPa during steady-state operation.',
          source_id: 'synthetic-bench-log.json',
          heading: 'Thermal Measurements',
        },
        {
          fact_id: 'src-helium-leak-03',
          text: 'Helium mass spectrometry verified vacuum chamber leak rates below one nanobar liter per second.',
          source_id: 'synthetic-bench-log.json',
          heading: 'Vacuum Verification',
        },
      ],
    },
    null,
    2,
  );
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

/** @param {string} text */
function sha256(text) {
  return createHash('sha256').update(text, 'utf8').digest('hex');
}

/** @param {number[]} values @param {number} p */
function percentile(values, p) {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return Number(sorted[idx].toFixed(2));
}

/** @param {string} url */
function isAllowedLocalUrl(url) {
  if (!url) return true;
  if (url.startsWith('about:') || url.startsWith('data:') || url.startsWith('blob:')) return true;
  try {
    const parsed = new URL(url);
    return (
      (parsed.protocol === 'http:' || parsed.protocol === 'https:' || parsed.protocol === 'ws:' || parsed.protocol === 'wss:')
      && (parsed.hostname === '127.0.0.1' || parsed.hostname === 'localhost')
    );
  } catch {
    return false;
  }
}

/**
 * Sample GPU VRAM via `nvidia-smi`, scoped to the live analysis PID(s) and `CUDA_VISIBLE_DEVICES`.
 * @param {number[]} trackedPids
 */
function sampleGpuVram(trackedPids) {
  const pidSet = new Set(trackedPids.filter((p) => Number.isInteger(p) && p > 0));
  let processVramMb = 0;
  let matchedGpuUuid = null;
  let gpuName = null;
  let deviceUsedMb = 0;
  let deviceTotalMb = 0;

  try {
    const appOut = execFileSync(
      'nvidia-smi',
      ['--query-compute-apps=pid,gpu_uuid,used_gpu_memory', '--format=csv,noheader,nounits'],
      { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'], timeout: 3000 },
    );
    for (const line of appOut.split(/\r?\n/)) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      const parts = trimmed.split(',').map((s) => s.trim());
      if (parts.length < 3) continue;
      const pid = Number(parts[0]);
      const uuid = parts[1];
      const mem = Number(parts[2]);
      if (pidSet.has(pid) && Number.isFinite(mem)) {
        processVramMb += mem;
        if (!matchedGpuUuid) matchedGpuUuid = uuid;
      }
    }
  } catch {
    // nvidia-smi unavailable or no active compute apps yet
  }

  try {
    const gpuOut = execFileSync(
      'nvidia-smi',
      ['--query-gpu=index,name,uuid,memory.used,memory.total', '--format=csv,noheader,nounits'],
      { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'], timeout: 3000 },
    );
    const cudaVisible = (process.env.CUDA_VISIBLE_DEVICES ?? '').trim();
    const visibleTokens = cudaVisible
      ? cudaVisible.split(',').map((s) => s.trim()).filter(Boolean)
      : [];
    const rows = gpuOut
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter(Boolean)
      .map((l) => {
        const parts = l.split(',').map((s) => s.trim());
        return {
          index: parts[0] ?? '',
          name: parts[1] ?? '',
          uuid: parts[2] ?? '',
          usedMb: Number(parts[3]),
          totalMb: Number(parts[4]),
        };
      });

    const chosen =
      (matchedGpuUuid ? rows.find((r) => r.uuid === matchedGpuUuid) : null)
      ?? (visibleTokens.length > 0
        ? rows.find((r) => visibleTokens.includes(r.index) || visibleTokens.includes(r.uuid))
        : null)
      ?? rows[0]
      ?? null;

    if (chosen) {
      gpuName = chosen.name;
      deviceUsedMb = Number.isFinite(chosen.usedMb) ? chosen.usedMb : 0;
      deviceTotalMb = Number.isFinite(chosen.totalMb) ? chosen.totalMb : 0;
    }
  } catch {
    // nvidia-smi unavailable
  }

  return {
    processVramMb,
    deviceUsedMb,
    deviceTotalMb,
    gpuName,
    matchedGpuUuid,
  };
}

/**
 * Start `python3 -m service.workbench_launcher --profile <profile> --preset stage1-live --sources ... --json`.
 * @param {{ pythonBin: string, profile: string, reportPath: string, sourcesPath: string, stateDir: string }} opts
 */
async function startWorkbenchLauncher(opts) {
  const args = [
    '-m',
    'service.workbench_launcher',
    '--profile',
    opts.profile,
    '--preset',
    'stage1-live',
    '--report',
    opts.reportPath,
    '--sources',
    opts.sourcesPath,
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
    if (stderrBuf.length > 10_000) stderrBuf = stderrBuf.slice(-10_000);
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
 * Type text character-by-character at realistic ~60-WPM cadence using CDP key events.
 * @param {import('../demo/cdp.js').Cdp} cdp
 * @param {string} text
 * @param {number} intervalMs
 */
async function typeAtCadence(cdp, text, intervalMs) {
  for (const ch of text) {
    await press(cdp, ch);
    await sleep(intervalMs);
  }
}

/**
 * Inspect visible UI hygiene (raw floats, banned spam strings, I8/D-197 hits, <del> in peer popovers).
 * @param {import('../demo/cdp.js').Cdp} cdp
 */
async function inspectVisibleHygiene(cdp) {
  const raw = await cdp.eval(`
    (() => {
      const bodyText = document.body?.innerText ?? '';
      const bar = document.getElementById('bar');
      const paper = document.querySelector('.paper-shell') ?? document.getElementById('editor');
      const barRect = bar?.getBoundingClientRect();
      const paperRect = paper?.getBoundingClientRect();
      const delInPopover = document.querySelectorAll('#para-note-popover del, .paired-signals-panel del, #drawer-issues del').length;
      const horizontalOverflowPx = Math.max(0, Math.round(document.documentElement.scrollWidth - window.innerWidth));
      return {
        bodyText,
        topBarHeightPx: barRect ? Math.round(barRect.height) : -1,
        paperTopPx: paperRect ? Math.round(paperRect.top) : -1,
        delInPopover,
        horizontalOverflowPx,
      };
    })()
  `);

  const rawFloatHits = RAW_FLOAT_RE.test(raw.bodyText) ? 1 : 0;
  let bannedSpamHits = 0;
  for (const rx of BANNED_SPAM_PATTERNS) {
    if (rx.test(raw.bodyText)) bannedSpamHits += 1;
  }
  let i8D197Hits = 0;
  for (const rx of BANNED_I8_D197_PATTERNS) {
    if (rx.test(raw.bodyText)) i8D197Hits += 1;
  }

  return {
    top_bar_height_px: raw.topBarHeightPx,
    paper_top_px: raw.paperTopPx,
    raw_float_hits: rawFloatHits,
    banned_spam_hits: bannedSpamHits,
    i8_d197_hits: i8D197Hits,
    del_tags_in_peer_popovers: raw.delInPopover,
    horizontal_overflow_px: raw.horizontalOverflowPx,
  };
}

/**
 * Check [Overlays | Clean] toggle causes 0 px paper reflow.
 * @param {import('../demo/cdp.js').Cdp} cdp
 */
async function measureOverlayToggleReflow(cdp) {
  return cdp.eval(`
    (async () => {
      const paper = document.querySelector('.paper-shell') ?? document.getElementById('editor');
      const cleanBtn = document.getElementById('clean-btn');
      const overlayBtn = document.getElementById('overlay-btn');
      if (!paper || !(cleanBtn instanceof HTMLButtonElement) || !(overlayBtn instanceof HTMLButtonElement)) {
        return { ok: false, maxReflowPx: -1 };
      }
      const rect = () => {
        const r = paper.getBoundingClientRect();
        return { top: r.top, left: r.left, width: r.width };
      };
      const raf2 = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      const before = rect();
      cleanBtn.click();
      await raf2();
      const cleanRect = rect();
      overlayBtn.click();
      await raf2();
      const after = rect();
      const deltas = [
        Math.abs(cleanRect.top - before.top),
        Math.abs(cleanRect.left - before.left),
        Math.abs(cleanRect.width - before.width),
        Math.abs(after.top - before.top),
        Math.abs(after.left - before.left),
        Math.abs(after.width - before.width),
      ];
      const maxReflowPx = Math.round(Math.max(...deltas));
      return { ok: maxReflowPx === 0, maxReflowPx };
    })()
  `);
}

/**
 * Run one (viewport, theme) calm shell & parity verification.
 * @param {import('../demo/cdp.js').Cdp} cdp
 * @param {string[]} errors
 * @param {{ externalUrls: string[], batchRequests: Array<{ url: string, ts: number }> }} netLog
 * @param {string} uiUrl
 * @param {{ name: string, width: number, height: number }} vp
 * @param {string} theme
 */
async function runParityCase(cdp, errors, netLog, uiUrl, vp, theme) {
  const errStart = errors.length;
  const extStart = netLog.externalUrls.length;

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

  // Wait for editor + initial live analysis signals + Sources button visible.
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
            const sourcesBtn = document.getElementById('sources-drawer-btn');
            const exportBtn = document.getElementById('export-context-btn');
            const pills = document.querySelectorAll('#margin-notes .para-note-pill');
            return Boolean(
              sourcesBtn && !sourcesBtn.hidden
              && exportBtn && !exportBtn.hidden
              && pills.length >= 1
            );
          })()
        `),
      ),
    `editor + live analysis + guiding-note pills (${vp.name} ${theme})`,
    45_000,
  );

  // Allow any final layout paint to settle.
  await sleep(250);

  const hygiene = await inspectVisibleHygiene(cdp);
  const toggleReflow = await measureOverlayToggleReflow(cdp);

  // Check max pills per paragraph (<= 1 per paragraph).
  const pillStats = await cdp.eval(`
    (() => {
      const pills = [...document.querySelectorAll('#margin-notes .para-note-pill')];
      const byNode = new Map();
      for (const p of pills) {
        const id = p.dataset.nodeId || '';
        byNode.set(id, (byNode.get(id) ?? 0) + 1);
      }
      let maxPerPara = 0;
      for (const count of byNode.values()) {
        if (count > maxPerPara) maxPerPara = count;
      }
      return { pillCount: pills.length, maxPerPara };
    })()
  `);

  const expectedOptionalSidecar404 = (/** @type {string} */ error) =>
    /^log: Failed to load resource: the server responded with a status of 404 .*\/api\/(moves|support|corrections|register|sections|placement|order)\//.test(
      error,
    );
  const rawCaseErrors = errors.slice(errStart);
  const caseErrors = rawCaseErrors.filter((e) => !expectedOptionalSidecar404(e));
  const caseExternalReqs = netLog.externalUrls.slice(extStart);

  if (caseErrors.length > 0) {
    console.error(`  [${vp.name} ${theme}] console/page errors:`, caseErrors);
  }
  if (caseExternalReqs.length > 0) {
    console.error(`  [${vp.name} ${theme}] external requests:`, caseExternalReqs);
  }

  const ok =
    caseErrors.length === 0
    && caseExternalReqs.length === 0
    && hygiene.top_bar_height_px > 0
    && hygiene.top_bar_height_px <= TOP_BAR_HEIGHT_LIMIT_PX
    && hygiene.paper_top_px >= 0
    && hygiene.paper_top_px <= PAPER_TOP_LIMIT_PX
    && toggleReflow.ok
    && hygiene.raw_float_hits === 0
    && hygiene.banned_spam_hits === 0
    && hygiene.i8_d197_hits === 0
    && hygiene.del_tags_in_peer_popovers === 0
    && pillStats.maxPerPara <= 1;

  return {
    viewport: vp.name,
    width: vp.width,
    height: vp.height,
    theme,
    ok,
    console_page_errors: caseErrors.length,
    external_network_requests: caseExternalReqs.length,
    top_bar_height_px: hygiene.top_bar_height_px,
    paper_top_px: hygiene.paper_top_px,
    overlay_toggle_reflow_px: toggleReflow.maxReflowPx,
    horizontal_overflow_px: hygiene.horizontal_overflow_px,
    raw_float_hits: hygiene.raw_float_hits,
    banned_spam_hits: hygiene.banned_spam_hits,
    i8_d197_hits: hygiene.i8_d197_hits,
    del_tags_in_peer_popovers: hygiene.del_tags_in_peer_popovers,
    margin_pill_count: pillStats.pillCount,
    max_pills_per_paragraph: pillStats.maxPerPara,
  };
}

/**
 * Run the desktop-light 60-WPM keystroke replay, caret-hides-pill invariant,
 * Sources drawer, Export drawer, and RD-03 "Mark intentional" check.
 * @param {import('../demo/cdp.js').Cdp} cdp
 * @param {string[]} errors
 * @param {{ externalUrls: string[], batchRequests: Array<{ url: string, ts: number }> }} netLog
 * @param {string} uiUrl
 */
async function runDesktopLiveTypingAndDrawers(cdp, errors, netLog, uiUrl) {
  const errStart = errors.length;
  const extStart = netLog.externalUrls.length;

  await cdp.send('Emulation.setDeviceMetricsOverride', {
    width: 1440,
    height: 900,
    deviceScaleFactor: 1,
    mobile: false,
  });
  await cdp.send('Emulation.setEmulatedMedia', {
    features: [{ name: 'prefers-color-scheme', value: 'light' }],
  });

  await cdp.send('Page.navigate', { url: `${uiUrl}?theme=light&watch=0&autosave=0&confirmPollMs=0` });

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
            const pills = document.querySelectorAll('#margin-notes .para-note-pill');
            const sourcesBtn = document.getElementById('sources-drawer-btn');
            return Boolean(pills.length >= 1 && sourcesBtn && !sourcesBtn.hidden);
          })()
        `),
      ),
    'desktop light ready for 60-WPM typing',
    45_000,
  );

  // Wait for any initial batch requests to finish completely.
  await sleep(600);

  // 1. Verify paragraph guiding-note pill hides while caret is inside that paragraph and reappears on exit.
  const pillHideCheck = await cdp.eval(`
    (async () => {
      const m = await import('/@app/demo/app.js');
      const view = m.demoState.editor.view;
      const firstPill = document.querySelector('#margin-notes .para-note-pill');
      if (!(firstPill instanceof HTMLElement)) return { ok: false, reason: 'no_pill' };
      const targetId = firstPill.dataset.nodeId;
      if (!targetId) return { ok: false, reason: 'no_node_id' };

      let targetInsidePos = -1;
      let otherParaPos = -1;
      view.state.doc.descendants((node, pos) => {
        if (node.isTextblock) {
          const id = typeof node.attrs?.id === 'string' ? node.attrs.id.trim() : '';
          if (id === targetId && targetInsidePos < 0) {
            targetInsidePos = pos + 1;
          } else if (node.type?.name === 'heading' && otherParaPos < 0) {
            otherParaPos = pos + 1;
          }
          return false;
        }
        return true;
      });
      if (targetInsidePos < 0 || otherParaPos < 0) {
        return { ok: false, reason: 'positions_not_found' };
      }

      const { TextSelection } = await import('@milkdown/prose/state');
      // Move caret into target paragraph -> pill for targetId must hide
      view.focus();
      view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, targetInsidePos)));
      await new Promise((r) => setTimeout(r, 100));
      const hiddenWhileInside = !document.querySelector('#margin-notes .para-note-pill[data-node-id="' + CSS.escape(targetId) + '"]');

      // Move caret out to heading -> pill for targetId must reappear
      view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, otherParaPos)));
      await new Promise((r) => setTimeout(r, 100));
      const visibleWhenOutside = Boolean(
        document.querySelector('#margin-notes .para-note-pill[data-node-id="' + CSS.escape(targetId) + '"]'),
      );
      return {
        ok: hiddenWhileInside && visibleWhenOutside,
        hiddenWhileInside,
        visibleWhenOutside,
      };
    })()
  `);

  // 2. Prepare for 60-WPM keystroke replay in the last paragraph (Discussion).
  // Move caret to end of the last paragraph and press Enter to start a fresh composing paragraph,
  // wait for any cursor-exit dwell to settle, then start counting fetches + active-sentence DOM flips.
  await cdp.eval(`
    (async () => {
      const m = await import('/@app/demo/app.js');
      const view = m.demoState.editor.view;
      const { TextSelection } = await import('@milkdown/prose/state');
      const endPos = Math.max(1, view.state.doc.content.size - 1);
      view.focus();
      view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, endPos)));
    })()
  `);
  await press(cdp, 'Enter');
  await sleep(700);

  // Record untouched SCORED overlays before typing and install a MutationObserver on the active paragraph.
  const preTypingState = await cdp.eval(`
    (() => {
      const sel = window.getSelection();
      let activeBlock = sel?.anchorNode instanceof Element
        ? sel.anchorNode.closest('p, h1, h2, h3, li')
        : sel?.anchorNode?.parentElement?.closest('p, h1, h2, h3, li');
      if (!activeBlock) {
        const paras = document.querySelectorAll('#editor .ProseMirror p');
        activeBlock = paras[paras.length - 1] ?? null;
      }
      const scoredBefore = document.querySelectorAll('#editor .ProseMirror [class*="move-"], #editor .ProseMirror [data-move], #editor .ProseMirror [class*="stw-"]').length;
      window.__d216DomFlips = 0;
      window.__d216FlipReasons = [];
      window.__d216ActiveBlock = activeBlock;
      if (window.__d216Observer) {
        window.__d216Observer.disconnect();
      }
      const overlayClassTokens = (clsStr) =>
        String(clsStr ?? '')
          .split(/\s+/)
          .filter((t) => /^(move-|stw-|sig-|signal-|overlay-|highlight|redundancy|mark-|weak|provisional|confirmed)/.test(t))
          .sort()
          .join(' ');
      if (activeBlock) {
        window.__d216Observer = new MutationObserver((mutations) => {
          for (const mut of mutations) {
            if (mut.type === 'attributes') {
              const attr = mut.attributeName ?? '';
              const target = mut.target instanceof HTMLElement ? mut.target : null;
              if (attr === 'class') {
                const prevOv = overlayClassTokens(mut.oldValue);
                const nextOv = overlayClassTokens(target?.className ?? '');
                if (prevOv !== nextOv) {
                  window.__d216DomFlips += 1;
                  window.__d216FlipReasons.push('attr:class:' + prevOv + '->' + nextOv);
                }
              } else if (attr === 'data-move' || attr === 'data-signal' || attr === 'data-state') {
                window.__d216DomFlips += 1;
                window.__d216FlipReasons.push('attr:' + attr);
              }
            } else if (mut.type === 'childList') {
              for (const node of [...mut.addedNodes, ...mut.removedNodes]) {
                if (!(node instanceof HTMLElement)) continue;
                const ov = overlayClassTokens(node.className);
                if (ov || node.dataset?.move || node.dataset?.signal) {
                  window.__d216DomFlips += 1;
                  window.__d216FlipReasons.push('child:' + node.tagName + ':' + ov);
                }
              }
            }
          }
        });
        window.__d216Observer.observe(activeBlock, {
          attributes: true,
          attributeOldValue: true,
          attributeFilter: ['class', 'data-move', 'data-signal', 'data-state'],
          childList: true,
          subtree: true,
        });
      }
      return {
        hasActiveBlock: Boolean(activeBlock),
        scoredBefore,
      };
    })()
  `);

  const batchCountBeforeMidSentence = netLog.batchRequests.length;

  // Type an incomplete sentence at ~60 WPM containing academic abbreviations (Fig. 1, et al., 0.95).
  const incompleteFragment =
    'According to Fig. 1 and Smith et al. the drift stayed below 0.95 mV during';
  const tTypeStart = performance.now();
  await typeAtCadence(cdp, incompleteFragment, TYPING_CHAR_INTERVAL_MS);
  const typingElapsedMs = Math.round(performance.now() - tTypeStart);

  // Wait > 350 ms (debounce window) while sentence is still incomplete.
  await sleep(550);

  const midSentenceFetches = netLog.batchRequests.length - batchCountBeforeMidSentence;
  const midSentenceDomState = await cdp.eval(`
    (() => {
      const flips = Number(window.__d216DomFlips ?? 0);
      if (window.__d216Observer) {
        window.__d216Observer.disconnect();
        window.__d216Observer = null;
      }
      return { activeSentenceDomFlips: flips };
    })()
  `);

  // Now complete the sentence with terminal punctuation + space and wait for the 350 ms debounce dispatch.
  const batchCountBeforeSeal = netLog.batchRequests.length;
  await typeAtCadence(cdp, ' cyclic testing. ', TYPING_CHAR_INTERVAL_MS);

  await waitFor(
    cdp,
    async () => netLog.batchRequests.length > batchCountBeforeSeal,
    'sealed sentence /api/analysis/batch dispatch after punctuation + space',
    10_000,
  );
  const sealedBatchDispatched = netLog.batchRequests.length - batchCountBeforeSeal;

  // Wait for the sealed batch response to apply and check untouched SCORED overlays remain intact.
  await sleep(600);
  const scoredAfterSeal = await cdp.eval(`
    document.querySelectorAll('#editor .ProseMirror [class*="move-"], #editor .ProseMirror [data-move], #editor .ProseMirror [class*="stw-"]').length
  `);

  // Move caret out of the new paragraph to top heading so all completed paragraphs can show notes.
  await cdp.eval(`
    (async () => {
      const m = await import('/@app/demo/app.js');
      const view = m.demoState.editor.view;
      const { TextSelection } = await import('@milkdown/prose/state');
      view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, 1)));
    })()
  `);
  await sleep(300);

  // 3. Open Sources drawer -> verify attached synthetic sources render with 0 raw floats.
  const sourcesCheck = await cdp.eval(`
    (async () => {
      const btn = document.getElementById('sources-drawer-btn');
      const drawer = document.getElementById('drawer-sources');
      const panel = document.getElementById('source-coverage-panel');
      if (!(btn instanceof HTMLButtonElement) || !drawer || !panel) {
        return { ok: false, renderedCount: 0, text: '' };
      }
      if (drawer.hidden) btn.click();
      await new Promise((r) => setTimeout(r, 150));
      const items = panel.querySelectorAll('li, article, tr, .source-item, .source-coverage-item, .source-fact');
      const text = drawer.innerText ?? '';
      const renderedCount = Math.max(items.length, text.trim().length > 20 ? 1 : 0);
      const closeBtn = drawer.querySelector('.popover-close');
      if (closeBtn instanceof HTMLElement) closeBtn.click();
      await new Promise((r) => requestAnimationFrame(r));
      return { ok: !drawer.hidden || renderedCount >= 1, renderedCount, text };
    })()
  `);
  const sourcesRawFloats = RAW_FLOAT_RE.test(sourcesCheck.text) ? 1 : 0;

  // 4. Open Export drawer -> verify POST /api/analysis/export-context returns valid format_signals_for_llm_context JSON
  //    with Copy + Download controls.
  await cdp.eval(`
    (() => {
      const btn = document.getElementById('export-context-btn');
      if (btn instanceof HTMLButtonElement) btn.click();
    })()
  `);

  await waitFor(
    cdp,
    async () =>
      Boolean(
        await cdp.eval(`
          (() => {
            const pre = document.querySelector('#export-context-panel .export-context-json');
            return Boolean(pre && (pre.textContent ?? '').trim().startsWith('{'));
          })()
        `),
      ),
    'Export drawer JSON from POST /api/analysis/export-context',
    15_000,
  );

  const exportCheck = await cdp.eval(`
    (() => {
      const pre = document.querySelector('#export-context-panel .export-context-json');
      const copyBtn = document.querySelector('#export-context-panel .export-context-copy-btn');
      const downloadBtn = document.querySelector('#export-context-panel .export-context-download-btn');
      const closeBtn = document.querySelector('#export-context-panel .export-context-close-btn');
      const rawJson = pre?.textContent ?? '';
      let validJson = false;
      let hasV2Envelope = false;
      let signalCount = 0;
      try {
        const parsed = JSON.parse(rawJson);
        validJson = Boolean(parsed && typeof parsed === 'object');
        hasV2Envelope = Boolean(
          validJson
          && parsed.schema === 'stw.signal/v2'
          && typeof parsed.epistemic_notice === 'string'
          && parsed.epistemic_notice.length > 0
          && Array.isArray(parsed.grounding_and_consistency)
          && Array.isArray(parsed.structural_awareness_only)
        );
        signalCount = hasV2Envelope
          ? parsed.grounding_and_consistency.length + parsed.structural_awareness_only.length
          : 0;
      } catch {
        validJson = false;
      }
      if (closeBtn instanceof HTMLElement) closeBtn.click();
      return {
        validJson,
        hasV2Envelope,
        signalCount,
        hasCopyControl: Boolean(copyBtn),
        hasDownloadControl: Boolean(downloadBtn),
      };
    })()
  `);

  // 5. Click a paragraph guiding-note pill -> check peer-context popover has 0 <del> tags & 0 raw floats ->
  //    click "Mark intentional" (RD-03) -> verify pill disappears with 0 px paper reflow.
  const rd03Check = await cdp.eval(`
    (async () => {
      const paper = document.querySelector('.paper-shell') ?? document.getElementById('editor');
      const pill = document.querySelector('#margin-notes .para-note-pill');
      if (!paper || !(pill instanceof HTMLButtonElement)) {
        return { ok: false, reason: 'no_pill', delCount: 0, popoverRawFloats: 0, reflowPx: -1 };
      }
      const targetId = pill.dataset.nodeId ?? '';
      const beforeCount = document.querySelectorAll('#margin-notes .para-note-pill').length;
      const beforeRect = paper.getBoundingClientRect();

      pill.click();
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      const pop = document.getElementById('para-note-popover');
      if (!pop || pop.hidden) {
        return { ok: false, reason: 'popover_did_not_open', delCount: 0, popoverRawFloats: 0, reflowPx: -1 };
      }
      const delCount = pop.querySelectorAll('del').length;
      const popText = pop.innerText ?? '';
      const btn = [...pop.querySelectorAll('button')].find(
        (b) => /mark intentional/i.test(b.textContent ?? ''),
      );
      if (!(btn instanceof HTMLButtonElement)) {
        return { ok: false, reason: 'mark_intentional_btn_missing', delCount, popText, reflowPx: -1 };
      }
      btn.click();
      await new Promise((r) => setTimeout(r, 250));
      const afterRect = paper.getBoundingClientRect();
      const afterCount = document.querySelectorAll('#margin-notes .para-note-pill').length;
      const stillHasTargetPill = Boolean(
        document.querySelector('#margin-notes .para-note-pill[data-node-id="' + CSS.escape(targetId) + '"]'),
      );
      const reflowPx = Math.round(
        Math.max(
          Math.abs(afterRect.top - beforeRect.top),
          Math.abs(afterRect.left - beforeRect.left),
          Math.abs(afterRect.width - beforeRect.width),
        ),
      );
      return {
        ok: (!stillHasTargetPill || afterCount < beforeCount) && delCount === 0 && reflowPx === 0,
        beforeCount,
        afterCount,
        stillHasTargetPill,
        delCount,
        popText,
        reflowPx,
      };
    })()
  `);
  const rd03RawFloats = RAW_FLOAT_RE.test(rd03Check.popText ?? '') ? 1 : 0;

  const expectedOptionalSidecar404 = (/** @type {string} */ error) =>
    /^log: Failed to load resource: the server responded with a status of 404 .*\/api\/(moves|support|corrections|register|sections|placement|order)\//.test(
      error,
    );
  const caseErrors = errors.slice(errStart).filter((e) => !expectedOptionalSidecar404(e));
  const caseExternalReqs = netLog.externalUrls.slice(extStart);

  const ok =
    caseErrors.length === 0
    && caseExternalReqs.length === 0
    && pillHideCheck.ok
    && preTypingState.hasActiveBlock
    && midSentenceFetches === 0
    && midSentenceDomState.activeSentenceDomFlips === 0
    && sealedBatchDispatched >= 1
    && scoredAfterSeal >= preTypingState.scoredBefore
    && sourcesCheck.renderedCount >= 1
    && sourcesRawFloats === 0
    && exportCheck.validJson
    && exportCheck.hasV2Envelope
    && exportCheck.hasCopyControl
    && exportCheck.hasDownloadControl
    && rd03Check.ok
    && rd03Check.delCount === 0
    && rd03RawFloats === 0;

  return {
    ok,
    console_page_errors: caseErrors.length,
    external_network_requests: caseExternalReqs.length,
    typing_chars: incompleteFragment.length,
    typing_cadence_ms_per_char: TYPING_CHAR_INTERVAL_MS,
    typing_elapsed_ms: typingElapsedMs,
    mid_sentence_fetches: midSentenceFetches,
    confirm_poll_disabled_for_fast_layer_test: true,
    active_sentence_dom_flips: midSentenceDomState.activeSentenceDomFlips,
    sealed_batch_dispatched: sealedBatchDispatched,
    untouched_scored_overlays_before: preTypingState.scoredBefore,
    untouched_scored_overlays_after: scoredAfterSeal,
    pill_hidden_while_caret_inside: Boolean(pillHideCheck.hiddenWhileInside),
    pill_visible_when_caret_outside: Boolean(pillHideCheck.visibleWhenOutside),
    sources_drawer_rendered_count: sourcesCheck.renderedCount,
    sources_drawer_raw_floats: sourcesRawFloats,
    export_drawer_valid_json: exportCheck.validJson,
    export_drawer_signal_count: exportCheck.signalCount,
    export_drawer_has_copy: exportCheck.hasCopyControl,
    export_drawer_has_download: exportCheck.hasDownloadControl,
    rd03_mark_intentional_ok: Boolean(rd03Check.ok),
    rd03_del_tags: rd03Check.delCount,
    rd03_popover_raw_floats: rd03RawFloats,
    rd03_reflow_px: rd03Check.reflowPx,
  };
}

/**
 * Measure warm `/v1/batch` latency (>= 15 warm dispatches) directly against the live GPU server,
 * clearly separating cold warmup from warm steady-state latency.
 * @param {string} analysisUrl
 */
async function measureWarmBatchLatency(analysisUrl) {
  const endpoint = `${analysisUrl.replace(/\/$/, '')}/v1/batch`;
  const baseSentences = [
    {
      node_id: 'sec-intro::s0',
      text: 'Prior bench studies by Vance et al. demonstrated that ceramic manifold seals exhibit predictable hysteresis under cyclic loading (Fig. 1).',
    },
    {
      node_id: 'sec-intro::s1',
      text: REPEATED_SENTENCE,
    },
    {
      node_id: 'sec-methods::s2',
      text: 'Optical interferometers recorded axial displacement at ten kilohertz without aliasing across the test fixture.',
    },
    {
      node_id: 'sec-methods::s3',
      text: 'The cooling manifold pressure drop measured 31.2 kPa during steady-state operation with correlation 0.95 across trials.',
    },
    {
      node_id: 'sec-results::s4',
      text: REPEATED_SENTENCE,
    },
  ];

  const makePayload = (/** @type {Array<{ node_id: string, text: string }>} */ list) =>
    JSON.stringify({
      items: list.map((s) => ({
        id: s.node_id,
        hash: sha256(s.text),
        text: s.text,
        level: 'sentence',
      })),
    });

  // Cold warmup calls (2 requests on the manuscript payload to populate model + embedding caches)
  const tCold0 = performance.now();
  const basePayload = makePayload(baseSentences);
  for (let w = 0; w < 2; w += 1) {
    const coldRes = await fetch(endpoint, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: basePayload,
    });
    if (coldRes.status !== 200) {
      throw new Error(`Warmup /v1/batch #${w + 1} failed with HTTP ${coldRes.status}`);
    }
    await coldRes.text();
  }
  const coldWarmupMs = Number((performance.now() - tCold0).toFixed(2));

  // 25 warm fast-path /v1/batch dispatches (steady-state interactive loop, matching D211-M2 bench)
  const warmSamplesMs = [];
  const signalKindsSeen = new Set();
  for (let i = 0; i < 25; i += 1) {
    const t0 = performance.now();
    const resp = await fetch(endpoint, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: basePayload,
    });
    const elapsedMs = Number((performance.now() - t0).toFixed(2));
    if (resp.status !== 200) {
      throw new Error(`Warm /v1/batch sample #${i + 1} failed with HTTP ${resp.status}`);
    }
    const body = await resp.json();
    warmSamplesMs.push(elapsedMs);
    for (const entry of Array.isArray(body.results) ? body.results : []) {
      const sigs = Array.isArray(entry?.result?.signals)
        ? entry.result.signals
        : (Array.isArray(entry?.signals) ? entry.signals : []);
      for (const s of sigs) {
        if (typeof s?.kind === 'string') signalKindsSeen.add(s.kind);
      }
    }
  }

  // 20 uncached 1-new-sentence dispatches (fresh text + hash each call, full GPU forward pass)
  const uncachedSamplesMs = [];
  for (let i = 0; i < 20; i += 1) {
    const sealedSentence = {
      node_id: 'sec-disc::s5',
      text: `Thermal trial ${i + 1} maintained seal integrity below 0.95 mV across cyclic chamber pressure sweeps.`,
    };
    const items = [...baseSentences, sealedSentence];
    const t0 = performance.now();
    const resp = await fetch(endpoint, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: makePayload(items),
    });
    const elapsedMs = Number((performance.now() - t0).toFixed(2));
    if (resp.status !== 200) {
      throw new Error(`Uncached /v1/batch sample #${i + 1} failed with HTTP ${resp.status}`);
    }
    await resp.text();
    uncachedSamplesMs.push(elapsedMs);
  }

  const p50 = percentile(warmSamplesMs, 50);
  const p95 = percentile(warmSamplesMs, 95);
  const maxMs = Number(Math.max(...warmSamplesMs).toFixed(2));
  const uncachedP50 = percentile(uncachedSamplesMs, 50);
  const uncachedP95 = percentile(uncachedSamplesMs, 95);
  const uncachedMax = Number(Math.max(...uncachedSamplesMs).toFixed(2));

  return {
    cold_warmup_ms: coldWarmupMs,
    warm_samples_count: warmSamplesMs.length,
    warm_batch_p50_ms: p50,
    warm_batch_p95_ms: p95,
    warm_batch_max_ms: maxMs,
    warm_batch_under_100ms: p95 < WARM_BATCH_P95_LIMIT_MS,
    uncached_new_sentence_samples_count: uncachedSamplesMs.length,
    uncached_new_sentence_p50_ms: uncachedP50,
    uncached_new_sentence_p95_ms: uncachedP95,
    uncached_new_sentence_max_ms: uncachedMax,
    signal_kinds_observed: [...signalKindsSeen].sort(),
  };
}

async function main() {
  const profile = argValue('--profile') ?? 'gpu';
  const pythonBin = argValue('--python') ?? 'python3';
  const outPath = resolve(argValue('--out') ?? DEFAULT_OUT);

  const chromeBin = findChrome();
  if (!chromeBin) {
    throw new Error('Headless Chromium binary not found (set CHROME_BIN or install Playwright Chromium)');
  }

  const workRoot = mkdtempSync(join(tmpdir(), 'd216-n4-live-e2e-'));
  const reportPath = join(workRoot, 'synthetic-academic-manuscript.md');
  const sourcesPath = join(workRoot, 'synthetic-sources.json');
  const stateDir = join(workRoot, 'state');
  writeFileSync(reportPath, buildSyntheticManuscript(), 'utf8');
  writeFileSync(sourcesPath, buildSyntheticSourcesJson(), 'utf8');

  let launcherChild = null;
  let launcherReady = null;
  /** @type {ReturnType<typeof setInterval> | null} */
  let vramPoller = null;
  let peakProcessVramMb = 0;
  let peakDeviceVramMb = 0;
  let gpuDeviceName = null;
  let gpuDeviceTotalMb = 0;

  const startedAt = new Date().toISOString();
  const t0 = Date.now();

  const recordVramSample = () => {
    const pids = [launcherChild?.pid, launcherReady?.analysis_pid].filter((p) => typeof p === 'number');
    const sample = sampleGpuVram(/** @type {number[]} */ (pids));
    if (sample.processVramMb > peakProcessVramMb) peakProcessVramMb = sample.processVramMb;
    if (sample.deviceUsedMb > peakDeviceVramMb) peakDeviceVramMb = sample.deviceUsedMb;
    if (sample.gpuName) gpuDeviceName = sample.gpuName;
    if (sample.deviceTotalMb > 0) gpuDeviceTotalMb = sample.deviceTotalMb;
  };

  try {
    const started = await startWorkbenchLauncher({
      pythonBin,
      profile,
      reportPath,
      sourcesPath,
      stateDir,
    });
    launcherChild = started.child;
    launcherReady = started.ready;

    recordVramSample();
    vramPoller = setInterval(recordVramSample, 500);

    const { cdp, errors } = await connect(chromeBin, 'd216-n4-chrome-');
    await cdp.send('Network.enable');

    /** @type {{ externalUrls: string[], batchRequests: Array<{ url: string, ts: number }> }} */
    const netLog = { externalUrls: [], batchRequests: [] };
    cdp.listeners.push((method, params) => {
      if (method === 'Network.requestWillBeSent') {
        const reqUrl = String(params?.request?.url ?? '');
        if (!isAllowedLocalUrl(reqUrl)) {
          netLog.externalUrls.push(reqUrl);
        }
        if (/\/(api\/analysis\/batch|v1\/batch)(\?|$)/.test(reqUrl)) {
          netLog.batchRequests.push({ url: reqUrl, ts: Date.now() });
        }
      }
    });

    // 1. Viewport x theme calm parity matrix (1440x900 & 390x844, light & dark)
    const parityCases = [];
    for (const vp of VIEWPORTS) {
      for (const theme of THEMES) {
        writeFileSync(reportPath, buildSyntheticManuscript(), 'utf8');
        const c = await runParityCase(cdp, errors, netLog, launcherReady.ui_url, vp, theme);
        parityCases.push(c);
        recordVramSample();
        console.log(
          `[${c.ok ? 'PASS' : 'FAIL'}] parity ${c.viewport} (${c.width}x${c.height}) ${c.theme}: `
          + `bar=${c.top_bar_height_px}px paper_y=${c.paper_top_px}px reflow=${c.overlay_toggle_reflow_px}px `
          + `floats=${c.raw_float_hits} del=${c.del_tags_in_peer_popovers} pills=${c.margin_pill_count} `
          + `errors=${c.console_page_errors} ext=${c.external_network_requests}`,
        );
      }
    }

    // 2. Desktop light 60-WPM typing replay + Sources/Export drawers + RD-03
    writeFileSync(reportPath, buildSyntheticManuscript(), 'utf8');
    const typingAndDrawers = await runDesktopLiveTypingAndDrawers(
      cdp,
      errors,
      netLog,
      launcherReady.ui_url,
    );
    recordVramSample();
    console.log(
      `[${typingAndDrawers.ok ? 'PASS' : 'FAIL'}] 60-WPM typing & drawers: `
      + `mid_fetches=${typingAndDrawers.mid_sentence_fetches} dom_flips=${typingAndDrawers.active_sentence_dom_flips} `
      + `sealed=${typingAndDrawers.sealed_batch_dispatched} pill_hide=${typingAndDrawers.pill_hidden_while_caret_inside}/${typingAndDrawers.pill_visible_when_caret_outside} `
      + `sources=${typingAndDrawers.sources_drawer_rendered_count} export=${typingAndDrawers.export_drawer_valid_json} `
      + `rd03=${typingAndDrawers.rd03_mark_intentional_ok} (reflow=${typingAndDrawers.rd03_reflow_px}px)`,
    );

    // 3. Direct warm /v1/batch latency benchmark against the running live GPU server
    const batchLatency = await measureWarmBatchLatency(launcherReady.analysis_url);
    recordVramSample();
    console.log(
      `[${batchLatency.warm_batch_under_100ms ? 'PASS' : 'FAIL'}] warm /v1/batch (${batchLatency.warm_samples_count} samples): `
      + `cold=${batchLatency.cold_warmup_ms}ms p50=${batchLatency.warm_batch_p50_ms}ms `
      + `p95=${batchLatency.warm_batch_p95_ms}ms max=${batchLatency.warm_batch_max_ms}ms `
      + `signals=[${batchLatency.signal_kinds_observed.join(',')}]`,
    );

    if (vramPoller) {
      clearInterval(vramPoller);
      vramPoller = null;
    }

    await stopBrowser();
    const shutdown = await stopWorkbenchLauncher(launcherChild, launcherReady);
    launcherChild = null;
    const zeroOrphans = !shutdown.launcher_alive && !shutdown.analysis_alive && !shutdown.ui_alive;

    const peakVramMb = peakProcessVramMb > 0 ? peakProcessVramMb : peakDeviceVramMb;
    const vramOk = profile !== 'gpu' || (peakVramMb > 0 && peakVramMb < VRAM_LIMIT_MB);
    const allParityOk = parityCases.every((c) => c.ok);
    const overallOk =
      allParityOk
      && typingAndDrawers.ok
      && batchLatency.warm_batch_under_100ms
      && vramOk
      && zeroOrphans
      && netLog.externalUrls.length === 0;

    const summary = {
      schema_version: 'd216-n4-live-typing-e2e-v1',
      timestamp_utc: startedAt,
      elapsed_ms: Date.now() - t0,
      profile,
      preset: 'stage1-live',
      provenance: 'LLM-built / synthetic live GPU 60-WPM E2E verification (provisional)',
      expert_count: 0,
      cost_usd: 0.0,
      offline_i9: true,
      overall_ok: overallOk,
      gpu: {
        device_name: gpuDeviceName,
        cuda_visible_devices: process.env.CUDA_VISIBLE_DEVICES ?? null,
        peak_vram_mb: peakVramMb,
        peak_process_vram_mb: peakProcessVramMb,
        peak_device_vram_mb: peakDeviceVramMb,
        device_total_vram_mb: gpuDeviceTotalMb,
        vram_limit_mb: VRAM_LIMIT_MB,
        vram_under_limit: vramOk,
      },
      warm_batch_latency: batchLatency,
      typing_and_drawers: typingAndDrawers,
      parity_cases_total: parityCases.length,
      parity_cases_passed: parityCases.filter((c) => c.ok).length,
      parity_cases: parityCases,
      total_external_network_requests: netLog.externalUrls.length,
      zero_orphaned_pids: zeroOrphans,
      shutdown,
    };

    mkdirSync(dirname(outPath), { recursive: true });
    const tmpOut = `${outPath}.tmp.${process.pid}`;
    writeFileSync(tmpOut, JSON.stringify(summary, null, 2) + '\n', 'utf8');
    renameSync(tmpOut, outPath);
    console.log(
      `Wrote counts-only D216-N4 E2E result to ${outPath} `
      + `(overall_ok=${overallOk}, peak_vram_mb=${peakVramMb}, warm_p95_ms=${batchLatency.warm_batch_p95_ms})`,
    );

    if (!overallOk) {
      process.exitCode = 1;
    }
  } finally {
    if (vramPoller) clearInterval(vramPoller);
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
