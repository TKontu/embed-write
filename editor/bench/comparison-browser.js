#!/usr/bin/env node
// @ts-check
// OV-02 real Headless Chromium E2E verification (R313/A882, D-210 Priority #1):
// Verifies across 4 cases (light/dark x 1440x900 & 390x844) on the live demo page
// served from examples/demo with a temporary corrections directory:
// 1. Comparison strip (.comparison) is mounted and visible with both draft (.comparison-draft)
//    and typical (.comparison-typical) strips having non-zero bounding boxes.
// 2. Per-step move segments (.minimap-segment) carry valid data-signal-kind attributes, zero
//    inline colour styles, and computed --signal-color matching the active light/dark CVD-safe
//    palette from examples/demo/genre.json (I3).
// 3. Caption contains "Pattern fit, not a verdict." (I8/D-197), zero banned aggregate/verdict
//    patterns, and zero "undefined" strings (OV-06 guard).
// 4. 0 ProseMirror document steps on load and minimap toggle, 0 console/page errors, 0 px
//    horizontal overflow, and CDP Network.requestWillBeSent external_requests_count === 0 (I9).
// Writes counts-only JSON to `--out` (no raw corpus text, no secrets).
// Developer bench, unwired by design; CI has no browser.
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { connect, findChrome, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';
import { DEFAULT_DIR, REPO_DIR, startServer } from '../demo/server.js';

const DEFAULT_OUT = join(REPO_DIR, 'experiments', 'results', 'OV-02-comparison-browser.json');
const VIEWPORTS = [
  { name: 'desktop', width: 1440, height: 900 },
  { name: 'mobile', width: 390, height: 844 },
];
const THEMES = ['light', 'dark'];

const BANNED_I8_PATTERNS = [
  /\bquality_score\b/i,
  /\boverall_score\b/i,
  /\bcombined_score\b/i,
  /\baggregate_score\b/i,
  /\bcomposite_score\b/i,
  /\btotal_score\b/i,
  /\boverall_quality\b/i,
  /\bdocument_score\b/i,
  /\bwriting_score\b/i,
];

/** @param {string[]} argv */
function parseOutArg(argv) {
  for (let i = 0; i < argv.length; i += 1) {
    if (argv[i] === '--out' && argv[i + 1]) return resolve(argv[i + 1]);
  }
  return DEFAULT_OUT;
}

/** @param {string} urlStr */
function isLocalOrInternalUrl(urlStr) {
  if (!urlStr) return true;
  if (/^(about:|data:|blob:|chrome:)/i.test(urlStr)) return true;
  try {
    const u = new URL(urlStr);
    return u.hostname === '127.0.0.1' || u.hostname === 'localhost' || u.hostname === '[::1]';
  } catch {
    return false;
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

async function main() {
  const outPath = parseOutArg(process.argv.slice(2));
  const chromeBin = findChrome();
  if (!chromeBin) throw new Error('Headless Chromium binary not found (set CHROME_BIN or install Playwright Chromium)');

  const genre = JSON.parse(readFileSync(join(DEFAULT_DIR, 'genre.json'), 'utf8'));
  const expectedByTheme = {
    light: { ...genre.legend.colors, other: genre.legend.other },
    dark: { ...genre.legend.dark.colors, other: genre.legend.dark.other },
  };
  const validKinds = new Set([...Object.keys(genre.legend.colors), 'other']);

  const tempRoot = mkdtempSync(join(tmpdir(), 'ov02-comparison-browser-'));
  const genresDir = join(tempRoot, 'genres');
  mkdirSync(genresDir, { recursive: true });
  copyFileSync(join(DEFAULT_DIR, 'genre.json'), join(genresDir, 'demo-synthetic.json'));
  const server = await startServer({
    dir: DEFAULT_DIR,
    port: 0,
    correctionsDir: join(tempRoot, 'corrections'),
    sectionCorrectionsDir: join(tempRoot, 'section-corrections'),
    settingsFile: join(tempRoot, 'settings.json'),
    genresDir,
    genreStoreFile: join(tempRoot, 'genre-selections.json'),
    recentFilesFile: join(tempRoot, 'recent-files.json'),
    editLogFile: join(tempRoot, 'edit-log.jsonl'),
  });
  const baseUrl = server.url;
  const cases = [];
  let allPassed = true;

  try {
    const { cdp, errors } = await connect(chromeBin, 'ov02-comparison-chrome-');
    await cdp.send('Network.enable');

    /** @type {string[]} */
    const externalRequests = [];
    /** @type {number} */
    let totalRequests = 0;
    cdp.listeners.push((method, params) => {
      if (method === 'Network.requestWillBeSent') {
        totalRequests += 1;
        const reqUrl = String(params?.request?.url ?? '');
        if (!isLocalOrInternalUrl(reqUrl)) externalRequests.push(reqUrl);
      }
    });

    for (const theme of THEMES) {
      for (const vp of VIEWPORTS) {
        const errorsBefore = errors.length;
        const extBefore = externalRequests.length;
        const reqBefore = totalRequests;

        await cdp.send('Emulation.setDeviceMetricsOverride', {
          width: vp.width,
          height: vp.height,
          deviceScaleFactor: 1,
          mobile: vp.name === 'mobile',
        });
        await cdp.send('Emulation.setEmulatedMedia', {
          features: [{ name: 'prefers-color-scheme', value: theme }],
        });

        await cdp.send('Page.navigate', { url: 'about:blank' });
        await cdp.send('Page.navigate', { url: baseUrl });
        await waitFor(
          cdp,
          async () => Boolean(await cdp.eval(`
            Boolean(
              document.querySelector('.comparison .comparison-draft .minimap-segment')
              && document.querySelector('.comparison .comparison-typical .minimap-segment')
              && document.querySelector('.comparison .comparison-steps li')
              && document.querySelector('.ProseMirror')
            )
          `)),
          `comparison strip mounted for ${theme}/${vp.name}`,
          20000,
        );

        // Attach a ProseMirror transaction step counter and exercise the minimap toggle button
        // to verify zero document steps on load and toggle.
        const reading = await cdp.eval(`(async () => {
          const mod = await import('/@app/demo/app.js');
          const view = mod.demoState.editor?.view;
          let docSteps = 0;
          if (view) {
            const origDispatch = view.dispatch.bind(view);
            view.dispatch = (tr) => {
              docSteps += tr.steps.length;
              return origDispatch(tr);
            };
          }
          const settle = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
          await settle();

          const toggleBtn = document.querySelector('#minimap > button.minimap-toggle');
          let toggleClicked = false;
          if (toggleBtn instanceof HTMLButtonElement) {
            toggleBtn.click();
            await settle();
            toggleBtn.click();
            await settle();
            toggleClicked = true;
          }

          const root = document.querySelector('.comparison');
          const draftRow = document.querySelector('.comparison .comparison-draft');
          const typicalRow = document.querySelector('.comparison .comparison-typical');
          const draftStrip = document.querySelector('.comparison .comparison-draft .minimap');
          const typicalStrip = document.querySelector('.comparison .comparison-typical .minimap');
          const noteEl = document.querySelector('.comparison .comparison-note');
          const stepEls = [...document.querySelectorAll('.comparison .comparison-steps li')];

          const rectOf = (el) => {
            if (!el) return { width: 0, height: 0 };
            const r = el.getBoundingClientRect();
            return { width: Number(r.width.toFixed(2)), height: Number(r.height.toFixed(2)) };
          };

          const readSegments = (sel) => [...document.querySelectorAll(sel)].map((el) => {
            const cs = getComputedStyle(el);
            const r = el.getBoundingClientRect();
            return {
              kind: el.getAttribute('data-signal-kind'),
              signalColor: cs.getPropertyValue('--signal-color').trim().toLowerCase(),
              inlineStyle: el.getAttribute('style'),
              title: el.getAttribute('title') ?? '',
              width: Number(r.width.toFixed(2)),
              height: Number(r.height.toFixed(2)),
            };
          });

          const draftSegments = readSegments('.comparison .comparison-draft .minimap-segment');
          const typicalSegments = readSegments('.comparison .comparison-typical .minimap-segment');

          const inlineColorViolations = root
            ? [...root.querySelectorAll('*')].filter((el) => /colou?r|background/i.test(el.getAttribute('style') ?? '')).length
            : 0;

          const comparisonText = root?.textContent ?? '';
          const noteText = noteEl?.textContent ?? '';
          const hasPatternFitCaption = /Pattern fit, not a verdict\./.test(noteText);
          const hasUndefinedText = /\\bundefined\\b/i.test(comparisonText)
            || draftSegments.some((s) => /\\bundefined\\b/i.test(s.title))
            || typicalSegments.some((s) => /\\bundefined\\b/i.test(s.title));
          const overflowPx = Math.max(0, document.documentElement.scrollWidth - document.documentElement.clientWidth);

          return {
            mediaMatchesDark: window.matchMedia('(prefers-color-scheme: dark)').matches,
            mounted: Boolean(root),
            rootRect: rectOf(root),
            draftRowRect: rectOf(draftRow),
            typicalRowRect: rectOf(typicalRow),
            draftStripRect: rectOf(draftStrip),
            typicalStripRect: rectOf(typicalStrip),
            draftSegments,
            typicalSegments,
            stepCount: stepEls.length,
            hasPatternFitCaption,
            hasUndefinedText,
            inlineColorViolations,
            comparisonText,
            overflowPx,
            toggleClicked,
            docSteps,
          };
        })()`);

        const expectedOptionalSidecar404 = (/** @type {string} */ error) =>
          /^log: Failed to load resource: the server responded with a status of 404 .*\/api\/(support|corrections|register|sections|placement|order|section-corrections)\//.test(
            error,
          );
        const rawErrors = errors.slice(errorsBefore);
        const expectedOptional404Count = rawErrors.filter(expectedOptionalSidecar404).length;
        const unexpectedErrors = rawErrors.filter((e) => !expectedOptionalSidecar404(e));
        const caseExternalRequests = externalRequests.slice(extBefore);
        const caseTotalRequests = totalRequests - reqBefore;

        const expectedPalette = expectedByTheme[theme];
        const allSegments = [...reading.draftSegments, ...reading.typicalSegments];
        const validKindCount = allSegments.filter((s) => s.kind && validKinds.has(s.kind)).length;
        const exactColorMatches = allSegments.filter(
          (s) => s.kind && expectedPalette[s.kind] && s.signalColor === expectedPalette[s.kind].toLowerCase(),
        ).length;
        const nonZeroSegmentBoxes = allSegments.filter((s) => s.width > 0 && s.height > 0).length;
        const bannedI8Hits = BANNED_I8_PATTERNS.filter((re) => re.test(reading.comparisonText)).length;

        const boxesVisible = (
          reading.rootRect.width > 0 && reading.rootRect.height > 0
          && reading.draftStripRect.width > 0 && reading.draftStripRect.height > 0
          && reading.typicalStripRect.width > 0 && reading.typicalStripRect.height > 0
        );

        const casePassed = (
          reading.mediaMatchesDark === (theme === 'dark')
          && reading.mounted
          && boxesVisible
          && reading.draftSegments.length > 0
          && reading.typicalSegments.length > 0
          && reading.stepCount > 0
          && validKindCount === allSegments.length
          && exactColorMatches === allSegments.length
          && nonZeroSegmentBoxes === allSegments.length
          && reading.inlineColorViolations === 0
          && reading.hasPatternFitCaption
          && !reading.hasUndefinedText
          && bannedI8Hits === 0
          && reading.toggleClicked
          && reading.docSteps === 0
          && reading.overflowPx === 0
          && unexpectedErrors.length === 0
          && caseExternalRequests.length === 0
        );
        if (!casePassed) {
          allPassed = false;
          console.error(`  [${theme}/${vp.name}] FAILED`, {
            boxesVisible,
            validKindCount,
            exactColorMatches,
            totalSegments: allSegments.length,
            inlineColorViolations: reading.inlineColorViolations,
            hasPatternFitCaption: reading.hasPatternFitCaption,
            hasUndefinedText: reading.hasUndefinedText,
            bannedI8Hits,
            docSteps: reading.docSteps,
            overflowPx: reading.overflowPx,
            unexpectedErrors,
            caseExternalRequests,
          });
        }

        cases.push({
          case_id: `${theme}_${vp.name}`,
          theme,
          viewport: { width: vp.width, height: vp.height },
          media_matches_dark: reading.mediaMatchesDark,
          comparison_mounted: reading.mounted,
          boxes_visible: boxesVisible,
          root_rect: reading.rootRect,
          draft_strip_rect: reading.draftStripRect,
          typical_strip_rect: reading.typicalStripRect,
          draft_segment_count: reading.draftSegments.length,
          typical_segment_count: reading.typicalSegments.length,
          step_caption_count: reading.stepCount,
          valid_signal_kind_count: validKindCount,
          exact_signal_color_matches: exactColorMatches,
          total_segment_count: allSegments.length,
          non_zero_segment_boxes: nonZeroSegmentBoxes,
          inline_color_violations: reading.inlineColorViolations,
          pattern_fit_caption_present: reading.hasPatternFitCaption,
          undefined_text_detected: reading.hasUndefinedText,
          banned_i8_hits: bannedI8Hits,
          toggle_exercised: reading.toggleClicked,
          doc_steps: reading.docSteps,
          horizontal_overflow_px: reading.overflowPx,
          console_and_page_error_count: unexpectedErrors.length,
          expected_optional_404_count: expectedOptional404Count,
          total_network_requests: caseTotalRequests,
          external_requests_count: caseExternalRequests.length,
          passed: casePassed,
        });
      }
    }
  } finally {
    await stopBrowser();
    await server.close();
    removeDir(tempRoot);
  }

  const report = {
    schema_version: 1,
    item: 'OV-02-comparison-strip-section-stats-and-browser',
    assignment: 'R313/A882',
    invariants_checked: ['I3', 'I6', 'I8', 'I9'],
    math_threads: {
      OPENBLAS_NUM_THREADS: process.env.OPENBLAS_NUM_THREADS ?? null,
      OMP_NUM_THREADS: process.env.OMP_NUM_THREADS ?? null,
      MKL_NUM_THREADS: process.env.MKL_NUM_THREADS ?? null,
    },
    case_count: cases.length,
    passed_count: cases.filter((c) => c.passed).length,
    all_passed: allPassed,
    cases,
  };

  mkdirSync(dirname(outPath), { recursive: true });
  writeFileSync(outPath, JSON.stringify(report, null, 2) + '\n', 'utf8');
  console.log(`OV-02 comparison browser check: ${report.passed_count}/${report.case_count} cases passed -> ${outPath}`);
  if (!allPassed) process.exitCode = 1;
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
