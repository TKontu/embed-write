#!/usr/bin/env node
// @ts-check
// OV-02 real Headless Chromium E2E verification (R313/A884, D-210 Priority #1):
// Verifies across 4 cases (light/dark x 1440x900 & 390x844) on the live Workbench served from
// a temp copy of examples/demo enriched with synthetic section metadata (`introduction` & `methods`):
// 1. .comparison-mount renders both draft and typical strips with exact --signal-color legend
//    colours (I3) and zero inline colour styles.
// 2. Section-type label is rendered via textContent (`introduction` initially), and switching
//    ProseMirror selection to a second section (`methods`) updates demoState.comparisonSectionType
//    and the comparison strip with 0 ProseMirror doc steps.
// 3. "Pattern fit, not a verdict." caption present, 0 "undefined" strings (OV-06), 0 I8 banned
//    hits, 0 unexpected console/page errors, 0 px horizontal overflow, and CDP
//    Network.requestWillBeSent external_requests_count === 0 (I9).
// Writes counts-only JSON to `--out` with provenance & expert_count: 0 (no raw corpus text).
// Developer bench, unwired by design; CI has no browser.
import { copyFileSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { connect, findChrome, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';
import { DEFAULT_DIR, REPO_DIR, startServer } from '../demo/server.js';

const DEFAULT_OUT = join(REPO_DIR, 'experiments', 'results', 'OV-02-live-comparison-browser.json');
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

/**
 * Copy examples/demo into a temporary directory and annotate each sample's *.moves.json
 * with synthetic section_type metadata (`introduction` for early context/gap blocks,
 * `methods` for later method/finding blocks).
 * @param {string} tempRoot
 */
function prepareSectionedDemoDir(tempRoot) {
  const demoDir = join(tempRoot, 'demo');
  mkdirSync(demoDir, { recursive: true });
  for (const name of readdirSync(DEFAULT_DIR)) {
    copyFileSync(join(DEFAULT_DIR, name), join(demoDir, name));
  }
  const splitBlockBySample = {
    'synthetic-sample-1.moves.json': 6,
    'synthetic-sample-2.moves.json': 6,
    'synthetic-sample-3.moves.json': 7,
  };
  for (const [fileName, methodsStart] of Object.entries(splitBlockBySample)) {
    const filePath = join(demoDir, fileName);
    const entries = JSON.parse(readFileSync(filePath, 'utf8'));
    const annotated = entries.map((/** @type {any} */ entry) => {
      if (!entry || typeof entry !== 'object' || !Number.isInteger(entry.block)) return entry;
      return {
        ...entry,
        section_type: entry.block < methodsStart ? 'introduction' : 'methods',
      };
    });
    writeFileSync(filePath, JSON.stringify(annotated, null, 2) + '\n', 'utf8');
  }
  return demoDir;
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

  const tempRoot = mkdtempSync(join(tmpdir(), 'ov02-live-comparison-browser-'));
  const demoDir = prepareSectionedDemoDir(tempRoot);
  const genresDir = join(tempRoot, 'genres');
  mkdirSync(genresDir, { recursive: true });
  copyFileSync(join(DEFAULT_DIR, 'genre.json'), join(genresDir, 'demo-synthetic.json'));

  const server = await startServer({
    dir: demoDir,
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
    const { cdp, errors } = await connect(chromeBin, 'ov02-live-comparison-chrome-');
    await cdp.send('Network.enable');

    /** @type {string[]} */
    const externalRequests = [];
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
        await cdp.send('Page.navigate', { url: `${baseUrl}?watch=0&autosave=0` });
        await waitFor(
          cdp,
          async () => Boolean(await cdp.eval(`
            Boolean(
              document.querySelector('.comparison[data-section-type="introduction"] .comparison-draft .minimap-segment')
              && document.querySelector('.comparison[data-section-type="introduction"] .comparison-typical .minimap-segment')
              && document.querySelector('.comparison .comparison-steps li')
              && document.querySelector('.ProseMirror')
            )
          `)),
          `section-scoped comparison strip mounted for ${theme}/${vp.name}`,
          20000,
        );

        const reading = await cdp.eval(`(async () => {
          const mod = await import('/@app/demo/app.js');
          const { Selection } = await import('@milkdown/prose/state');
          const view = mod.demoState.editor?.view;
          const settle = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
          await settle();

          const readSnapshot = () => {
            const root = document.querySelector('.comparison');
            const draftStrip = document.querySelector('.comparison .comparison-draft .minimap');
            const typicalStrip = document.querySelector('.comparison .comparison-typical .minimap');
            const typicalLabel = document.querySelector('.comparison .comparison-typical .comparison-label')?.textContent ?? '';
            const noteText = document.querySelector('.comparison .comparison-note')?.textContent ?? '';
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

            return {
              comparisonSectionType: mod.demoState.comparisonSectionType,
              domSectionType: root?.getAttribute('data-section-type') ?? null,
              typicalLabel,
              rootRect: rectOf(root),
              draftStripRect: rectOf(draftStrip),
              typicalStripRect: rectOf(typicalStrip),
              draftSegments,
              typicalSegments,
              stepCount: stepEls.length,
              inlineColorViolations,
              hasPatternFitCaption: /Pattern fit, not a verdict\\./.test(noteText),
              hasUndefinedText: /\\bundefined\\b/i.test(comparisonText)
                || draftSegments.some((s) => /\\bundefined\\b/i.test(s.title))
                || typicalSegments.some((s) => /\\bundefined\\b/i.test(s.title)),
              comparisonText,
            };
          };

          const introSnap = readSnapshot();

          // Switch selection to block 6 (inside 'methods') and count ProseMirror doc steps
          let docSteps = 0;
          const beforeMd = mod.demoState.editor.getMarkdown();
          if (view) {
            const origDispatch = view.dispatch.bind(view);
            view.dispatch = (tr) => {
              docSteps += tr.steps.length;
              return origDispatch(tr);
            };
            let pos = 0;
            for (let i = 0; i < 6; i += 1) pos += view.state.doc.child(i).nodeSize;
            const sel = Selection.near(view.state.doc.resolve(pos + 1));
            view.dispatch(view.state.tr.setSelection(sel));
          }
          await settle();

          const methodsSnap = readSnapshot();
          const afterMd = mod.demoState.editor.getMarkdown();
          const overflowPx = Math.max(0, document.documentElement.scrollWidth - document.documentElement.clientWidth);

          return {
            mediaMatchesDark: window.matchMedia('(prefers-color-scheme: dark)').matches,
            introSnap,
            methodsSnap,
            docSteps,
            markdownUnchanged: beforeMd === afterMd,
            overflowPx,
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

        /** @param {any} snap @param {string} expectedSection */
        const checkSnap = (snap, expectedSection) => {
          const segs = [...snap.draftSegments, ...snap.typicalSegments];
          const validKindsCount = segs.filter((s) => s.kind && validKinds.has(s.kind)).length;
          const exactColorsCount = segs.filter(
            (s) => s.kind && expectedPalette[s.kind] && s.signalColor === expectedPalette[s.kind].toLowerCase(),
          ).length;
          const nonZeroBoxesCount = segs.filter((s) => s.width > 0 && s.height > 0).length;
          const bannedHits = BANNED_I8_PATTERNS.filter((re) => re.test(snap.comparisonText)).length;
          const boxesVisible = (
            snap.rootRect.width > 0 && snap.rootRect.height > 0
            && snap.draftStripRect.width > 0 && snap.draftStripRect.height > 0
            && snap.typicalStripRect.width > 0 && snap.typicalStripRect.height > 0
          );
          const ok = (
            snap.comparisonSectionType === expectedSection
            && snap.domSectionType === expectedSection
            && new RegExp(expectedSection, 'i').test(snap.typicalLabel)
            && boxesVisible
            && snap.draftSegments.length > 0
            && snap.typicalSegments.length > 0
            && snap.stepCount > 0
            && validKindsCount === segs.length
            && exactColorsCount === segs.length
            && nonZeroBoxesCount === segs.length
            && snap.inlineColorViolations === 0
            && snap.hasPatternFitCaption
            && !snap.hasUndefinedText
            && bannedHits === 0
          );
          return {
            ok,
            section_type: snap.comparisonSectionType,
            dom_section_type: snap.domSectionType,
            boxes_visible: boxesVisible,
            draft_segment_count: snap.draftSegments.length,
            typical_segment_count: snap.typicalSegments.length,
            step_caption_count: snap.stepCount,
            valid_signal_kind_count: validKindsCount,
            exact_signal_color_matches: exactColorsCount,
            total_segment_count: segs.length,
            non_zero_segment_boxes: nonZeroBoxesCount,
            inline_color_violations: snap.inlineColorViolations,
            pattern_fit_caption_present: snap.hasPatternFitCaption,
            undefined_text_detected: snap.hasUndefinedText,
            banned_i8_hits: bannedHits,
          };
        };

        const introCheck = checkSnap(reading.introSnap, 'introduction');
        const methodsCheck = checkSnap(reading.methodsSnap, 'methods');
        const casePassed = (
          reading.mediaMatchesDark === (theme === 'dark')
          && introCheck.ok
          && methodsCheck.ok
          && reading.docSteps === 0
          && reading.markdownUnchanged
          && reading.overflowPx === 0
          && unexpectedErrors.length === 0
          && caseExternalRequests.length === 0
        );

        if (!casePassed) {
          allPassed = false;
          console.error(`  [${theme}/${vp.name}] FAILED`, {
            introCheck,
            methodsCheck,
            docSteps: reading.docSteps,
            markdownUnchanged: reading.markdownUnchanged,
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
          initial_section: introCheck,
          switched_section: methodsCheck,
          doc_steps: reading.docSteps,
          markdown_unchanged: reading.markdownUnchanged,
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
    item: 'OV-02-app-section-comparison-wiring',
    assignment: 'R313/A884',
    provenance: 'LLM-built / synthetic browser verification (provisional)',
    expert_count: 0,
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
  console.log(`OV-02 live comparison browser check: ${report.passed_count}/${report.case_count} cases passed -> ${outPath}`);
  if (!allPassed) process.exitCode = 1;
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
