#!/usr/bin/env node
// @ts-check
// IN-02 real Headless Chromium E2E verification (R313/A883, D-210 Priority #1):
// Verifies across 4 cases (light/dark x 1440x900 & 390x844) on the live demo page
// served from examples/demo with a temporary corrections directory:
// 1. Clicking/inspecting marked move blocks (an opening move block and a following move block)
//    renders .inspector-evidence and .inspector-evidence-text with non-zero bounding boxes.
// 2. The sequence evidence sentence is non-empty and matches the opening / follows / zero-count
//    format, with "Pattern fit, not a verdict." caption (I8/D-197), zero "undefined" text
//    (OV-06 guard), zero inline colour styles (I3), and zero I8 banned terms.
// 3. 0 ProseMirror document steps, 0 console/page errors, 0 px horizontal overflow, and
//    CDP Network.requestWillBeSent external_requests_count === 0 (I9).
// Writes counts-only JSON to `--out` (no raw corpus text, no secrets).
// Developer bench, unwired by design; CI has no browser.
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { connect, findChrome, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';
import { DEFAULT_DIR, REPO_DIR, startServer } from '../demo/server.js';

const DEFAULT_OUT = join(REPO_DIR, 'experiments', 'results', 'IN-02-sequence-evidence-browser.json');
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
  /\bmust[_ -]fix\b/i,
  /\bshould[_ -](?:cut|trim|delete|remove|rewrite|shorten)\b/i,
];

const OPENING_SENTENCE_RE = /^.+ opens .+ in \d+ of \d+ (?:samples|reports)$/;
const FOLLOWING_SENTENCE_RE = /^(?:.+ follows .+ in \d+ of \d+ (?:samples|reports)(?: \(.+\))?|No (?:sample|report) has .+ after .+(?: \(.+\))?)$/;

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

/**
 * Dispatch a real CDP hover + click at viewport coordinates (x, y).
 * @param {import('../demo/cdp.js').Cdp} cdp
 * @param {number} x
 * @param {number} y
 */
async function clickAt(cdp, x, y) {
  await cdp.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x, y, button: 'none', clickCount: 0 });
  await cdp.send('Input.dispatchMouseEvent', { type: 'mousePressed', x, y, button: 'left', clickCount: 1 });
  await cdp.send('Input.dispatchMouseEvent', { type: 'mouseReleased', x, y, button: 'left', clickCount: 1 });
}

async function main() {
  const outPath = parseOutArg(process.argv.slice(2));
  const chromeBin = findChrome();
  if (!chromeBin) throw new Error('Headless Chromium binary not found (set CHROME_BIN or install Playwright Chromium)');

  const genre = JSON.parse(readFileSync(join(DEFAULT_DIR, 'genre.json'), 'utf8'));
  const moveIds = (genre.moves ?? []).map((/** @type {any} */ m) => m.id).filter(Boolean);

  const tempRoot = mkdtempSync(join(tmpdir(), 'in02-sequence-evidence-browser-'));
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
    const { cdp, errors } = await connect(chromeBin, 'in02-sequence-evidence-chrome-');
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
              document.querySelector('.ProseMirror [data-signal-kind]')
              && document.querySelector('.inspector')
            )
          `)),
          `demo editor and inspector mounted for ${theme}/${vp.name}`,
          20000,
        );

        // Install ProseMirror document-step counter and helper to locate opening & following move blocks.
        const setup = await cdp.eval(`(async () => {
          const mod = await import('/@app/demo/app.js');
          const view = mod.demoState.editor?.view;
          const moveSet = new Set(${JSON.stringify(moveIds)});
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

          const isMoveEl = (el) => {
            const kind = el.getAttribute('data-signal-kind');
            const overlay = el.getAttribute('data-signal-overlay');
            const level = el.getAttribute('data-signal-level');
            if (!kind || !moveSet.has(kind)) return false;
            if (overlay && overlay !== 'moves') return false;
            if (level && level !== 'paragraph') return false;
            return true;
          };

          const moveMarks = [...document.querySelectorAll('.ProseMirror [data-signal-kind]')].filter(isMoveEl);
          const openingIdx = moveMarks.length > 0 ? 0 : -1;
          const openingKind = openingIdx >= 0 ? moveMarks[0].getAttribute('data-signal-kind') : null;
          const followingIdx = openingKind
            ? moveMarks.findIndex((el, i) => i > 0 && el.getAttribute('data-signal-kind') !== openingKind)
            : -1;

          const rectOf = (el) => {
            if (!el) return { width: 0, height: 0 };
            const r = el.getBoundingClientRect();
            return { width: Number(r.width.toFixed(2)), height: Number(r.height.toFixed(2)) };
          };

          window.__in02Helper = {
            getDocSteps: () => docSteps,
            scrollAndPoint: async (idx) => {
              const el = moveMarks[idx];
              if (!el) return null;
              el.scrollIntoView({ block: 'center' });
              await settle();
              const r = el.getBoundingClientRect();
              return {
                x: Number(Math.max(1, Math.min(window.innerWidth - 2, r.left + Math.min(r.width / 2, 40))).toFixed(2)),
                y: Number(Math.max(1, Math.min(window.innerHeight - 2, r.top + Math.min(r.height / 2, 16))).toFixed(2)),
              };
            },
            readEvidence: async () => {
              await settle();
              const evEl = document.querySelector('.inspector .inspector-evidence');
              const headingEl = evEl?.querySelector('h3') ?? null;
              const textEl = evEl?.querySelector('.inspector-evidence-text') ?? null;
              const noteEl = evEl?.querySelector('.inspector-evidence-note') ?? null;
              const evText = evEl?.textContent ?? '';
              const sentence = textEl?.textContent?.trim() ?? '';
              const noteText = noteEl?.textContent?.trim() ?? '';
              const headingText = headingEl?.textContent?.trim() ?? '';
              const inlineColorViolations = evEl
                ? [evEl, ...evEl.querySelectorAll('*')].filter(
                  (node) => /colou?r|background/i.test(node.getAttribute('style') ?? ''),
                ).length
                : 0;
              return {
                present: Boolean(evEl && textEl),
                evidenceRect: rectOf(evEl),
                textRect: rectOf(textEl),
                sentenceLength: sentence.length,
                sentence,
                headingLength: headingText.length,
                hasPatternFitCaption: /Pattern fit, not a verdict\\./.test(noteText),
                hasUndefinedText: /\\bundefined\\b/i.test(evText),
                inlineColorViolations,
                evText,
              };
            },
          };

          return {
            mediaMatchesDark: window.matchMedia('(prefers-color-scheme: dark)').matches,
            moveMarkCount: moveMarks.length,
            openingIdx,
            followingIdx,
          };
        })()`);

        let openingReading = null;
        if (setup.openingIdx >= 0) {
          const pt = await cdp.eval(`window.__in02Helper.scrollAndPoint(${setup.openingIdx})`);
          if (pt) await clickAt(cdp, pt.x, pt.y);
          openingReading = await cdp.eval(`window.__in02Helper.readEvidence()`);
        }

        let followingReading = null;
        if (setup.followingIdx >= 0) {
          const pt = await cdp.eval(`window.__in02Helper.scrollAndPoint(${setup.followingIdx})`);
          if (pt) await clickAt(cdp, pt.x, pt.y);
          followingReading = await cdp.eval(`window.__in02Helper.readEvidence()`);
        }

        const metrics = await cdp.eval(`(() => ({
          docSteps: window.__in02Helper.getDocSteps(),
          overflowPx: Math.max(0, document.documentElement.scrollWidth - document.documentElement.clientWidth),
        }))()`);

        const expectedOptionalSidecar404 = (/** @type {string} */ error) =>
          /^log: Failed to load resource: the server responded with a status of 404 .*\/api\/(support|corrections|register|sections|placement|order|section-corrections)\//.test(
            error,
          );
        const rawErrors = errors.slice(errorsBefore);
        const expectedOptional404Count = rawErrors.filter(expectedOptionalSidecar404).length;
        const unexpectedErrors = rawErrors.filter((e) => !expectedOptionalSidecar404(e));
        const caseExternalRequests = externalRequests.slice(extBefore);
        const caseTotalRequests = totalRequests - reqBefore;

        /**
         * @param {any} reading
         * @param {RegExp} sentenceRe
         */
        const evaluateReading = (reading, sentenceRe) => {
          if (!reading) {
            return {
              present: false,
              boxesVisible: false,
              sentenceMatches: false,
              hasPatternFitCaption: false,
              hasUndefinedText: false,
              inlineColorViolations: 0,
              bannedI8Hits: 0,
              passed: false,
            };
          }
          const boxesVisible = (
            reading.evidenceRect.width > 0 && reading.evidenceRect.height > 0
            && reading.textRect.width > 0 && reading.textRect.height > 0
          );
          const sentenceMatches = reading.sentenceLength > 0 && sentenceRe.test(reading.sentence);
          const bannedI8Hits = BANNED_I8_PATTERNS.filter((re) => re.test(reading.evText)).length;
          const passed = (
            reading.present
            && boxesVisible
            && sentenceMatches
            && reading.headingLength > 0
            && reading.hasPatternFitCaption
            && !reading.hasUndefinedText
            && reading.inlineColorViolations === 0
            && bannedI8Hits === 0
          );
          return {
            present: reading.present,
            boxesVisible,
            evidenceRect: reading.evidenceRect,
            textRect: reading.textRect,
            sentenceLength: reading.sentenceLength,
            sentenceMatches,
            hasPatternFitCaption: reading.hasPatternFitCaption,
            hasUndefinedText: reading.hasUndefinedText,
            inlineColorViolations: reading.inlineColorViolations,
            bannedI8Hits,
            passed,
          };
        };

        const openingEval = evaluateReading(openingReading, OPENING_SENTENCE_RE);
        const followingEval = evaluateReading(followingReading, FOLLOWING_SENTENCE_RE);

        const casePassed = (
          setup.mediaMatchesDark === (theme === 'dark')
          && setup.moveMarkCount >= 2
          && openingEval.passed
          && followingEval.passed
          && metrics.docSteps === 0
          && metrics.overflowPx === 0
          && unexpectedErrors.length === 0
          && caseExternalRequests.length === 0
        );

        if (!casePassed) {
          allPassed = false;
          console.error(`  [${theme}/${vp.name}] FAILED`, {
            setup,
            openingEval,
            followingEval,
            metrics,
            unexpectedErrors,
            caseExternalRequests,
          });
        }

        cases.push({
          case_id: `${theme}_${vp.name}`,
          theme,
          viewport: { width: vp.width, height: vp.height },
          media_matches_dark: setup.mediaMatchesDark,
          move_mark_count: setup.moveMarkCount,
          opening_block: {
            present: openingEval.present,
            boxes_visible: openingEval.boxesVisible,
            evidence_rect: openingEval.evidenceRect ?? { width: 0, height: 0 },
            text_rect: openingEval.textRect ?? { width: 0, height: 0 },
            sentence_length: openingEval.sentenceLength ?? 0,
            sentence_format_valid: openingEval.sentenceMatches,
            pattern_fit_caption_present: openingEval.hasPatternFitCaption,
            undefined_text_detected: openingEval.hasUndefinedText,
            inline_color_violations: openingEval.inlineColorViolations,
            banned_i8_hits: openingEval.bannedI8Hits,
            passed: openingEval.passed,
          },
          following_block: {
            present: followingEval.present,
            boxes_visible: followingEval.boxesVisible,
            evidence_rect: followingEval.evidenceRect ?? { width: 0, height: 0 },
            text_rect: followingEval.textRect ?? { width: 0, height: 0 },
            sentence_length: followingEval.sentenceLength ?? 0,
            sentence_format_valid: followingEval.sentenceMatches,
            pattern_fit_caption_present: followingEval.hasPatternFitCaption,
            undefined_text_detected: followingEval.hasUndefinedText,
            inline_color_violations: followingEval.inlineColorViolations,
            banned_i8_hits: followingEval.bannedI8Hits,
            passed: followingEval.passed,
          },
          doc_steps: metrics.docSteps,
          horizontal_overflow_px: metrics.overflowPx,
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
    item: 'IN-02-section-sequence-evidence-and-browser',
    assignment: 'R313/A883',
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
  console.log(`IN-02 sequence evidence browser check: ${report.passed_count}/${report.case_count} cases passed -> ${outPath}`);
  if (!allPassed) process.exitCode = 1;
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
