#!/usr/bin/env node
// @ts-check
// IN-03/IN-04 real Headless Chromium E2E verification (R313/A886, D-210 Priority #1):
// Verifies across 4 cases (light/dark x 1440x900 & 390x844) on the live demo page
// served from examples/demo (synthetic-sample-1.md) with a temporary corrections directory:
// 1. Inspecting block 8 (support candidates [6, 7] + register 'passive voice') renders
//    .inspector-support with 2 .inspector-support-candidate items (data-block 6 and 7) and
//    .inspector-register with .inspector-register-feature ("Feature: passive voice"),
//    non-zero bounding boxes, "Pattern fit, not a verdict.", zero "undefined" text,
//    zero inline colour styles (I3), and zero I8 banned terms.
// 2. Inspecting block 9 (support flag with empty candidates) renders .inspector-support-none
//    reading "No candidate evidence found" with a non-zero bounding box.
// 3. Inspecting block 0 (unflagged) renders neither .inspector-support nor .inspector-register.
// 4. 0 ProseMirror document steps, 0 console/page errors, 0 px horizontal overflow, and
//    CDP Network.requestWillBeSent external_requests_count === 0 (I9).
// Writes counts-only JSON to `--out` (no raw corpus text, no secrets).
// Developer bench, unwired by design; CI has no browser.
import { copyFileSync, mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { connect, findChrome, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';
import { DEFAULT_DIR, REPO_DIR, startServer } from '../demo/server.js';

const DEFAULT_OUT = join(REPO_DIR, 'experiments', 'results', 'IN-03-04-support-register-browser.json');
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

/** @param {string} text */
function countBannedI8(text) {
  return BANNED_I8_PATTERNS.filter((re) => re.test(text)).length;
}

async function main() {
  const outPath = parseOutArg(process.argv.slice(2));
  const chromeBin = findChrome();
  if (!chromeBin) throw new Error('Headless Chromium binary not found (set CHROME_BIN or install Playwright Chromium)');

  const tempRoot = mkdtempSync(join(tmpdir(), 'in03-04-support-register-browser-'));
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
    const { cdp, errors } = await connect(chromeBin, 'in03-04-support-register-chrome-');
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

        const setup = await cdp.eval(`(async () => {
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

          const blockOf = (el) => {
            try {
              return view.state.doc.resolve(view.posAtDOM(el, 0)).index(0);
            } catch {
              return -1;
            }
          };

          const findBlockMark = (targetBlock) => {
            const marks = [...document.querySelectorAll('.ProseMirror [data-signal-kind]')];
            const atBlock = marks.filter((el) => blockOf(el) === targetBlock);
            return atBlock.find((el) => el.getAttribute('data-signal-level') !== 'section') ?? atBlock[0] ?? null;
          };

          const rectOf = (el) => {
            if (!el) return { width: 0, height: 0 };
            const r = el.getBoundingClientRect();
            return { width: Number(r.width.toFixed(2)), height: Number(r.height.toFixed(2)) };
          };

          const countInlineColor = (root) => {
            if (!root) return 0;
            return [root, ...root.querySelectorAll('*')].filter(
              (node) => /colou?r|background/i.test(node.getAttribute('style') ?? ''),
            ).length;
          };

          window.__in0304Helper = {
            getDocSteps: () => docSteps,
            scrollAndPointBlock: async (targetBlock) => {
              const el = findBlockMark(targetBlock);
              if (!el) return null;
              el.scrollIntoView({ block: 'center' });
              await settle();
              const r = el.getBoundingClientRect();
              return {
                x: Number(Math.max(1, Math.min(window.innerWidth - 2, r.left + Math.min(r.width / 2, 40))).toFixed(2)),
                y: Number(Math.max(1, Math.min(window.innerHeight - 2, r.top + Math.min(r.height / 2, 16))).toFixed(2)),
              };
            },
            readInspectorSections: async () => {
              await settle();
              const inspector = document.querySelector('.inspector');
              const sup = inspector?.querySelector('.inspector-support') ?? null;
              const reg = inspector?.querySelector('.inspector-register') ?? null;
              const candEls = sup ? [...sup.querySelectorAll('.inspector-support-candidate')] : [];
              const noneEl = sup?.querySelector('.inspector-support-none') ?? null;
              const supNoteEl = sup?.querySelector('.inspector-support-note') ?? null;
              const regFeatEl = reg?.querySelector('.inspector-register-feature') ?? null;
              const regNoteEl = reg?.querySelector('.inspector-register-note') ?? null;
              const supText = sup?.textContent ?? '';
              const regText = reg?.textContent ?? '';
              return {
                inspectorPresent: Boolean(inspector),
                support: {
                  present: Boolean(sup),
                  rect: rectOf(sup),
                  candidateBlocks: candEls.map((li) => li.dataset.block ?? ''),
                  candidateRects: candEls.map((li) => rectOf(li)),
                  nonePresent: Boolean(noneEl),
                  noneText: noneEl?.textContent?.trim() ?? '',
                  noneRect: rectOf(noneEl),
                  hasPatternFitCaption: /Pattern fit, not a verdict\\./.test(supNoteEl?.textContent?.trim() ?? ''),
                  hasUndefinedText: /\\bundefined\\b/i.test(supText),
                  inlineColorViolations: countInlineColor(sup),
                  text: supText,
                },
                register: {
                  present: Boolean(reg),
                  rect: rectOf(reg),
                  featureText: regFeatEl?.textContent?.trim() ?? '',
                  featureRect: rectOf(regFeatEl),
                  hasPatternFitCaption: /Pattern fit, not a verdict\\./.test(regNoteEl?.textContent?.trim() ?? ''),
                  hasUndefinedText: /\\bundefined\\b/i.test(regText),
                  inlineColorViolations: countInlineColor(reg),
                  text: regText,
                },
              };
            },
          };

          return {
            mediaMatchesDark: window.matchMedia('(prefers-color-scheme: dark)').matches,
            blockCount: view ? view.state.doc.childCount : 0,
            hasBlock0Mark: Boolean(findBlockMark(0)),
            hasBlock8Mark: Boolean(findBlockMark(8)),
            hasBlock9Mark: Boolean(findBlockMark(9)),
          };
        })()`);

        // 1. Inspect block 8 (support candidates [6, 7] + register 'passive voice').
        let b8 = null;
        if (setup.hasBlock8Mark) {
          const pt8 = await cdp.eval(`window.__in0304Helper.scrollAndPointBlock(8)`);
          if (pt8) await clickAt(cdp, pt8.x, pt8.y);
          await waitFor(
            cdp,
            async () => Boolean(await cdp.eval(`
              Boolean(
                document.querySelector('.inspector .inspector-support .inspector-support-candidate')
                && document.querySelector('.inspector .inspector-register .inspector-register-feature')
              )
            `)),
            `block 8 support and register sections rendered for ${theme}/${vp.name}`,
            8000,
          );
          b8 = await cdp.eval(`window.__in0304Helper.readInspectorSections()`);
        }

        // 2. Inspect block 9 (support flag with empty candidates -> "No candidate evidence found").
        let b9 = null;
        if (setup.hasBlock9Mark) {
          const pt9 = await cdp.eval(`window.__in0304Helper.scrollAndPointBlock(9)`);
          if (pt9) await clickAt(cdp, pt9.x, pt9.y);
          await waitFor(
            cdp,
            async () => Boolean(await cdp.eval(`
              Boolean(document.querySelector('.inspector .inspector-support .inspector-support-none'))
            `)),
            `block 9 empty support evidence rendered for ${theme}/${vp.name}`,
            8000,
          );
          b9 = await cdp.eval(`window.__in0304Helper.readInspectorSections()`);
        }

        // 3. Inspect block 0 (unflagged -> neither .inspector-support nor .inspector-register).
        let b0 = null;
        if (setup.hasBlock0Mark) {
          const pt0 = await cdp.eval(`window.__in0304Helper.scrollAndPointBlock(0)`);
          if (pt0) await clickAt(cdp, pt0.x, pt0.y);
          b0 = await cdp.eval(`window.__in0304Helper.readInspectorSections()`);
        }

        const metrics = await cdp.eval(`(() => ({
          docSteps: window.__in0304Helper.getDocSteps(),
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

        const b8SupportBoxesVisible = Boolean(
          b8?.support.present
          && b8.support.rect.width > 0 && b8.support.rect.height > 0
          && b8.support.candidateRects.length === 2
          && b8.support.candidateRects.every((/** @type {any} */ r) => r.width > 0 && r.height > 0),
        );
        const b8RegisterBoxesVisible = Boolean(
          b8?.register.present
          && b8.register.rect.width > 0 && b8.register.rect.height > 0
          && b8.register.featureRect.width > 0 && b8.register.featureRect.height > 0,
        );
        const b8CandidateBlocksMatch = Boolean(
          b8
          && b8.support.candidateBlocks.length === 2
          && b8.support.candidateBlocks[0] === '6'
          && b8.support.candidateBlocks[1] === '7',
        );
        const b8FeatureMatches = b8?.register.featureText === 'Feature: passive voice';
        const b8BannedI8Hits = (b8 ? countBannedI8(b8.support.text) + countBannedI8(b8.register.text) : 0);
        const b8InlineColorViolations = (b8 ? b8.support.inlineColorViolations + b8.register.inlineColorViolations : 0);
        const b8UndefinedDetected = Boolean(b8?.support.hasUndefinedText || b8?.register.hasUndefinedText);
        const b8Passed = Boolean(
          b8
          && b8SupportBoxesVisible
          && b8RegisterBoxesVisible
          && b8CandidateBlocksMatch
          && b8FeatureMatches
          && b8.support.hasPatternFitCaption
          && b8.register.hasPatternFitCaption
          && !b8UndefinedDetected
          && b8InlineColorViolations === 0
          && b8BannedI8Hits === 0,
        );

        const b9NoneBoxVisible = Boolean(
          b9?.support.nonePresent
          && b9.support.noneRect.width > 0 && b9.support.noneRect.height > 0,
        );
        const b9NoneMatches = b9?.support.noneText === 'No candidate evidence found';
        const b9BannedI8Hits = b9 ? countBannedI8(b9.support.text) : 0;
        const b9Passed = Boolean(
          b9
          && b9NoneBoxVisible
          && b9NoneMatches
          && b9.support.hasPatternFitCaption
          && !b9.support.hasUndefinedText
          && b9.support.inlineColorViolations === 0
          && b9BannedI8Hits === 0,
        );

        const b0Passed = Boolean(
          b0
          && b0.inspectorPresent
          && !b0.support.present
          && !b0.register.present,
        );

        const casePassed = (
          setup.mediaMatchesDark === (theme === 'dark')
          && setup.hasBlock0Mark
          && setup.hasBlock8Mark
          && setup.hasBlock9Mark
          && b8Passed
          && b9Passed
          && b0Passed
          && metrics.docSteps === 0
          && metrics.overflowPx === 0
          && unexpectedErrors.length === 0
          && caseExternalRequests.length === 0
        );

        if (!casePassed) {
          allPassed = false;
          console.error(`  [${theme}/${vp.name}] FAILED`, {
            setup,
            b8Passed,
            b9Passed,
            b0Passed,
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
          block_count: setup.blockCount,
          block_8_flagged: {
            support_present: Boolean(b8?.support.present),
            support_candidate_count: b8?.support.candidateBlocks.length ?? 0,
            support_candidate_blocks: b8?.support.candidateBlocks ?? [],
            support_boxes_visible: b8SupportBoxesVisible,
            support_rect: b8?.support.rect ?? { width: 0, height: 0 },
            register_present: Boolean(b8?.register.present),
            register_feature_matches: b8FeatureMatches,
            register_boxes_visible: b8RegisterBoxesVisible,
            register_rect: b8?.register.rect ?? { width: 0, height: 0 },
            register_feature_rect: b8?.register.featureRect ?? { width: 0, height: 0 },
            pattern_fit_captions_present: Boolean(b8?.support.hasPatternFitCaption && b8?.register.hasPatternFitCaption),
            undefined_text_detected: b8UndefinedDetected,
            inline_color_violations: b8InlineColorViolations,
            banned_i8_hits: b8BannedI8Hits,
            passed: b8Passed,
          },
          block_9_empty_support: {
            support_none_present: Boolean(b9?.support.nonePresent),
            support_none_matches: b9NoneMatches,
            support_none_box_visible: b9NoneBoxVisible,
            support_none_rect: b9?.support.noneRect ?? { width: 0, height: 0 },
            pattern_fit_caption_present: Boolean(b9?.support.hasPatternFitCaption),
            undefined_text_detected: Boolean(b9?.support.hasUndefinedText),
            inline_color_violations: b9?.support.inlineColorViolations ?? 0,
            banned_i8_hits: b9BannedI8Hits,
            passed: b9Passed,
          },
          block_0_unflagged: {
            inspector_present: Boolean(b0?.inspectorPresent),
            support_present: Boolean(b0?.support.present),
            register_present: Boolean(b0?.register.present),
            passed: b0Passed,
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
    item: 'IN-03-04-support-register-inspector-and-browser',
    assignment: 'R313/A886',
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
  console.log(`IN-03/IN-04 support & register inspector browser check: ${report.passed_count}/${report.case_count} cases passed -> ${outPath}`);
  if (!allPassed) process.exitCode = 1;
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
