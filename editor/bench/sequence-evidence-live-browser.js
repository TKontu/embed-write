#!/usr/bin/env node
// @ts-check
// IN-02 real Headless Chromium E2E verification (R313/A888, D-210 Priority #1):
// Verifies across 4 cases (light/dark x 1440x900 & 390x844) on the live Workbench served from
// a temp copy of examples/demo enriched with synthetic section metadata (`introduction` & `methods`):
// 1. Inspecting a block in `introduction` and then blocks in `methods` updates
//    `.inspector-evidence-text` with section-scoped evidence text naming `introduction` and
//    `methods` respectively (including section-opening wording for the first move of `methods`).
// 2. `demoState.lastSequenceEvidence.sectionType` matches each inspected section, with 0
//    ProseMirror doc steps and unchanged markdown.
// 3. Zero inline colour violations (I3), "Pattern fit, not a verdict." present, 0 "undefined"
//    strings (OV-06), 0 banned I8 hits, 0 px horizontal overflow, 0 unexpected console/page
//    errors, and CDP Network.requestWillBeSent external_requests_count === 0 (I9).
// Writes counts-only JSON to `--out` with provenance & expert_count: 0 (no raw corpus text).
// Developer bench, unwired by design; CI has no browser.
import { copyFileSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { connect, findChrome, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';
import { DEFAULT_DIR, REPO_DIR, startServer } from '../demo/server.js';

const DEFAULT_OUT = join(REPO_DIR, 'experiments', 'results', 'IN-02-live-sequence-evidence-browser.json');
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

  const tempRoot = mkdtempSync(join(tmpdir(), 'in02-live-sequence-evidence-browser-'));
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
    const { cdp, errors } = await connect(chromeBin, 'in02-live-sequence-evidence-chrome-');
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
              document.querySelector('.ProseMirror [data-signal-kind]')
              && document.querySelector('.inspector-mount .inspector-evidence-text')
            )
          `)),
          `inspector sequence evidence mounted for ${theme}/${vp.name}`,
          20000,
        );

        const reading = await cdp.eval(`(async () => {
          const mod = await import('/@app/demo/app.js');
          const { Selection } = await import('@milkdown/prose/state');
          const view = mod.demoState.editor?.view;
          const settle = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
          await settle();

          let docSteps = 0;
          const beforeMd = mod.demoState.editor.getMarkdown();
          if (view) {
            const origDispatch = view.dispatch.bind(view);
            view.dispatch = (tr) => {
              docSteps += tr.steps.length;
              return origDispatch(tr);
            };
          }

          const selectBlock = async (blockIdx) => {
            let pos = 0;
            for (let i = 0; i < blockIdx; i += 1) pos += view.state.doc.child(i).nodeSize;
            const sel = Selection.near(view.state.doc.resolve(pos + 1));
            view.dispatch(view.state.tr.setSelection(sel));
            await settle();
          };

          const readInspectorSnapshot = () => {
            const section = document.querySelector('.inspector-mount .inspector-evidence');
            const heading = section?.querySelector('h3')?.textContent ?? '';
            const evidenceText = section?.querySelector('.inspector-evidence-text')?.textContent ?? '';
            const noteText = section?.querySelector('.inspector-evidence-note')?.textContent ?? '';
            const fullText = section?.textContent ?? '';
            const inlineColorViolations = section
              ? [section, ...section.querySelectorAll('*')].filter((el) =>
                  /colou?r|background/i.test(el.getAttribute('style') ?? ''),
                ).length
              : 0;
            const ev = mod.demoState.lastSequenceEvidence;
            return {
              hasEvidenceSection: Boolean(section),
              headingHasSyntheticProvenance: /synthetic samples, LLM-built/.test(heading),
              evidenceText,
              hasPatternFitNote: /Pattern fit, not a verdict\\./.test(noteText),
              hasUndefinedText: /\\bundefined\\b/i.test(fullText),
              inlineColorViolations,
              fullText,
              lastEvidenceSectionType: ev?.sectionType ?? null,
              lastEvidenceFrom: ev?.from ?? null,
              lastEvidenceTo: ev?.to ?? null,
              lastEvidenceUnit: ev?.unit ?? null,
              lastEvidenceCount: typeof ev?.count === 'number' ? ev.count : null,
              lastEvidenceOf: typeof ev?.of === 'number' ? ev.of : null,
            };
          };

          // 1. Inspect block 1 (introduction opening: context)
          await selectBlock(1);
          const introSnap = readInspectorSnapshot();

          // 2. Inspect block 6 (first move of methods: method opens methods)
          await selectBlock(6);
          const methodsOpeningSnap = readInspectorSnapshot();

          // 3. Inspect block 8 (finding following method inside methods)
          await selectBlock(8);
          const methodsTransitionSnap = readInspectorSnapshot();

          const afterMd = mod.demoState.editor.getMarkdown();
          const overflowPx = Math.max(0, document.documentElement.scrollWidth - document.documentElement.clientWidth);

          return {
            mediaMatchesDark: window.matchMedia('(prefers-color-scheme: dark)').matches,
            introSnap,
            methodsOpeningSnap,
            methodsTransitionSnap,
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

        /**
         * @param {any} snap
         * @param {string} expectedSection
         * @param {RegExp} expectedPattern
         * @param {string | null} expectedFrom
         */
        const checkSnap = (snap, expectedSection, expectedPattern, expectedFrom) => {
          const bannedHits = BANNED_I8_PATTERNS.filter((re) => re.test(snap.fullText)).length;
          const textMatches = expectedPattern.test(snap.evidenceText);
          const ok = (
            snap.hasEvidenceSection
            && snap.headingHasSyntheticProvenance
            && textMatches
            && snap.lastEvidenceSectionType === expectedSection
            && snap.lastEvidenceFrom === expectedFrom
            && snap.lastEvidenceUnit === 'samples'
            && snap.hasPatternFitNote
            && !snap.hasUndefinedText
            && snap.inlineColorViolations === 0
            && bannedHits === 0
          );
          return {
            ok,
            section_type: snap.lastEvidenceSectionType,
            from_move: snap.lastEvidenceFrom,
            to_move: snap.lastEvidenceTo,
            unit: snap.lastEvidenceUnit,
            count: snap.lastEvidenceCount,
            of: snap.lastEvidenceOf,
            evidence_text_matches_pattern: textMatches,
            synthetic_provenance_heading: snap.headingHasSyntheticProvenance,
            pattern_fit_note_present: snap.hasPatternFitNote,
            undefined_text_detected: snap.hasUndefinedText,
            inline_color_violations: snap.inlineColorViolations,
            banned_i8_hits: bannedHits,
          };
        };

        const introCheck = checkSnap(
          reading.introSnap,
          'introduction',
          /Context opens introduction in \d+ of \d+ samples/,
          null,
        );
        const methodsOpenCheck = checkSnap(
          reading.methodsOpeningSnap,
          'methods',
          /Method opens methods in \d+ of \d+ samples/,
          null,
        );
        const methodsTransCheck = checkSnap(
          reading.methodsTransitionSnap,
          'methods',
          /Finding follows Method in \d+ of \d+ samples \(methods\)/,
          'method',
        );

        const casePassed = (
          reading.mediaMatchesDark === (theme === 'dark')
          && introCheck.ok
          && methodsOpenCheck.ok
          && methodsTransCheck.ok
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
            methodsOpenCheck,
            methodsTransCheck,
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
          introduction_opening: introCheck,
          methods_opening: methodsOpenCheck,
          methods_transition: methodsTransCheck,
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
    item: 'IN-02-app-section-sequence-evidence-wiring',
    assignment: 'R313/A888',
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
  console.log(`IN-02 live sequence evidence browser check: ${report.passed_count}/${report.case_count} cases passed -> ${outPath}`);
  if (!allPassed) process.exitCode = 1;
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
