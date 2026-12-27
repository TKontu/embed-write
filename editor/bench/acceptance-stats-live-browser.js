// @ts-check
// UX-05 live Workbench local acceptance statistics real-browser E2E bench (R313/A890):
// Verifies editor/demo/app.js acceptance-stats wiring backed by GET /api/edit-log in real
// Headless Chromium across 4 cases (1440x900 & 390x844 x light & dark):
// - Starts editor/demo/server.js with --edit-log <temp.jsonl> pre-populated with synthetic
//   LLM-built EditLogEntry records across 2 genres (accept, edit, reject).
// - Verifies details.acceptance-stats-panel starts collapsed, expands cleanly, renders
//   .acceptance-stats with non-zero bounding box and expected table rows matching
//   demoState.lastAcceptanceStats.
// - Verifies 0 ProseMirror doc steps (I5), 0 inline colour violations (I3), 0 mutation
//   controls inside .acceptance-stats (I5), 0 "undefined" strings, 0 banned I8/D-197 terms,
//   0 px horizontal overflow, 0 unexpected console/page errors, and external_requests_count === 0 (I9).
// - Writes counts-only JSON to experiments/results/UX-05-live-acceptance-stats-browser.json.
// Developer bench, unwired from CI by design (CI has no browser).
import { chmodSync, copyFileSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { connect, findChrome, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';
import { DEFAULT_DIR, REPO_DIR, startDemoServer } from '../demo/server.js';

const DEFAULT_OUT = join(REPO_DIR, 'experiments', 'results', 'UX-05-live-acceptance-stats-browser.json');
const VIEWPORTS = [
  { name: 'desktop', width: 1440, height: 900 },
  { name: 'mobile', width: 390, height: 844 },
];
const THEMES = ['light', 'dark'];

const SAMPLE_MD = [
  '# Synthetic Acceptance Stats Workbench Sample',
  '',
  'Synthetic context paragraph for UX-05 browser verification.',
  '',
  'Synthetic method paragraph for UX-05 browser verification.',
  '',
].join('\n');

const SEED_ENTRIES = [
  {
    genre: 'paper',
    section_type: 'introduction',
    move: 'context',
    original_text: 'Synthetic original A.',
    candidate: 'Synthetic candidate A.',
    final_text: 'Synthetic candidate A.',
    action: 'accept',
    panel_values: {},
    generation_run_id: 'run-ux05-synth-1',
    timestamp: '2026-12-27T14:00:00Z',
  },
  {
    genre: 'paper',
    section_type: 'methods',
    move: 'method',
    original_text: 'Synthetic original B.',
    candidate: 'Synthetic candidate B.',
    final_text: 'Synthetic candidate B.',
    action: 'accept',
    panel_values: {},
    generation_run_id: 'run-ux05-synth-1',
    timestamp: '2026-12-27T14:01:00Z',
  },
  {
    genre: 'paper',
    section_type: 'results',
    move: 'finding',
    original_text: 'Synthetic original C.',
    candidate: 'Synthetic candidate C.',
    final_text: 'Synthetic candidate C edited.',
    action: 'edit',
    panel_values: {},
    generation_run_id: 'run-ux05-synth-1',
    timestamp: '2026-12-27T14:02:00Z',
  },
  {
    genre: 'grant',
    section_type: 'aims',
    move: 'context',
    original_text: 'Synthetic original D.',
    candidate: 'Synthetic candidate D.',
    final_text: 'Synthetic candidate D.',
    action: 'accept',
    panel_values: {},
    generation_run_id: 'run-ux05-synth-2',
    timestamp: '2026-12-27T14:03:00Z',
  },
  {
    genre: 'grant',
    section_type: 'aims',
    move: 'gap',
    original_text: 'Synthetic original E.',
    candidate: 'Synthetic candidate E.',
    final_text: 'Synthetic original E.',
    action: 'reject',
    panel_values: {},
    generation_run_id: 'run-ux05-synth-2',
    timestamp: '2026-12-27T14:04:00Z',
  },
];

const EXPECTED_ROWS = [
  ['all', '5', '3 (60.0%)', '1 (20.0%)', '1 (20.0%)'],
  ['grant', '2', '1 (50.0%)', '0 (0.0%)', '1 (50.0%)'],
  ['paper', '3', '2 (66.7%)', '1 (33.3%)', '0 (0.0%)'],
];

/** @param {string} flag */
function argValue(flag) {
  const idx = process.argv.indexOf(flag);
  return idx >= 0 ? process.argv[idx + 1] : undefined;
}

function prepareCaseFixtures(root, tag) {
  const caseDir = join(root, tag);
  const samplesDir = join(caseDir, 'samples');
  mkdirSync(samplesDir, { recursive: true });
  writeFileSync(join(samplesDir, 'sample-a.md'), SAMPLE_MD, 'utf8');
  copyFileSync(join(DEFAULT_DIR, 'genre.json'), join(samplesDir, 'genre.json'));
  copyFileSync(join(DEFAULT_DIR, 'legend.json'), join(samplesDir, 'legend.json'));

  const editLogFile = join(caseDir, 'edit-log.jsonl');
  const jsonl = `${SEED_ENTRIES.map((e) => JSON.stringify(e)).join('\n')}\n`;
  writeFileSync(editLogFile, jsonl, { encoding: 'utf8', mode: 0o600 });
  chmodSync(editLogFile, 0o600);

  return { caseDir, samplesDir, editLogFile };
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
 * Run one (viewport, theme) UX-05 live Workbench acceptance-stats E2E case in Headless Chromium.
 * @param {import('../demo/cdp.js').Cdp} cdp
 * @param {string[]} errors
 * @param {string} root
 * @param {{ name: string, width: number, height: number }} vp
 * @param {string} theme
 */
async function runCase(cdp, errors, root, vp, theme) {
  const tag = `${vp.name}-${theme}`;
  const fixtures = prepareCaseFixtures(root, tag);

  const server = await startDemoServer({
    dir: fixtures.samplesDir,
    port: 0,
    editLogFile: fixtures.editLogFile,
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

    await cdp.send('Page.navigate', { url: `${server.url}?theme=${theme}&watch=0&autosave=0` });
    await cdp.send('Page.bringToFront');

    await waitFor(cdp, async () => Boolean(await cdp.eval(`
      (async () => {
        if (document.readyState !== 'complete') return false;
        const m = await import('/@app/demo/app.js');
        if (!m.demoState?.editor?.view || m.demoState.sample !== 'sample-a.md') return false;
        await m.demoState.flushEditLog();
        return Boolean(document.querySelector('details.acceptance-stats-panel') && m.demoState.lastAcceptanceStats);
      })()
    `)), `live workbench acceptance stats ready (${tag})`);

    const probe = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        const panel = document.querySelector('aside.legend details.acceptance-stats-panel');
        const summary = panel ? panel.querySelector('summary') : null;
        if (!panel || !summary) throw new Error('acceptance-stats panel or summary missing');

        const startsCollapsed = panel.open === false;
        const overflowCollapsedPx = Math.max(0, document.documentElement.scrollWidth - window.innerWidth);

        // Track ProseMirror doc steps during expand + refresh (I5: must be 0)
        const view = m.demoState.editor.view;
        let docSteps = 0;
        const origDispatch = view.dispatch.bind(view);
        view.dispatch = (tr) => {
          docSteps += tr.steps.length;
          return origDispatch(tr);
        };

        summary.click();
        await m.demoState.refreshAcceptanceStats();
        const openAfterRefresh = panel.open === true;
        const overflowExpandedPx = Math.max(0, document.documentElement.scrollWidth - window.innerWidth);

        const hasBox = (el) => {
          if (!el) return false;
          const r = el.getBoundingClientRect();
          return r.width > 0 && r.height > 0;
        };

        const section = panel.querySelector('.acceptance-stats');
        const heading = section ? section.querySelector('h3') : null;
        const caption = section ? section.querySelector('.acceptance-stats-caption') : null;
        const rows = section ? Array.from(section.querySelectorAll('tbody tr')) : [];
        const rowTexts = rows.map((tr) => Array.from(tr.querySelectorAll('td')).map((td) => td.textContent || ''));

        const allText = section ? (section.textContent || '') : '';
        const undefinedCount = (allText.match(/\\bundefined\\b/gi) || []).length;

        const styledNodes = section
          ? [section, ...Array.from(section.querySelectorAll('[style]'))].filter((el) => el.hasAttribute('style'))
          : [];
        const inlineColorViolations = styledNodes.length;

        const mutationControlsCount = section
          ? section.querySelectorAll('button, input, select, textarea, form').length
          : -1;

        const directiveRe = /\\b(filler|fluff|cuttable|trim|keep|cut|delete|remove|rewrite|bloat|bloated|verbose|verbosity|wordy|shorten|condense|eliminate|must[_ -]fix|should[_ -](?:cut|trim|delete|remove|rewrite|shorten))\\b/gi;
        const aggregateKeyRe = /\\b(quality_score|overall_score|combined_score|aggregate_score|acceptance_score|composite_score|total_score|overall_quality|document_score|writing_score)\\b/gi;
        const bannedWordRe = /\\b(quality|score|correct|coherence)\\b/gi;

        const clone = section ? section.cloneNode(true) : null;
        if (clone) {
          for (const cap of clone.querySelectorAll('.acceptance-stats-caption')) cap.remove();
        }
        const nonCaptionText = clone ? (clone.textContent || '') : '';
        const bannedTermsCount = (allText.match(directiveRe) || []).length
          + (allText.match(aggregateKeyRe) || []).length
          + (nonCaptionText.match(bannedWordRe) || []).length;

        const stats = m.demoState.lastAcceptanceStats;
        return {
          starts_collapsed: startsCollapsed,
          open_after_refresh: openAfterRefresh,
          section_visible: hasBox(section),
          heading_visible: hasBox(heading),
          caption_visible: hasBox(caption),
          rows_count: rows.length,
          rows_visible_count: rows.filter(hasBox).length,
          row_texts: rowTexts,
          stats_total: stats ? stats.total : -1,
          stats_accept: stats ? stats.accept : -1,
          stats_edit: stats ? stats.edit : -1,
          stats_reject: stats ? stats.reject : -1,
          stats_genres_count: stats && Array.isArray(stats.by_genre) ? stats.by_genre.length : -1,
          prosemirror_doc_steps: docSteps,
          undefined_text_count: undefinedCount,
          inline_colour_styles_count: inlineColorViolations,
          mutation_controls_count: mutationControlsCount,
          banned_i8_d197_terms_count: bannedTermsCount,
          horizontal_overflow_px: Math.max(overflowCollapsedPx, overflowExpandedPx),
        };
      })()
    `);

    const expectedNoise = (error) => (
      /^log: Failed to load resource: the server responded with a status of (404|503) .*\/api\/(sections|placement|moves|support|register|suppressions|settings|genre-selection|analysis\/status|sidecar|recent-files)/.test(error)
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

    const rowsMatch = JSON.stringify(probe.row_texts) === JSON.stringify(EXPECTED_ROWS);
    const statsMatch = probe.stats_total === 5
      && probe.stats_accept === 3
      && probe.stats_edit === 1
      && probe.stats_reject === 1
      && probe.stats_genres_count === 2;
    const boxesOk = probe.section_visible
      && probe.heading_visible
      && probe.caption_visible
      && probe.rows_count === 3
      && probe.rows_visible_count === 3;
    const i3Clean = probe.inline_colour_styles_count === 0;
    const i5Clean = probe.prosemirror_doc_steps === 0 && probe.mutation_controls_count === 0;
    const i8Clean = probe.banned_i8_d197_terms_count === 0;
    const i9Clean = externalUrls.length === 0;

    const passed = probe.starts_collapsed
      && probe.open_after_refresh
      && boxesOk
      && rowsMatch
      && statsMatch
      && probe.undefined_text_count === 0
      && probe.horizontal_overflow_px === 0
      && caseErrors.length === 0
      && i3Clean
      && i5Clean
      && i8Clean
      && i9Clean;

    if (!passed) {
      console.error(`[${tag}] failed probe:`, { probe, rowsMatch, statsMatch, caseErrors, externalUrls });
    }

    return {
      viewport: `${vp.width}x${vp.height}`,
      theme,
      passed,
      starts_collapsed: probe.starts_collapsed,
      open_after_refresh: probe.open_after_refresh,
      section_visible: probe.section_visible,
      rows_count: probe.rows_count,
      rows_visible_count: probe.rows_visible_count,
      rows_match_expected: rowsMatch,
      stats_match_expected: statsMatch,
      stats_total: probe.stats_total,
      stats_genres_count: probe.stats_genres_count,
      prosemirror_doc_steps: probe.prosemirror_doc_steps,
      undefined_text_count: probe.undefined_text_count,
      inline_colour_styles_count: probe.inline_colour_styles_count,
      mutation_controls_count: probe.mutation_controls_count,
      banned_i8_d197_terms_count: probe.banned_i8_d197_terms_count,
      horizontal_overflow_px: probe.horizontal_overflow_px,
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
  }
}

async function main() {
  const outPath = resolve(argValue('--out') ?? DEFAULT_OUT);
  const chromeBin = findChrome();
  if (!chromeBin) throw new Error('Chromium binary not found (set CHROME_BIN or install playwright chromium)');

  const root = mkdtempSync(join(tmpdir(), 'ux05-live-acceptance-stats-'));
  const cases = [];
  try {
    const { cdp, errors } = await connect(chromeBin, 'ux05-live-acceptance-stats-chrome-');
    for (const vp of VIEWPORTS) {
      for (const theme of THEMES) {
        cases.push(await runCase(cdp, errors, root, vp, theme));
      }
    }
  } finally {
    await stopBrowser();
    rmSync(root, { recursive: true, force: true });
  }

  const allPassed = cases.length === 4 && cases.every((c) => c.passed);
  const record = {
    check: 'UX-05-live-acceptance-stats-browser',
    assignment: 'R313/A890',
    provenance: 'LLM-built / synthetic browser verification (provisional)',
    expert_count: 0,
    all_passed: allPassed,
    cases_total: cases.length,
    cases_passed: cases.filter((c) => c.passed).length,
    cases,
  };

  mkdirSync(dirname(outPath), { recursive: true });
  writeFileSync(outPath, `${JSON.stringify(record, null, 2)}\n`);
  console.log(`UX-05 live acceptance-stats browser check: ${record.cases_passed}/${record.cases_total} passed -> ${outPath}`);
  if (!allPassed) {
    console.error(JSON.stringify(cases.filter((c) => !c.passed), null, 2));
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
