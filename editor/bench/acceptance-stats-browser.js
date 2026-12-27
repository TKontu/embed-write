// @ts-check
// UX-05 local acceptance statistics UI real-browser E2E bench (R313/A889):
// Verifies editor/src/acceptance-stats.js in real Headless Chromium across 4 cases
// (light/dark x 1440x900 & 390x844):
// - Ephemeral loopback HTTP server (127.0.0.1, port 0) serving acceptance-stats.js and a
//   minimal HTML harness mounting both an empty state (total=0) and a populated 3-genre state.
// - Non-zero bounding boxes for .acceptance-stats, heading, empty-state message, populated
//   table rows, and caption.
// - 0 "undefined" text, 0 inline colour styles (I3), 0 mutation controls (I5), 0 banned
//   I8/D-197 terms, 0 px horizontal overflow, 0 console/page errors, external_requests_count=0 (I9).
// - Writes counts-only JSON to experiments/results/UX-05-acceptance-stats-browser.json.
// Developer bench, unwired from CI by design (CI has no browser).
import { createServer } from 'node:http';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { connect, findChrome, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';

const REPO_DIR = resolve(fileURLToPath(new URL('../..', import.meta.url)));
const DEFAULT_OUT = join(REPO_DIR, 'experiments', 'results', 'UX-05-acceptance-stats-browser.json');
const MODULE_PATH = join(REPO_DIR, 'editor', 'src', 'acceptance-stats.js');

const VIEWPORTS = [
  { name: 'desktop', width: 1440, height: 900 },
  { name: 'mobile', width: 390, height: 844 },
];
const THEMES = ['light', 'dark'];

const HARNESS_HTML = `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <link rel="icon" href="data:," />
  <title>UX-05 Local Acceptance Statistics Harness</title>
  <style>
    :root {
      color-scheme: light dark;
      --bg: #ffffff;
      --fg: #1b1f23;
      --muted: #57606a;
      --border: #d0d7de;
      --surface: #f6f8fa;
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --bg: #0d1117;
        --fg: #e6edf3;
        --muted: #8b949e;
        --border: #30363d;
        --surface: #161b22;
      }
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 16px;
      background: var(--bg);
      color: var(--fg);
      font: 14px/1.45 system-ui, -apple-system, sans-serif;
    }
    main {
      max-width: 720px;
      margin: 0 auto;
      display: grid;
      gap: 20px;
    }
    .acceptance-stats {
      border: 1px solid var(--border);
      background: var(--surface);
      border-radius: 6px;
      padding: 12px;
      max-width: 100%;
    }
    .acceptance-stats h3 {
      margin: 0 0 8px;
      font-size: 15px;
    }
    .acceptance-stats-empty,
    .acceptance-stats-caption {
      margin: 6px 0;
      color: var(--muted);
      font-size: 13px;
    }
    .acceptance-stats-table {
      width: 100%;
      border-collapse: collapse;
      table-layout: fixed;
      font-size: 12px;
    }
    .acceptance-stats-table th,
    .acceptance-stats-table td {
      border-bottom: 1px solid var(--border);
      padding: 5px 4px;
      text-align: left;
      overflow-wrap: anywhere;
    }
    .acceptance-stats-all td {
      font-weight: 600;
    }
  </style>
</head>
<body>
  <main>
    <div id="mount-empty"></div>
    <div id="mount-populated"></div>
  </main>
  <script type="module">
    import {
      computeAcceptanceStats,
      formatAcceptanceStats,
      renderAcceptanceStats,
    } from '/acceptance-stats.js';

    const emptyStats = computeAcceptanceStats([]);
    const populatedStats = computeAcceptanceStats([
      { genre: 'paper', action: 'accept' },
      { genre: 'paper', action: 'accept' },
      { genre: 'paper', action: 'edit' },
      { genre: 'paper', action: 'reject' },
      { genre: 'grant', action: 'accept' },
      { genre: 'grant', action: 'reject' },
      { genre: 'memo', action: 'edit' },
      { genre: 'memo', action: 'reject' },
      { genre: 'memo', action: 'accept' },
    ]);

    document.getElementById('mount-empty').appendChild(renderAcceptanceStats(document, emptyStats));
    document.getElementById('mount-populated').appendChild(renderAcceptanceStats(document, populatedStats));

    window.__ux05Ready = {
      emptyFormattedLines: formatAcceptanceStats(emptyStats).split('\\n').length,
      populatedFormattedLines: formatAcceptanceStats(populatedStats).split('\\n').length,
      populatedGenresCount: populatedStats.by_genre.length,
    };
  </script>
</body>
</html>
`;

/** @param {string} flag */
function argValue(flag) {
  const idx = process.argv.indexOf(flag);
  return idx >= 0 ? process.argv[idx + 1] : undefined;
}

function startHarnessServer() {
  const moduleSource = readFileSync(MODULE_PATH, 'utf8');
  return new Promise((resolveStart, rejectStart) => {
    const server = createServer((req, resHttp) => {
      const path = (req.url ?? '/').split('?')[0];
      if (path === '/' || path === '/index.html') {
        resHttp.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
        resHttp.end(HARNESS_HTML);
        return;
      }
      if (path === '/acceptance-stats.js') {
        resHttp.writeHead(200, { 'Content-Type': 'application/javascript; charset=utf-8' });
        resHttp.end(moduleSource);
        return;
      }
      if (path === '/favicon.ico') {
        resHttp.writeHead(204);
        resHttp.end();
        return;
      }
      resHttp.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
      resHttp.end('Not found');
    });
    server.once('error', rejectStart);
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      if (!addr || typeof addr === 'string') {
        rejectStart(new Error('Failed to bind ephemeral loopback port'));
        return;
      }
      resolveStart({
        url: `http://127.0.0.1:${addr.port}/`,
        close: () => new Promise((r) => server.close(() => r(undefined))),
      });
    });
  });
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
 * Run one (viewport, theme) UX-05 acceptance-stats case in real Headless Chromium.
 * @param {import('../demo/cdp.js').Cdp} cdp
 * @param {string[]} errors
 * @param {string} url
 * @param {{ name: string, width: number, height: number }} vp
 * @param {string} theme
 */
async function runCase(cdp, errors, url, vp, theme) {
  const tag = `${vp.name}-${theme}`;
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

    await cdp.send('Page.navigate', { url: `${url}?theme=${theme}&vp=${vp.name}` });
    await cdp.send('Page.bringToFront');

    await waitFor(
      cdp,
      async () => Boolean(await cdp.eval('document.readyState === "complete" && Boolean(window.__ux05Ready)')),
      `ux05 harness ready (${tag})`,
    );

    const probe = await cdp.eval(`(() => {
      const hasBox = (el) => {
        if (!el) return false;
        const r = el.getBoundingClientRect();
        return r.width > 0 && r.height > 0;
      };
      const emptyRoot = document.querySelector('#mount-empty .acceptance-stats');
      const popRoot = document.querySelector('#mount-populated .acceptance-stats');
      const sections = Array.from(document.querySelectorAll('.acceptance-stats'));
      const headings = Array.from(document.querySelectorAll('.acceptance-stats h3'));
      const emptyMsgs = Array.from(document.querySelectorAll('#mount-empty .acceptance-stats-empty'));
      const popRows = Array.from(document.querySelectorAll('#mount-populated tbody tr'));
      const captions = Array.from(document.querySelectorAll('.acceptance-stats-caption'));

      const allText = sections.map((s) => s.textContent || '').join('\\n');
      const undefinedMatches = (allText.match(/\\bundefined\\b/gi) || []).length;

      const styledNodes = Array.from(document.querySelectorAll('.acceptance-stats, .acceptance-stats [style]'))
        .filter((el) => el.hasAttribute('style'));
      const inlineColorViolations = styledNodes.filter((el) => {
        const s = (el.getAttribute('style') || '').toLowerCase();
        return /color|background|rgb|hsl|#[0-9a-f]/i.test(s) || s.trim().length > 0;
      }).length;

      const mutationControlsCount = document.querySelectorAll(
        '.acceptance-stats button, .acceptance-stats input, .acceptance-stats select, .acceptance-stats textarea, .acceptance-stats form'
      ).length;

      const directiveRe = /\\b(filler|fluff|cuttable|trim|keep|cut|delete|remove|rewrite|bloat|bloated|verbose|verbosity|wordy|shorten|condense|eliminate|must[_ -]fix|should[_ -](?:cut|trim|delete|remove|rewrite|shorten))\\b/gi;
      const aggregateKeyRe = /\\b(quality_score|overall_score|combined_score|aggregate_score|acceptance_score|composite_score|total_score|overall_quality|document_score|writing_score)\\b/gi;
      const bannedWordRe = /\\b(quality|score|correct|coherence)\\b/gi;

      const nonCaptionText = sections.map((s) => {
        const clone = s.cloneNode(true);
        for (const cap of clone.querySelectorAll('.acceptance-stats-caption')) cap.remove();
        return clone.textContent || '';
      }).join('\\n');

      const bannedTermsCount = (allText.match(directiveRe) || []).length
        + (allText.match(aggregateKeyRe) || []).length
        + (nonCaptionText.match(bannedWordRe) || []).length;

      const overflowPx = Math.max(0, document.documentElement.scrollWidth - window.innerWidth);

      return {
        sections_count: sections.length,
        sections_visible_count: sections.filter(hasBox).length,
        headings_visible_count: headings.filter(hasBox).length,
        empty_message_visible_count: emptyMsgs.filter(hasBox).length,
        populated_rows_count: popRows.length,
        populated_rows_visible_count: popRows.filter(hasBox).length,
        captions_visible_count: captions.filter(hasBox).length,
        empty_section_present: Boolean(emptyRoot),
        populated_section_present: Boolean(popRoot),
        undefined_text_count: undefinedMatches,
        inline_colour_styles_count: inlineColorViolations,
        mutation_controls_count: mutationControlsCount,
        banned_i8_d197_terms_count: bannedTermsCount,
        horizontal_overflow_px: overflowPx,
      };
    })()`);

    const caseErrors = errors.slice(errStart);
    const externalUrls = requestedUrls.filter((u) => {
      if (u.startsWith('data:') || u.startsWith('blob:') || u.startsWith('about:')) return false;
      try {
        const parsed = new URL(u);
        return parsed.hostname !== '127.0.0.1' && parsed.hostname !== 'localhost';
      } catch {
        return true;
      }
    });

    const boxesOk = probe.sections_count === 2
      && probe.sections_visible_count === 2
      && probe.headings_visible_count === 2
      && probe.empty_message_visible_count === 1
      && probe.populated_rows_count === 4
      && probe.populated_rows_visible_count === 4
      && probe.captions_visible_count === 2;

    const i3Clean = probe.inline_colour_styles_count === 0;
    const i5Clean = probe.mutation_controls_count === 0;
    const i8Clean = probe.banned_i8_d197_terms_count === 0;
    const i9Clean = externalUrls.length === 0;

    const passed = boxesOk
      && probe.undefined_text_count === 0
      && probe.horizontal_overflow_px === 0
      && caseErrors.length === 0
      && i3Clean
      && i5Clean
      && i8Clean
      && i9Clean;

    if (!passed) {
      console.error(`[${tag}] failed probe:`, { probe, caseErrors, externalUrls });
    }

    return {
      viewport: `${vp.width}x${vp.height}`,
      theme,
      passed,
      sections_visible_count: probe.sections_visible_count,
      headings_visible_count: probe.headings_visible_count,
      empty_message_visible_count: probe.empty_message_visible_count,
      populated_rows_visible_count: probe.populated_rows_visible_count,
      captions_visible_count: probe.captions_visible_count,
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
  }
}

async function main() {
  const outPath = resolve(argValue('--out') ?? DEFAULT_OUT);
  const chromeBin = findChrome();
  if (!chromeBin) throw new Error('Chromium binary not found (set CHROME_BIN or install playwright chromium)');

  const server = await startHarnessServer();
  const cases = [];
  try {
    const { cdp, errors } = await connect(chromeBin, 'ux05-acceptance-stats-chrome-');
    for (const vp of VIEWPORTS) {
      for (const theme of THEMES) {
        cases.push(await runCase(cdp, errors, server.url, vp, theme));
      }
    }
  } finally {
    await stopBrowser();
    await server.close();
  }

  const allPassed = cases.length === 4 && cases.every((c) => c.passed);
  const record = {
    check: 'UX-05-acceptance-stats-browser',
    assignment: 'R313/A889',
    all_passed: allPassed,
    cases_total: cases.length,
    cases_passed: cases.filter((c) => c.passed).length,
    cases,
  };

  mkdirSync(dirname(outPath), { recursive: true });
  writeFileSync(outPath, `${JSON.stringify(record, null, 2)}\n`);
  console.log(`UX-05 acceptance-stats browser check: ${record.cases_passed}/${record.cases_total} passed -> ${outPath}`);
  if (!allPassed) {
    console.error(JSON.stringify(cases.filter((c) => !c.passed), null, 2));
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
