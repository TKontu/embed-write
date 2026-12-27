// @ts-check
// BH-05 live docDir wiring & image paste/drop browser verification (R313/A881):
// Verifies in real Headless Chromium across 1440x900 and 390x844 in light and dark themes:
// 1. Live demo serving a synthetic temp Markdown file in <tmpDir>/docs/report.md sets
//    demoState.docDir === <tmpDir>/docs.
// 2. Real browser `paste` with HTML `<p>Keep <img src="file://<tmpDir>/docs/figures/chart.png" alt="Chart"> text</p>`
//    rewrites the path relative to docDir (`![Chart](figures/chart.png)`) with 0 data: URIs.
// 3. Real browser `paste` with HTML `<p>Before <img src="data:image/png;base64,iVBORw0KGgo=" alt="Bad"> after</p>`
//    preserves `Before` and `after` and emits 0 data: URIs.
// 4. Real browser `paste` with Markdown plain-text `![Bad](data:image/png;base64,iVBORw0KGgo=)`
//    emits 0 data: URIs.
// 5. Real browser `drop` with a synthetic DataTransfer containing an image File (without .path)
//    leaves the document unchanged with 0 data: URIs.
// 6. Asserts 0 unexpected console/page errors, 0 px horizontal overflow, I6/I8/I9 dynamically
//    verified (including CDP Network.requestWillBeSent external_requests_count === 0), and writes
//    counts-only JSON to experiments/results/BH-05-image-path-browser.json.
// Developer bench, unwired by design; CI has no browser.
import { copyFileSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { connect, findChrome, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';
import { DEFAULT_DIR, REPO_DIR, startDemoServer } from '../demo/server.js';

const DEFAULT_OUT = join(REPO_DIR, 'experiments', 'results', 'BH-05-image-path-browser.json');
const VIEWPORTS = [
  { name: 'desktop', width: 1440, height: 900 },
  { name: 'mobile', width: 390, height: 844 },
];
const THEMES = ['light', 'dark'];

const INITIAL_REPORT = '# Synthetic BH-05 Report\n\nInitial synthetic paragraph.\n';

/** @param {string} flag */
function argValue(flag) {
  const idx = process.argv.indexOf(flag);
  return idx >= 0 ? process.argv[idx + 1] : undefined;
}

/** @param {string} urlStr */
function isExternalRequestUrl(urlStr) {
  if (!urlStr || /^(about:|data:|blob:|javascript:)/i.test(urlStr)) return false;
  try {
    const u = new URL(urlStr);
    return u.hostname !== '127.0.0.1' && u.hostname !== 'localhost' && u.hostname !== '[::1]';
  } catch {
    return false;
  }
}

/** @param {string} root @param {string} tag */
function prepareCaseFixtures(root, tag) {
  const caseDir = join(root, tag);
  const docsDir = join(caseDir, 'docs');
  mkdirSync(docsDir, { recursive: true });
  writeFileSync(join(docsDir, 'report.md'), INITIAL_REPORT, 'utf8');
  copyFileSync(join(DEFAULT_DIR, 'genre.json'), join(docsDir, 'genre.json'));
  copyFileSync(join(DEFAULT_DIR, 'legend.json'), join(docsDir, 'legend.json'));
  return {
    caseDir,
    docsDir: resolve(docsDir),
    reportPath: resolve(join(docsDir, 'report.md')),
  };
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
 * Run one (viewport, theme) BH-05 image-path browser E2E case in real Headless Chromium.
 * @param {import('../demo/cdp.js').Cdp} cdp
 * @param {string[]} errors
 * @param {string[]} networkUrls
 * @param {string} root
 * @param {{ name: string, width: number, height: number }} vp
 * @param {string} theme
 */
async function runCase(cdp, errors, networkUrls, root, vp, theme) {
  const tag = `${vp.name}-${theme}`;
  const fixtures = prepareCaseFixtures(root, tag);
  const server = await startDemoServer({
    dir: fixtures.docsDir,
    port: 0,
    correctionsDir: join(fixtures.caseDir, 'corr'),
    sectionCorrectionsDir: join(fixtures.caseDir, 'sec'),
  });

  try {
    const errStart = errors.length;
    const netStart = networkUrls.length;

    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: vp.width,
      height: vp.height,
      deviceScaleFactor: 1,
      mobile: vp.width <= 480,
    });
    await cdp.send('Emulation.setEmulatedMedia', {
      features: [{ name: 'prefers-color-scheme', value: theme }],
    });

    const url = `${server.url}?theme=${theme}&watch=0&autosave=0`;
    await cdp.send('Page.navigate', { url });
    await cdp.send('Page.bringToFront');

    await waitFor(cdp, async () => Boolean(await cdp.eval(`
      (async () => {
        if (document.readyState !== 'complete') return false;
        const m = await import('/@app/demo/app.js');
        return Boolean(m.demoState?.editor?.view && m.demoState.sample === 'report.md');
      })()
    `)), `initial report.md ready (${tag})`);

    const result = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        const ed = m.demoState.editor;
        const view = ed.view;
        const expectedDocDir = ${JSON.stringify(fixtures.docsDir)};
        const docDirMatches = m.demoState.docDir === expectedDocDir;
        const overflowInitialPx = Math.max(0, document.documentElement.scrollWidth - window.innerWidth);

        const countDataUris = (md) => (md.match(/data:/gi) ?? []).length;

        const focusEnd = () => {
          view.dom.focus();
          const endPos = Math.max(1, view.state.doc.content.size - 1);
          const sel = view.state.selection.constructor.near(view.state.doc.resolve(endPos));
          view.dispatch(view.state.tr.setSelection(sel));
        };

        const dispatchPaste = (items) => {
          focusEnd();
          const dt = new DataTransfer();
          for (const [type, val] of Object.entries(items)) {
            dt.setData(type, val);
          }
          const ev = new ClipboardEvent('paste', {
            bubbles: true,
            cancelable: true,
            clipboardData: dt,
          });
          view.dom.dispatchEvent(ev);
        };

        // 1. HTML paste with file://<tmpDir>/docs/figures/chart.png -> relative rewrite
        dispatchPaste({
          'text/html': '<p>Keep <img src="file://' + expectedDocDir + '/figures/chart.png" alt="Chart"> text</p>',
        });
        const mdAfterRelPaste = ed.getMarkdown();
        const relRewriteOk = mdAfterRelPaste.includes('![Chart](figures/chart.png)') && countDataUris(mdAfterRelPaste) === 0;
        const overflowAfterStep1 = Math.max(0, document.documentElement.scrollWidth - window.innerWidth);

        // 2. HTML paste with data:image/png;base64,... -> keep Before & after, 0 data: URIs
        dispatchPaste({
          'text/html': '<p>Before <img src="data:image/png;base64,iVBORw0KGgo=" alt="Bad"> after</p>',
        });
        const mdAfterHtmlDataPaste = ed.getMarkdown();
        const htmlDataStrippedOk = mdAfterHtmlDataPaste.includes('Before')
          && mdAfterHtmlDataPaste.includes('after')
          && countDataUris(mdAfterHtmlDataPaste) === 0;
        const overflowAfterStep2 = Math.max(0, document.documentElement.scrollWidth - window.innerWidth);

        // 3. Markdown plain-text paste with data:image/png;base64,... -> 0 data: URIs
        dispatchPaste({
          'text/plain': '![Bad](data:image/png;base64,iVBORw0KGgo=)',
        });
        const mdAfterMdDataPaste = ed.getMarkdown();
        const mdDataStrippedOk = countDataUris(mdAfterMdDataPaste) === 0;
        const overflowAfterStep3 = Math.max(0, document.documentElement.scrollWidth - window.innerWidth);

        // 4. Drop event with synthetic DataTransfer containing image File (without .path) -> unchanged, 0 data: URIs
        const mdBeforeDrop = ed.getMarkdown();
        focusEnd();
        const dropDt = new DataTransfer();
        const fakePng = new File([new Uint8Array([137, 80, 78, 71])], 'dropped.png', { type: 'image/png' });
        dropDt.items.add(fakePng);
        const rect = view.dom.getBoundingClientRect();
        const dropEv = new DragEvent('drop', {
          bubbles: true,
          cancelable: true,
          dataTransfer: dropDt,
          clientX: Math.round(rect.left + 20),
          clientY: Math.round(rect.top + 20),
        });
        view.dom.dispatchEvent(dropEv);
        const mdAfterDrop = ed.getMarkdown();
        const dropNoPathUnchangedOk = mdAfterDrop === mdBeforeDrop && countDataUris(mdAfterDrop) === 0;
        const overflowAfterStep4 = Math.max(0, document.documentElement.scrollWidth - window.innerWidth);

        // Dynamic I6/I8 checks on visible workbench controls
        const statusText = document.getElementById('status')?.textContent ?? '';
        const warningText = document.getElementById('doc-warning')?.textContent ?? '';
        const i8Clean = !/quality|score|coherence|correct/i.test(statusText + ' ' + warningText);
        const liveStatusEl = document.getElementById('live-analysis-status');
        const i6Clean = !liveStatusEl || liveStatusEl.hidden || !/enabled/i.test(liveStatusEl.textContent ?? '');

        return {
          docDirMatches,
          relRewriteOk,
          htmlDataStrippedOk,
          mdDataStrippedOk,
          dropNoPathUnchangedOk,
          dataUriCountFinal: countDataUris(mdAfterDrop),
          maxOverflowPx: Math.max(
            overflowInitialPx,
            overflowAfterStep1,
            overflowAfterStep2,
            overflowAfterStep3,
            overflowAfterStep4,
          ),
          i6Clean,
          i8Clean,
        };
      })()
    `);

    // Allow any async image/network logs to settle before inspecting errors
    await cdp.eval('new Promise((r) => setTimeout(r, 120))');

    const caseUrls = networkUrls.slice(netStart);
    const externalRequestsCount = caseUrls.filter(isExternalRequestUrl).length;
    const i9Clean = externalRequestsCount === 0;

    const expectedNoise = (error) => (
      /^log: Failed to load resource: the server responded with a status of (404|503) .*\/api\/(sections|placement|moves|support|register|suppressions|settings|genre-selection|analysis\/status|sidecar|recent-files|edit-log)/.test(error)
      || /^log: Failed to load resource: the server responded with a status of 404 .*\/figures\/chart\.png/.test(error)
    );
    const caseErrors = errors.slice(errStart).filter((e) => !expectedNoise(e));
    if (caseErrors.length > 0) {
      console.error(`[${tag}] unexpected errors:`, caseErrors);
    }

    const passed = caseErrors.length === 0
      && result.maxOverflowPx === 0
      && result.docDirMatches
      && result.relRewriteOk
      && result.htmlDataStrippedOk
      && result.mdDataStrippedOk
      && result.dropNoPathUnchangedOk
      && result.dataUriCountFinal === 0
      && result.i6Clean
      && result.i8Clean
      && i9Clean;

    return {
      viewport: `${vp.width}x${vp.height}`,
      theme,
      passed,
      console_or_page_errors_count: caseErrors.length,
      horizontal_overflow_px: result.maxOverflowPx,
      doc_dir_matches: result.docDirMatches,
      html_file_uri_relative_rewrite_ok: result.relRewriteOk,
      html_data_uri_stripped_ok: result.htmlDataStrippedOk,
      markdown_data_uri_stripped_ok: result.mdDataStrippedOk,
      drop_no_path_unchanged_ok: result.dropNoPathUnchangedOk,
      data_uri_count_final: result.dataUriCountFinal,
      network_requests_count: caseUrls.length,
      external_requests_count: externalRequestsCount,
      i6_clean: result.i6Clean,
      i8_clean: result.i8Clean,
      i9_clean: i9Clean,
    };
  } finally {
    await server.close();
  }
}

async function main() {
  const outPath = resolve(argValue('--out') ?? DEFAULT_OUT);
  const chromeBin = findChrome();
  if (!chromeBin) throw new Error('Chromium binary not found (set CHROME_BIN or install playwright chromium)');

  const root = mkdtempSync(join(tmpdir(), 'bh05-image-path-browser-'));
  const cases = [];
  /** @type {string[]} */
  const networkUrls = [];

  try {
    const { cdp, errors } = await connect(chromeBin, 'bh05-image-path-chrome-');
    await cdp.send('Network.enable');
    cdp.listeners.push((method, params) => {
      if (method === 'Network.requestWillBeSent' && typeof params?.request?.url === 'string') {
        networkUrls.push(params.request.url);
      }
    });

    for (const vp of VIEWPORTS) {
      for (const theme of THEMES) {
        cases.push(await runCase(cdp, errors, networkUrls, root, vp, theme));
      }
    }
  } finally {
    await stopBrowser();
    rmSync(root, { recursive: true, force: true });
  }

  const allPassed = cases.length === 4 && cases.every((c) => c.passed);
  const record = {
    check: 'BH-05-image-path-browser',
    assignment: 'R313/A881',
    all_passed: allPassed,
    cases_total: cases.length,
    cases_passed: cases.filter((c) => c.passed).length,
    cases,
  };

  mkdirSync(dirname(outPath), { recursive: true });
  writeFileSync(outPath, `${JSON.stringify(record, null, 2)}\n`);
  console.log(`BH-05 image-path browser check: ${record.cases_passed}/${record.cases_total} passed -> ${outPath}`);
  if (!allPassed) {
    console.error(JSON.stringify(cases.filter((c) => !c.passed), null, 2));
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
