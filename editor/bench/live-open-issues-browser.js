// @ts-check
// OV-03 live open issues browser verification (R313/A826):
// Verifies in real headless Chromium across 1440x900 and 390x844 in light and dark themes:
// 1. Live mode (/api/analysis/batch via loopback mock /v1/batch) returning moves + support
//    (candidates: [] on one block, candidates: [...] on another) + register (feature: "passive voice")
//    renders clickable unsupported-claim and off-register buttons in .issues-mount > .issues and
//    omits the supported claim.
// 2. Clicking each live issue button selects the target block, reveals it clear of the sticky top
//    bar, and dispatches 0 ProseMirror doc steps (document text unchanged).
// 3. Static mode (analysisUrl: null) is unchanged (no unsupported-claim or off-register items).
// 4. 0 console/page errors and 0 horizontal overflow across all viewport/theme combinations.
// Developer bench, unwired by design; CI has no browser.
import { createServer } from 'node:http';
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { connect, findChrome, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';
import { DEFAULT_DIR, REPO_DIR, startServer } from '../demo/server.js';

const OUT_FILE = join(REPO_DIR, 'experiments', 'results', 'OV-03-live-open-issues-browser.json');
const VIEWPORTS = [
  { name: 'desktop', width: 1440, height: 900 },
  { name: 'mobile', width: 390, height: 844 },
];
const THEMES = ['light', 'dark'];

/**
 * Synthetic LLM-built markdown with enough paragraphs to require scrolling on both desktop and mobile.
 */
function buildSyntheticMarkdown() {
  const filler = 'Synthetic placeholder paragraph text describing a structured study method and result sequence in neutral prose. '.repeat(6).trim();
  const blocks = ['# Synthetic Live Open Issues Check'];
  for (let i = 1; i <= 18; i += 1) {
    blocks.push(`Block ${i}. ${filler}`);
  }
  return `${blocks.join('\n\n')}\n`;
}

/**
 * Start a loopback HTTP server implementing POST /v1/batch for live analysis verification.
 * Emits moves for blocks 0..18, an unsupported claim (candidates: []) on block 12,
 * a supported claim (candidates: [{ node_id: block 1, similarity: 0.86 }]) on block 14,
 * and an off-register passage ("passive voice") on block 16.
 */
async function startMockAnalysisServer() {
  const server = createServer((req, reply) => {
    if (req.method === 'POST' && req.url === '/v1/batch') {
      let body = '';
      req.setEncoding('utf8');
      req.on('data', (chunk) => { body += chunk; });
      req.on('end', () => {
        const parsed = JSON.parse(body || '{}');
        const items = Array.isArray(parsed) ? parsed : (Array.isArray(parsed.items) ? parsed.items : []);
        const moveCycle = ['context', 'gap', 'method', 'finding'];
        const results = items.map((item, idx) => {
          const signals = [
            {
              node_id: item.node_id,
              kind: 'move',
              level: 'paragraph',
              value: moveCycle[idx % moveCycle.length],
              confidence: 0.88,
              method_ref: 'fast/move',
              layer: 'provisional',
            },
          ];
          if (idx === 12) {
            signals.push({
              node_id: item.node_id,
              kind: 'support',
              level: 'paragraph',
              value: { candidates: [] },
              confidence: 0.74,
              method_ref: 'sup/v1',
              layer: 'provisional',
            });
          }
          if (idx === 14 && items[1]) {
            signals.push({
              node_id: item.node_id,
              kind: 'support',
              level: 'paragraph',
              value: { candidates: [{ node_id: items[1].node_id, similarity: 0.86 }] },
              confidence: 0.86,
              method_ref: 'sup/v1',
              layer: 'confirmed',
            });
          }
          if (idx === 16) {
            signals.push({
              node_id: item.node_id,
              kind: 'register',
              level: 'paragraph',
              value: { feature: 'passive voice' },
              confidence: 0.79,
              method_ref: 'reg/v1',
              layer: 'provisional',
            });
          }
          return { id: item.node_id, signals };
        });
        reply.writeHead(200, { 'content-type': 'application/json' });
        reply.end(JSON.stringify({ results }));
      });
      return;
    }
    reply.writeHead(404, { 'content-type': 'application/json' });
    reply.end(JSON.stringify({ error: 'not found' }));
  });
  await new Promise((resolveListen) => server.listen(0, '127.0.0.1', resolveListen));
  const addr = server.address();
  const port = typeof addr === 'object' && addr ? addr.port : 0;
  return {
    url: `http://127.0.0.1:${port}`,
    close: () => new Promise((resolveClose) => server.close(() => resolveClose(undefined))),
  };
}

/**
 * Prepare a temporary sample directory with synthetic markdown, moves, support, and register sidecars.
 */
function prepareSampleDir() {
  const root = mkdtempSync(join(tmpdir(), 'ov03-live-issues-'));
  const dir = join(root, 'samples');
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, 'sample.md'), buildSyntheticMarkdown());
  // Static sidecar moves: leave block 4 unlabeled so static mode has a known issue to compare
  const staticMoves = [
    { block: 0, move: 'context' },
    { block: 1, move: 'gap' },
    { block: 2, move: 'method' },
    { block: 3, move: 'finding' },
  ];
  writeFileSync(join(dir, 'sample.moves.json'), JSON.stringify(staticMoves));
  // Static support/register sidecars present to prove static mode does NOT emit live open issues (I6)
  writeFileSync(join(dir, 'sample.support.json'), JSON.stringify([{ block: 12, candidates: [] }]));
  writeFileSync(join(dir, 'sample.register.json'), JSON.stringify([{ block: 16, feature: 'passive voice' }]));
  copyFileSync(join(DEFAULT_DIR, 'genre.json'), join(dir, 'genre.json'));
  copyFileSync(join(DEFAULT_DIR, 'legend.json'), join(dir, 'legend.json'));
  return { root, dir };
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
 * Run one (viewport, theme, mode) check in the connected CDP session.
 * @param {import('../demo/cdp.js').Cdp} cdp
 * @param {string[]} errors
 * @param {string} baseUrl
 * @param {{ name: string, width: number, height: number }} vp
 * @param {string} theme
 * @param {'live' | 'static'} mode
 */
async function runCase(cdp, errors, baseUrl, vp, theme, mode) {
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
  const url = `${baseUrl}?theme=${theme}&watch=0&autosave=0`;
  await cdp.send('Page.navigate', { url });
  await waitFor(cdp, async () => Boolean(await cdp.eval(`
    (async () => {
      if (document.readyState !== 'complete') return false;
      const m = await import('/@app/demo/app.js');
      return Boolean(m.demoState?.editor?.view && document.querySelector('.issues-mount > .issues'));
    })()
  `)), `editor and issues mount (${mode} ${vp.name} ${theme})`);

  if (mode === 'live') {
    await waitFor(cdp, async () => Boolean(await cdp.eval(`
      Boolean(
        document.querySelector('.issues-mount > .issues > li[data-kind="unsupported-claim"] > button')
        && document.querySelector('.issues-mount > .issues > li[data-kind="off-register"] > button')
      )
    `)), `live open issues rendered (${vp.name} ${theme})`);
  } else {
    // Allow any async settle in static mode
    await cdp.eval('new Promise((r) => setTimeout(r, 150))');
  }

  const result = await cdp.eval(`
    (async () => {
      const m = await import('/@app/demo/app.js');
      const editor = m.demoState.editor;
      const view = editor.view;
      const beforeMd = editor.getMarkdown();
      const horizontalOverflowPx = Math.max(0, document.documentElement.scrollWidth - window.innerWidth);
      const issues = [...document.querySelectorAll('.issues-mount > .issues > li')].map((li) => ({
        kind: li.getAttribute('data-kind'),
        block: li.querySelector('button')?.getAttribute('data-block') ?? null,
        text: li.querySelector('button')?.textContent ?? li.textContent,
      }));

      const blockStartPos = (index) => {
        let pos = 0;
        for (let i = 0; i < index; i += 1) pos += view.state.doc.child(i).nodeSize;
        return pos;
      };

      const steps = [];
      const origDispatch = view.dispatch.bind(view);
      view.dispatch = (tr) => {
        steps.push(tr.steps.length);
        return origDispatch(tr);
      };

      const clickAndCheck = async (selector, expectedBlock) => {
        window.scrollTo(0, 0);
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        const btn = document.querySelector(selector);
        if (!btn) return { found: false };
        btn.click();
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        const selectedBlock = view.state.doc.resolve(view.state.selection.from).index(0);
        const barBottom = document.querySelector('header.bar')?.getBoundingClientRect().bottom ?? 0;
        const dom = view.nodeDOM(blockStartPos(expectedBlock));
        const rect = dom instanceof Element ? dom.getBoundingClientRect() : null;
        return {
          found: true,
          selectedBlock,
          clearOfHeader: rect ? rect.top >= barBottom - 1 : false,
          inViewport: rect ? rect.top < window.innerHeight && rect.bottom > barBottom : false,
          barBottom: Math.round(barBottom),
          blockTop: rect ? Math.round(rect.top) : null,
        };
      };

      let clicks = null;
      if (${JSON.stringify(mode)} === 'live') {
        const unsupportedClick = await clickAndCheck('.issues-mount > .issues > li[data-kind="unsupported-claim"] > button', 12);
        const offRegisterClick = await clickAndCheck('.issues-mount > .issues > li[data-kind="off-register"] > button', 16);
        clicks = { unsupported: unsupportedClick, offRegister: offRegisterClick };
      }

      const afterMd = editor.getMarkdown();
      return {
        horizontalOverflowPx,
        issues,
        clicks,
        docStepsTotal: steps.reduce((a, b) => a + b, 0),
        txCount: steps.length,
        docUnchanged: beforeMd === afterMd,
      };
    })()
  `);

  const expected404 = (error) => /^log: Failed to load resource: the server responded with a status of 404 .*\/api\/(sections|placement)\/sample\.md$/.test(error);
  const caseErrors = errors.slice(errStart).filter((e) => !expected404(e));
  const issues = result.issues;
  const hasUnsupported12 = issues.some((i) => i.kind === 'unsupported-claim' && i.block === '12' && i.text === 'Unsupported claim');
  const hasSupported14 = issues.some((i) => i.kind === 'unsupported-claim' && i.block === '14');
  const hasOffRegister16 = issues.some((i) => i.kind === 'off-register' && i.block === '16' && i.text === 'Off-register passage: passive voice');

  let passed = caseErrors.length === 0 && result.horizontalOverflowPx === 0 && result.docUnchanged && result.docStepsTotal === 0;
  if (mode === 'live') {
    passed = passed
      && hasUnsupported12
      && !hasSupported14
      && hasOffRegister16
      && result.clicks?.unsupported?.found === true
      && result.clicks?.unsupported?.selectedBlock === 12
      && result.clicks?.unsupported?.clearOfHeader === true
      && result.clicks?.unsupported?.inViewport === true
      && result.clicks?.offRegister?.found === true
      && result.clicks?.offRegister?.selectedBlock === 16
      && result.clicks?.offRegister?.clearOfHeader === true
      && result.clicks?.offRegister?.inViewport === true;
  } else {
    passed = passed
      && !issues.some((i) => i.kind === 'unsupported-claim')
      && !issues.some((i) => i.kind === 'off-register')
      && issues.some((i) => i.kind === 'unlabeled');
  }

  return {
    mode,
    viewport: `${vp.width}x${vp.height}`,
    theme,
    passed,
    console_or_page_errors: caseErrors,
    horizontal_overflow_px: result.horizontalOverflowPx,
    issue_kinds: issues.map((i) => ({ kind: i.kind, block: i.block })),
    has_unsupported_block_12: hasUnsupported12,
    omits_supported_block_14: !hasSupported14,
    has_off_register_block_16: hasOffRegister16,
    clicks: result.clicks,
    doc_steps_total: result.docStepsTotal,
    doc_unchanged: result.docUnchanged,
  };
}

async function main() {
  const chromeBin = findChrome();
  if (!chromeBin) throw new Error('Chromium binary not found (set CHROME_BIN or install playwright chromium)');

  const { root, dir } = prepareSampleDir();
  const mockAnalysis = await startMockAnalysisServer();
  const liveServer = await startServer({
    dir,
    port: 0,
    analysisUrl: mockAnalysis.url,
    correctionsDir: join(root, 'corr-live'),
    sectionCorrectionsDir: join(root, 'sec-live'),
  });
  const staticServer = await startServer({
    dir,
    port: 0,
    analysisUrl: null,
    correctionsDir: join(root, 'corr-static'),
    sectionCorrectionsDir: join(root, 'sec-static'),
  });

  const cases = [];
  try {
    const { cdp, errors } = await connect(chromeBin, 'ov03-live-issues-chrome-');
    for (const vp of VIEWPORTS) {
      for (const theme of THEMES) {
        cases.push(await runCase(cdp, errors, liveServer.url, vp, theme, 'live'));
      }
    }
    // Verify static mode unchanged in both viewports (light & dark)
    for (const vp of VIEWPORTS) {
      for (const theme of THEMES) {
        cases.push(await runCase(cdp, errors, staticServer.url, vp, theme, 'static'));
      }
    }
  } finally {
    await stopBrowser();
    await liveServer.close();
    await staticServer.close();
    await mockAnalysis.close();
    removeDir(root);
  }

  const allPassed = cases.length === 8 && cases.every((c) => c.passed);
  const record = {
    check: 'OV-03-live-open-issues-browser',
    assignment: 'R313/A826',
    all_passed: allPassed,
    cases_total: cases.length,
    cases_passed: cases.filter((c) => c.passed).length,
    cases,
  };

  mkdirSync(join(REPO_DIR, 'experiments', 'results'), { recursive: true });
  writeFileSync(OUT_FILE, `${JSON.stringify(record, null, 2)}\n`);
  console.log(`OV-03 live open issues browser check: ${record.cases_passed}/${record.cases_total} passed -> ${OUT_FILE}`);
  if (!allPassed) {
    console.error(JSON.stringify(cases.filter((c) => !c.passed), null, 2));
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
