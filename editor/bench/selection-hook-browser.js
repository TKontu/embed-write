// @ts-check
// IA-04 selection hook live wiring browser verification (R313/A872):
// Verifies in real Headless Chromium across 1440x900 and 390x844 in light and dark themes:
// 1. Live workbench loads synthetic Markdown with loopback mock /v1/batch signals
//    (redundancy G-04 default-ON; move default-OFF per I6).
// 2. Selecting a passage overlapping the redundancy signal enables #propose-rewrite-btn and
//    lists the signal in #selection-signals-list (plain D-197 label, zero I8 score wording).
// 3. Clicking #propose-rewrite-btn displays the G-02-gated status message with 0 ProseMirror
//    doc steps and 0 unexpected network requests (I6/I9).
// 4. Collapsing selection disables #propose-rewrite-btn and clears passage signals.
// 5. Toggling source view (Ctrl+Shift+M) disables #propose-rewrite-btn; toggling back restores it.
// 6. 0 ProseMirror doc steps, doc_unchanged: true, 0 console/page errors, 0 px horizontal overflow,
//    I3/I6/I8/I9 clean.
// Developer bench, unwired by design; CI has no browser.
import { createServer } from 'node:http';
import { copyFileSync, mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { connect, findChrome, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';
import { DEFAULT_DIR, REPO_DIR, startServer } from '../demo/server.js';

const DEFAULT_OUT = join(REPO_DIR, 'experiments', 'results', 'IA-04-selection-hook-browser.json');
const VIEWPORTS = [
  { name: 'desktop', width: 1440, height: 900 },
  { name: 'mobile', width: 390, height: 844 },
];
const THEMES = ['light', 'dark'];

/** @param {string} flag */
function argValue(flag) {
  const idx = process.argv.indexOf(flag);
  return idx >= 0 ? process.argv[idx + 1] : undefined;
}

/**
 * Synthetic LLM-built markdown with distinct paragraphs for selection testing.
 */
function buildSyntheticMarkdown() {
  return [
    '# Synthetic Selection Hook Check',
    '',
    'First synthetic paragraph describes the baseline measurement protocol in neutral prose.',
    '',
    'Second synthetic paragraph repeats the baseline measurement protocol for paired inspection.',
    '',
    'Third synthetic paragraph records the observation window without overlapping signals.',
  ].join('\n') + '\n';
}

/**
 * Start a loopback HTTP server implementing POST /v1/batch and GET /v1/debug.
 * Emits ONLY redundancy (G-04 default-ON); move is omitted (default-OFF per I6).
 */
async function startMockAnalysisServer() {
  let batchRequests = 0;
  const server = createServer((req, reply) => {
    if (req.method === 'POST' && req.url === '/v1/batch') {
      batchRequests += 1;
      let body = '';
      req.setEncoding('utf8');
      req.on('data', (chunk) => { body += chunk; });
      req.on('end', () => {
        const parsed = JSON.parse(body || '{}');
        const items = Array.isArray(parsed) ? parsed : (Array.isArray(parsed.items) ? parsed.items : []);
        const results = items.map((item, idx) => {
          const signals = [];
          if (idx === 1 && items[2]) {
            signals.push({
              node_id: item.node_id,
              kind: 'redundancy',
              level: 'paragraph',
              value: { other_node_id: items[2].node_id, similarity: 0.89 },
              confidence: 0.89,
              method_ref: 'rd/v1',
              layer: 'confirmed',
            });
          }
          return { id: item.node_id, signals };
        });
        reply.writeHead(200, { 'content-type': 'application/json' });
        reply.end(JSON.stringify({ results }));
      });
      return;
    }
    if (req.method === 'GET' && req.url === '/v1/debug') {
      reply.writeHead(200, { 'content-type': 'application/json' });
      reply.end(JSON.stringify({
        caches: [],
        latency: [],
        disagreement: [],
        gates: {
          passed_count: 1,
          total_gates: 6,
          results_dir_present: true,
          note: 'Mock loopback debug snapshot.',
          violations: [],
          gates: [{ id: 'G-04', status: 'passed' }],
          flags: [],
        },
      }));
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
    getBatchRequests: () => batchRequests,
    close: () => new Promise((resolveClose) => server.close(() => resolveClose(undefined))),
  };
}

function prepareSampleDir() {
  const root = mkdtempSync(join(tmpdir(), 'ia04-selection-hook-'));
  const dir = join(root, 'samples');
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, 'sample.md'), buildSyntheticMarkdown());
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
 * Send Ctrl+Shift+M via CDP Input.dispatchKeyEvent.
 * @param {import('../demo/cdp.js').Cdp} cdp
 */
async function pressCtrlShiftM(cdp) {
  // Modifiers bitmask in CDP: 2 = Ctrl, 8 = Shift -> 10
  await cdp.send('Input.dispatchKeyEvent', {
    type: 'keyDown',
    modifiers: 10,
    key: 'M',
    code: 'KeyM',
    windowsVirtualKeyCode: 77,
    nativeVirtualKeyCode: 77,
  });
  await cdp.send('Input.dispatchKeyEvent', {
    type: 'keyUp',
    modifiers: 10,
    key: 'M',
    code: 'KeyM',
    windowsVirtualKeyCode: 77,
    nativeVirtualKeyCode: 77,
  });
}

/**
 * Run one (viewport, theme) verification case in headless Chromium.
 * @param {import('../demo/cdp.js').Cdp} cdp
 * @param {string[]} errors
 * @param {string} baseUrl
 * @param {{ name: string, width: number, height: number }} vp
 * @param {string} theme
 */
async function runCase(cdp, errors, baseUrl, vp, theme) {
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
      const panel = document.getElementById('selection-hook-panel');
      const btn = document.getElementById('propose-rewrite-btn');
      const paired = document.getElementById('paired-signals-panel');
      return Boolean(
        m.demoState?.editor?.view
        && panel && !panel.hidden
        && btn
        && paired && !paired.hidden
      );
    })()
  `)), `workbench and live redundancy signal ready (${vp.name} ${theme})`);

  // Bring page to front before settling so initial focus/startup probes (AP-13 checkDisk,
  // /api/analysis/debug, /api/genre-selection) finish before spying on window.fetch.
  await cdp.send('Page.bringToFront');
  await cdp.eval('new Promise((r) => setTimeout(r, 200))');

  // Step 1-4: install spies, select block 1 overlapping redundancy, click propose, collapse
  const step1 = await cdp.eval(`
    (async () => {
      const m = await import('/@app/demo/app.js');
      const { TextSelection } = await import('@milkdown/prose/state');
      const editor = m.demoState.editor;
      const view = editor.view;
      const beforeMd = editor.getMarkdown();

      const btn = document.getElementById('propose-rewrite-btn');
      const list = document.getElementById('selection-signals-list');
      const statusEl = document.getElementById('selection-rewrite-status');
      const initialDisabled = Boolean(btn?.disabled);

      window.__ia04Steps = [];
      const origDispatch = view.dispatch.bind(view);
      view.dispatch = (tr) => {
        window.__ia04Steps.push(tr.steps.length);
        return origDispatch(tr);
      };

      window.__ia04UnexpectedFetches = [];
      const origFetch = window.fetch.bind(window);
      window.fetch = (input, init) => {
        window.__ia04UnexpectedFetches.push(String(input));
        return origFetch(input, init);
      };

      const blockStartPos = (index) => {
        let pos = 0;
        for (let i = 0; i < index; i += 1) pos += view.state.doc.child(i).nodeSize;
        return pos;
      };

      // Select passage inside block 1 (carries live redundancy signal)
      const p1Start = blockStartPos(1) + 1;
      const p1End = p1Start + 24;
      view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, p1Start, p1End)));
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));

      const enabledOnSelect = btn?.disabled === false;
      const renderedSignals = [...(list?.querySelectorAll('li') ?? [])].map((li) => ({
        kind: li.getAttribute('data-signal-kind'),
        layer: li.getAttribute('data-signal-layer'),
        level: li.getAttribute('data-signal-level'),
        hasI8Word: /quality|score|coherence|correct/i.test(li.textContent ?? ''),
        hasInlineColor: Boolean(li.getAttribute('style')),
      }));

      // Click Propose rewrite
      const fetchesBeforeClick = window.__ia04UnexpectedFetches.length;
      btn.click();
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));

      const statusVisible = Boolean(statusEl && !statusEl.hidden);
      const statusRole = statusEl?.getAttribute('role') ?? '';
      const statusMentionsG02 = /G-02/.test(statusEl?.textContent ?? '');
      const statusHasI8Word = /quality|score|coherence|correct/i.test(statusEl?.textContent ?? '');
      const fetchesOnClick = window.__ia04UnexpectedFetches.length - fetchesBeforeClick;

      const overflowAfterClickPx = Math.max(0, document.documentElement.scrollWidth - window.innerWidth);

      // Collapse selection -> button disabled and signals cleared
      view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, p1Start, p1Start)));
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));

      const disabledOnCollapse = btn?.disabled === true;
      const signalsOnCollapseCount = list?.querySelectorAll('li').length ?? 0;

      // Re-select passage before testing Ctrl+Shift+M source toggle
      view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, p1Start, p1End)));
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      const enabledBeforeSource = btn?.disabled === false;

      window.__ia04BeforeMd = beforeMd;
      return {
        initialDisabled,
        enabledOnSelect,
        renderedSignals,
        statusVisible,
        statusRole,
        statusMentionsG02,
        statusHasI8Word,
        fetchesOnClick,
        overflowAfterClickPx,
        disabledOnCollapse,
        signalsOnCollapseCount,
        enabledBeforeSource,
      };
    })()
  `);

  // Step 5: Toggle source view via Ctrl+Shift+M
  await pressCtrlShiftM(cdp);
  await waitFor(cdp, async () => Boolean(await cdp.eval(`
    (async () => {
      const m = await import('/@app/demo/app.js');
      return m.demoState?.editor?.isSourceView() === true;
    })()
  `)), `source view active (${vp.name} ${theme})`);

  const inSource = await cdp.eval(`
    (() => {
      const btn = document.getElementById('propose-rewrite-btn');
      return {
        disabledInSource: btn?.disabled === true,
        overflowInSourcePx: Math.max(0, document.documentElement.scrollWidth - window.innerWidth),
      };
    })()
  `);

  // Step 6: Toggle back to rich view via Ctrl+Shift+M
  await pressCtrlShiftM(cdp);
  await waitFor(cdp, async () => Boolean(await cdp.eval(`
    (async () => {
      const m = await import('/@app/demo/app.js');
      return m.demoState?.editor?.isSourceView() === false;
    })()
  `)), `rich view restored (${vp.name} ${theme})`);

  const afterRich = await cdp.eval(`
    (async () => {
      const m = await import('/@app/demo/app.js');
      const { TextSelection } = await import('@milkdown/prose/state');
      const editor = m.demoState.editor;
      const view = editor.view;
      const btn = document.getElementById('propose-rewrite-btn');
      let pos = 0;
      pos += view.state.doc.child(0).nodeSize;
      const p1Start = pos + 1;
      view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, p1Start, p1Start + 20)));
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      const afterMd = editor.getMarkdown();
      const docStepsTotal = (window.__ia04Steps ?? []).reduce((a, b) => a + b, 0);
      const unexpectedFetches = window.__ia04UnexpectedFetches ?? [];
      const horizontalOverflowPx = Math.max(0, document.documentElement.scrollWidth - window.innerWidth);
      return {
        enabledAfterReturnToRich: btn?.disabled === false,
        docStepsTotal,
        docUnchanged: window.__ia04BeforeMd === afterMd,
        unexpectedFetchCount: unexpectedFetches.length,
        unexpectedFetches,
        horizontalOverflowPx,
      };
    })()
  `);
  if (afterRich.unexpectedFetches.length > 0) {
    console.error(`[${vp.name} ${theme}] unexpected fetches:`, afterRich.unexpectedFetches);
  }

  const expectedOptionalProbe = (error) =>
    /^log: Failed to load resource: the server responded with a status of (404|503) .*\/api\/(sections|placement|moves|support|register|suppressions|settings|genre-selection)/.test(error);
  const caseErrors = errors.slice(errStart).filter((e) => !expectedOptionalProbe(e));

  const hasRedundancySignal = step1.renderedSignals.length === 1
    && step1.renderedSignals[0].kind === 'redundancy'
    && step1.renderedSignals[0].layer === 'confirmed'
    && step1.renderedSignals[0].level === 'paragraph';
  const i6NoMoveSignal = !step1.renderedSignals.some((s) => s.kind === 'move');
  const i3Clean = step1.renderedSignals.every((s) => !s.hasInlineColor);
  const i8Clean = !step1.statusHasI8Word && step1.renderedSignals.every((s) => !s.hasI8Word);
  const i9Clean = step1.fetchesOnClick === 0 && afterRich.unexpectedFetchCount === 0;
  const maxOverflowPx = Math.max(step1.overflowAfterClickPx, inSource.overflowInSourcePx, afterRich.horizontalOverflowPx);

  const passed = caseErrors.length === 0
    && maxOverflowPx === 0
    && step1.initialDisabled
    && step1.enabledOnSelect
    && hasRedundancySignal
    && i6NoMoveSignal
    && step1.statusVisible
    && step1.statusRole === 'status'
    && step1.statusMentionsG02
    && step1.disabledOnCollapse
    && step1.signalsOnCollapseCount === 0
    && step1.enabledBeforeSource
    && inSource.disabledInSource
    && afterRich.enabledAfterReturnToRich
    && afterRich.docStepsTotal === 0
    && afterRich.docUnchanged
    && i3Clean
    && i8Clean
    && i9Clean;

  return {
    viewport: `${vp.width}x${vp.height}`,
    theme,
    passed,
    console_or_page_errors_count: caseErrors.length,
    horizontal_overflow_px: maxOverflowPx,
    initial_button_disabled: step1.initialDisabled,
    enabled_on_passage_select: step1.enabledOnSelect,
    redundancy_signal_count: step1.renderedSignals.filter((s) => s.kind === 'redundancy').length,
    move_signal_count: step1.renderedSignals.filter((s) => s.kind === 'move').length,
    g02_status_visible: step1.statusVisible && step1.statusMentionsG02 && step1.statusRole === 'status',
    disabled_on_collapse: step1.disabledOnCollapse,
    signals_on_collapse_count: step1.signalsOnCollapseCount,
    disabled_in_source_view: inSource.disabledInSource,
    enabled_after_return_to_rich: afterRich.enabledAfterReturnToRich,
    doc_steps_total: afterRich.docStepsTotal,
    doc_unchanged: afterRich.docUnchanged,
    unexpected_fetch_count: afterRich.unexpectedFetchCount,
    i3_clean: i3Clean,
    i6_clean: i6NoMoveSignal && step1.fetchesOnClick === 0,
    i8_clean: i8Clean,
    i9_clean: i9Clean,
  };
}

async function main() {
  const outPath = resolve(argValue('--out') ?? DEFAULT_OUT);
  const chromeBin = findChrome();
  if (!chromeBin) throw new Error('Chromium binary not found (set CHROME_BIN or install playwright chromium)');

  const { root, dir } = prepareSampleDir();
  const mockAnalysis = await startMockAnalysisServer();
  const server = await startServer({
    dir,
    port: 0,
    analysisUrl: mockAnalysis.url,
    correctionsDir: join(root, 'corr'),
    sectionCorrectionsDir: join(root, 'sec'),
  });

  const cases = [];
  try {
    const { cdp, errors } = await connect(chromeBin, 'ia04-selection-hook-chrome-');
    for (const vp of VIEWPORTS) {
      for (const theme of THEMES) {
        cases.push(await runCase(cdp, errors, server.url, vp, theme));
      }
    }
  } finally {
    await stopBrowser();
    await server.close();
    await mockAnalysis.close();
    removeDir(root);
  }

  const allPassed = cases.length === 4 && cases.every((c) => c.passed);
  const record = {
    check: 'IA-04-selection-hook-browser',
    assignment: 'R313/A872',
    all_passed: allPassed,
    cases_total: cases.length,
    cases_passed: cases.filter((c) => c.passed).length,
    mock_batch_requests: mockAnalysis.getBatchRequests(),
    cases,
  };

  mkdirSync(dirname(outPath), { recursive: true });
  writeFileSync(outPath, `${JSON.stringify(record, null, 2)}\n`);
  console.log(`IA-04 selection hook browser check: ${record.cases_passed}/${record.cases_total} passed -> ${outPath}`);
  if (!allPassed) {
    console.error(JSON.stringify(cases.filter((c) => !c.passed), null, 2));
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
