// @ts-check
// RE-02 live viewport-scoped decorations browser verification (R313/A870, D-210 P1):
// Verifies in real Headless Chromium:
// 1. Live Stage-1 Workbench loads a long synthetic Markdown document (180 paragraphs, >3 screens tall)
//    with live `redundancy` non-move signals across all paragraphs.
// 2. Scrolling across top, middle, and end positions updates viewport-scoped decorations via rAF:
//    - Active DOM decoration count is > 0 and strictly smaller than total signal count.
//    - Viewport rebuild median and p95 build times are strictly < 16 ms.
//    - 0 ProseMirror document steps on scroll, document Markdown unchanged (I9).
//    - 0 layout-shift entries during scroll, 0 console/page errors.
//    - No inline style/colour attributes on `.signal` elements (I3), no banned I8 words.
// 3. Static mode (analysisUrl: null) remains clean and unchanged (I6).
// Writes counts-only JSON (no raw text, no secrets). Developer bench, unwired by design.
import { createServer } from 'node:http';
import { copyFileSync, mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { connect, findChrome, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';
import { DEFAULT_DIR, REPO_DIR, startServer } from '../demo/server.js';

const DEFAULT_OUT = join(REPO_DIR, 'experiments', 'results', 'RE-02-live-viewport-browser.json');
const PARAGRAPH_COUNT = 180;
const VIEWPORT = { width: 1440, height: 900 };

/** @param {string[]} argv */
function parseOutPath(argv) {
  for (let i = 0; i < argv.length; i += 1) {
    if (argv[i] === '--out' && argv[i + 1]) return resolve(argv[i + 1]);
  }
  return DEFAULT_OUT;
}

/** Deterministic synthetic LLM-built Markdown (~180 paragraphs, >10 screens tall at 1440x900). */
function buildLongSyntheticMarkdown(count = PARAGRAPH_COUNT) {
  const blocks = ['# Synthetic RE-02 Live Viewport Document'];
  const base = 'Synthetic structured observation passage describing an experimental protocol, apparatus layout, and measurement sequence in neutral prose.';
  for (let i = 1; i <= count; i += 1) {
    blocks.push(`Paragraph ${i} (block-${String(i).padStart(3, '0')}): ${base} Reference segment ${i} notes parameter set alpha-${i % 13} and condition beta-${i % 17}.`);
  }
  return `${blocks.join('\n\n')}\n`;
}

/** Loopback mock `/v1/batch` emitting `redundancy` non-move signals for every paragraph block. */
async function startMockAnalysisServer() {
  const server = createServer((req, reply) => {
    if (req.method === 'POST' && req.url === '/v1/batch') {
      let body = '';
      req.setEncoding('utf8');
      req.on('data', (chunk) => { body += chunk; });
      req.on('end', () => {
        const parsed = JSON.parse(body || '[]');
        const items = Array.isArray(parsed) ? parsed : (Array.isArray(parsed.items) ? parsed.items : []);
        const results = items.map((item, idx) => {
          const other = items[(idx + 1) % items.length];
          return {
            id: item.node_id,
            signals: [
              {
                node_id: item.node_id,
                kind: 'redundancy',
                overlay: 'redundancy',
                level: 'paragraph',
                value: {
                  other_node_id: other ? other.node_id : item.node_id,
                  similarity: 0.86,
                  observation: 'repeated_passage',
                },
                confidence: 0.86,
                method_ref: 'rd/v1',
                layer: 'confirmed',
              },
            ],
          };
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
          passed_count: 0,
          total_gates: 0,
          results_dir_present: false,
          note: 'synthetic browser bench mock',
          violations: [],
          gates: [],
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
    close: () => new Promise((resolveClose) => server.close(() => resolveClose(undefined))),
  };
}

function prepareSampleDir() {
  const root = mkdtempSync(join(tmpdir(), 're02-live-viewport-'));
  const dir = join(root, 'samples');
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, 'long-sample.md'), buildLongSyntheticMarkdown(PARAGRAPH_COUNT));
  writeFileSync(join(dir, 'long-sample.moves.json'), JSON.stringify([
    { block: 0, move: 'context' },
    { block: 1, move: 'method' },
  ]));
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

const round2 = (v) => Math.round(v * 100) / 100;
const percentile = (sorted, p) => sorted[Math.min(sorted.length - 1, Math.ceil(sorted.length * p) - 1)];
const median = (sorted) => {
  const m = sorted.length >> 1;
  return sorted.length % 2 ? sorted[m] : (sorted[m - 1] + sorted[m]) / 2;
};

const expectedOptionalProbe = (error) => (
  /^log: Failed to load resource: the server responded with a status of 404 .*\/api\/(sections|placement|support|register|suppressions)\b/.test(error)
  || /^log: Failed to load resource: the server responded with a status of 503 .*\/api\/(settings|genre-selection)\b/.test(error)
);

/**
 * Run live viewport scroll verification in real Chromium.
 * @param {import('../demo/cdp.js').Cdp} cdp
 * @param {string[]} errors
 * @param {string} baseUrl
 */
async function runLiveCheck(cdp, errors, baseUrl) {
  const errStart = errors.length;
  await cdp.send('Emulation.setDeviceMetricsOverride', {
    width: VIEWPORT.width,
    height: VIEWPORT.height,
    deviceScaleFactor: 1,
    mobile: false,
  });
  await cdp.send('Page.navigate', { url: `${baseUrl}?watch=0&autosave=0` });
  await waitFor(cdp, async () => Boolean(await cdp.eval(`
    (async () => {
      if (document.readyState !== 'complete') return false;
      const m = await import('/@app/demo/app.js');
      return Boolean(m.demoState?.editor?.view && document.getElementById('overlay-select'));
    })()
  `)), 'live editor mounted');

  // Switch overlay to redundancy and wait for live signals to decorate.
  await cdp.eval(`
    (() => {
      const sel = document.getElementById('overlay-select');
      sel.value = 'redundancy';
      sel.dispatchEvent(new Event('change', { bubbles: true }));
    })()
  `);
  await waitFor(cdp, async () => Boolean(await cdp.eval(`
    document.querySelectorAll('.ProseMirror .signal[data-signal-overlay="redundancy"]').length > 0
  `)), 'live redundancy signals decorated');

  const result = await cdp.eval(`
    (async () => {
      const m = await import('/@app/demo/app.js');
      const editor = m.demoState.editor;
      const view = editor.view;
      const beforeMd = editor.getMarkdown();
      const totalParagraphs = view.state.doc.childCount;
      const scrollHeight = document.documentElement.scrollHeight;
      const innerHeight = window.innerHeight;
      const maxScrollY = Math.max(0, scrollHeight - innerHeight);

      // Observe layout shifts during scroll.
      let layoutShiftCount = 0;
      let layoutShiftScore = 0;
      let observer = null;
      if (typeof PerformanceObserver === 'function') {
        try {
          observer = new PerformanceObserver((list) => {
            for (const entry of list.getEntries()) {
              if (!entry.hadRecentInput) {
                layoutShiftCount += 1;
                layoutShiftScore += entry.value || 0;
              }
            }
          });
          observer.observe({ type: 'layout-shift', buffered: false });
        } catch { /* unsupported */ }
      }

      // Instrument view.dispatch to measure viewport rebuild duration and ProseMirror doc steps.
      const rebuildTimes = [];
      let docStepsTotal = 0;
      let viewportDispatches = 0;
      const origDispatch = view.dispatch.bind(view);
      view.dispatch = (tr) => {
        docStepsTotal += tr.steps.length;
        const isViewport = tr.getMeta('demo:liveViewport') !== undefined;
        if (isViewport) {
          viewportDispatches += 1;
          const t0 = performance.now();
          const ret = origDispatch(tr);
          rebuildTimes.push(performance.now() - t0);
          return ret;
        }
        return origDispatch(tr);
      };

      const waitFrames = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      const inspectMarks = () => {
        const els = [...document.querySelectorAll('.ProseMirror .signal[data-signal-overlay="redundancy"]')];
        const i3Violations = els.filter((el) => el.hasAttribute('style')).length;
        const i8Re = /quality|score|coherence|correct/i;
        const i8Violations = els.filter((el) => (
          i8Re.test(el.getAttribute('data-signal-kind') || '')
          || i8Re.test(el.getAttribute('data-signal-overlay') || '')
        )).length;
        return { count: els.length, i3Violations, i8Violations };
      };

      // Scroll across 15 positions spanning top, middle, and end.
      const fractions = [
        0.00, 0.05, 0.10, 0.15, 0.20,
        0.40, 0.45, 0.50, 0.55, 0.60,
        0.80, 0.85, 0.90, 0.95, 1.00,
      ];
      const stops = [];
      for (const frac of fractions) {
        const y = Math.round(maxScrollY * frac);
        window.scrollTo(0, y);
        await waitFrames();
        const mInfo = inspectMarks();
        stops.push({
          region: frac <= 0.20 ? 'top' : (frac <= 0.60 ? 'middle' : 'end'),
          fraction: frac,
          scroll_y: y,
          decorated_nodes: mInfo.count,
          i3_violations: mInfo.i3Violations,
          i8_violations: mInfo.i8Violations,
        });
      }

      observer?.disconnect();
      const afterMd = editor.getMarkdown();
      return {
        total_blocks: totalParagraphs,
        scroll_height_px: scrollHeight,
        viewport_height_px: innerHeight,
        screens_tall: Math.round((scrollHeight / Math.max(1, innerHeight)) * 100) / 100,
        viewport_dispatches: viewportDispatches,
        rebuild_times_ms: rebuildTimes,
        doc_steps_total: docStepsTotal,
        doc_unchanged: beforeMd === afterMd,
        layout_shift_count: layoutShiftCount,
        layout_shift_score: Math.round(layoutShiftScore * 10000) / 10000,
        stops,
      };
    })()
  `);

  const caseErrors = errors.slice(errStart).filter((e) => !expectedOptionalProbe(e));
  const sortedTimes = [...result.rebuild_times_ms].sort((a, b) => a - b);
  const medianMs = sortedTimes.length > 0 ? round2(median(sortedTimes)) : 0;
  const p95Ms = sortedTimes.length > 0 ? round2(percentile(sortedTimes, 0.95)) : 0;
  const maxMs = sortedTimes.length > 0 ? round2(sortedTimes[sortedTimes.length - 1]) : 0;
  const decoCounts = result.stops.map((s) => s.decorated_nodes);
  const minDecos = Math.min(...decoCounts);
  const maxDecos = Math.max(...decoCounts);
  const i3Violations = result.stops.reduce((acc, s) => acc + s.i3_violations, 0);
  const i8Violations = result.stops.reduce((acc, s) => acc + s.i8_violations, 0);

  const passed = caseErrors.length === 0
    && result.screens_tall > 3
    && result.viewport_dispatches > 0
    && sortedTimes.length > 0
    && minDecos > 0
    && maxDecos < result.total_blocks
    && medianMs < 16
    && p95Ms < 16
    && result.doc_steps_total === 0
    && result.doc_unchanged === true
    && result.layout_shift_count === 0
    && i3Violations === 0
    && i8Violations === 0;

  return {
    passed,
    total_blocks: result.total_blocks,
    total_signals: result.total_blocks,
    scroll_height_px: result.scroll_height_px,
    viewport_height_px: result.viewport_height_px,
    screens_tall: result.screens_tall,
    viewport_dispatches: result.viewport_dispatches,
    decorated_nodes_min: minDecos,
    decorated_nodes_max: maxDecos,
    scoping_active: minDecos > 0 && maxDecos < result.total_blocks,
    median_ms: medianMs,
    p95_ms: p95Ms,
    max_ms: maxMs,
    budget_ms: 16,
    doc_steps_total: result.doc_steps_total,
    doc_unchanged: result.doc_unchanged,
    layout_shift_count: result.layout_shift_count,
    layout_shift_score: result.layout_shift_score,
    i3_violations: i3Violations,
    i8_violations: i8Violations,
    console_or_page_errors: caseErrors,
    stops: result.stops,
  };
}

/**
 * Verify static mode (I6) remains completely clean with 0 live redundancy decorations and 0 errors.
 * @param {import('../demo/cdp.js').Cdp} cdp
 * @param {string[]} errors
 * @param {string} baseUrl
 */
async function runStaticCheck(cdp, errors, baseUrl) {
  const errStart = errors.length;
  await cdp.send('Page.navigate', { url: `${baseUrl}?watch=0&autosave=0` });
  await waitFor(cdp, async () => Boolean(await cdp.eval(`
    (async () => {
      if (document.readyState !== 'complete') return false;
      const m = await import('/@app/demo/app.js');
      return Boolean(m.demoState?.editor?.view);
    })()
  `)), 'static editor mounted');
  await cdp.eval('new Promise((r) => setTimeout(r, 150))');

  const staticResult = await cdp.eval(`
    (() => ({
      redundancy_marks: document.querySelectorAll('.ProseMirror .signal[data-signal-overlay="redundancy"]').length,
      static_move_marks: document.querySelectorAll('.ProseMirror .move').length,
    }))()
  `);
  const caseErrors = errors.slice(errStart).filter((e) => !expectedOptionalProbe(e));
  return {
    passed: caseErrors.length === 0 && staticResult.redundancy_marks === 0 && staticResult.static_move_marks >= 2,
    redundancy_marks: staticResult.redundancy_marks,
    static_move_marks: staticResult.static_move_marks,
    console_or_page_errors: caseErrors,
  };
}

async function main() {
  const outPath = parseOutPath(process.argv.slice(2));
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

  let live;
  let staticMode;
  try {
    const { cdp, errors } = await connect(chromeBin, 're02-live-viewport-chrome-');
    live = await runLiveCheck(cdp, errors, liveServer.url);
    staticMode = await runStaticCheck(cdp, errors, staticServer.url);
  } finally {
    await stopBrowser();
    await liveServer.close();
    await staticServer.close();
    await mockAnalysis.close();
    removeDir(root);
  }

  const allPassed = Boolean(live?.passed && staticMode?.passed);
  const record = {
    check: 'RE-02-live-viewport-browser',
    item: 'RE-02-viewport-decorations-live-wiring',
    assignment: 'R313/A870',
    environment: `headless-chromium (${VIEWPORT.width}x${VIEWPORT.height})`,
    document: `LLM-built synthetic (${PARAGRAPH_COUNT} paragraphs, counts-only record)`,
    all_passed: allPassed,
    live,
    static_mode_i6: staticMode,
  };

  mkdirSync(dirname(outPath), { recursive: true });
  writeFileSync(outPath, `${JSON.stringify(record, null, 2)}\n`);
  console.log(
    `RE-02 live viewport browser check: pass=${allPassed} `
    + `decos=${live.decorated_nodes_min}..${live.decorated_nodes_max}/${live.total_blocks} `
    + `median=${live.median_ms}ms p95=${live.p95_ms}ms steps=${live.doc_steps_total} `
    + `cls=${live.layout_shift_count} -> ${outPath}`,
  );
  if (!allPassed) {
    console.error(JSON.stringify(record, null, 2));
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
