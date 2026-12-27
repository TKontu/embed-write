#!/usr/bin/env node
// @ts-check
// RE-03 real Headless Chromium E2E verification for section-level margin-ribbon markers
// (`missing`, `misplaced`, `foreign`):
// Verifies across 4 cases (light/dark x 1440x900 & 390x844):
// 1. At level='section': ::after renders non-empty, visibly distinct shapes for missing, misplaced,
//    and foreign while a plain section block has content: 'none' on ::after.
// 2. At level='paragraph' and overlay OFF: ::after is content: 'none' on every block.
// 3. Zero layout shift (<= 0.01 px block and text-line bounding box delta across
//    off -> section -> paragraph -> section -> off), 0 layout-shift entries, 0 ProseMirror doc steps,
//    0 console/page errors, 0 px horizontal overflow, external_requests_count === 0 (I9), I3/I6/I8 clean.
// Writes counts-only JSON (no raw corpus text, no secrets).
// Developer bench, unwired by design; CI has no browser.
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { connect, findChrome, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';
import { DEFAULT_DIR, REPO_DIR, startServer } from '../demo/server.js';

const DEFAULT_OUT = join(REPO_DIR, 'experiments', 'results', 'RE-03-ribbon-markers-browser.json');
const VIEWPORTS = [
  { name: 'desktop', width: 1440, height: 900 },
  { name: 'mobile', width: 390, height: 844 },
];
const THEMES = ['light', 'dark'];
const MAX_DELTA_PX = 0.01;

/** @param {string[]} argv */
function parseOutArg(argv) {
  for (let i = 0; i < argv.length; i += 1) {
    if (argv[i] === '--out' && argv[i + 1]) return resolve(argv[i + 1]);
  }
  return DEFAULT_OUT;
}

/** @param {string} urlStr */
function isExternalUrl(urlStr) {
  if (!urlStr || urlStr.startsWith('about:') || urlStr.startsWith('data:') || urlStr.startsWith('blob:')) {
    return false;
  }
  try {
    const u = new URL(urlStr);
    return u.hostname !== '127.0.0.1' && u.hostname !== 'localhost' && u.hostname !== '::1';
  } catch {
    return false;
  }
}

/**
 * Build the self-contained HTML harness served from the local demo server.
 * @param {Record<string, unknown>} importMap
 * @param {Record<string, unknown>} genre
 */
function buildHarnessHtml(importMap, genre) {
  const safeImportMap = JSON.stringify(importMap).replace(/</g, '\\u003c');
  const safeGenre = JSON.stringify(genre).replace(/</g, '\\u003c');
  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>RE-03 Section Ribbon Markers Verification</title>
  <link rel="stylesheet" href="/@app/src/signals.css">
  <style>
    :root { color-scheme: light dark; }
    * { box-sizing: border-box; }
    html, body {
      margin: 0;
      padding: 0;
      width: 100%;
      overflow-x: hidden;
      font-family: system-ui, -apple-system, sans-serif;
      font-size: 16px;
      line-height: 1.5;
    }
    .editor-host {
      padding: 16px 16px 16px 36px;
      max-width: 720px;
      width: 100%;
    }
    .ProseMirror p, .ProseMirror h1 {
      margin: 0 0 12px 0;
    }
  </style>
  <script type="importmap">${safeImportMap}</script>
</head>
<body>
  <main class="editor-host" id="editor-root"></main>
  <script type="module">
    import {
      createEditor,
      signalDecorationsPlugin,
      setSignals,
      updateSignalOverlay,
      legendCss,
      SECTION_MARKERS,
    } from '/@app/src/index.js';

    const genre = ${safeGenre};
    const styleEl = document.createElement('style');
    styleEl.id = 'legend-css';
    styleEl.textContent = legendCss(genre);
    document.head.appendChild(styleEl);

    let layoutShiftCount = 0;
    let layoutShiftScore = 0;
    if (typeof PerformanceObserver !== 'undefined') {
      try {
        const obs = new PerformanceObserver((list) => {
          for (const entry of list.getEntries()) {
            if (!entry.hadRecentInput) {
              layoutShiftCount += 1;
              layoutShiftScore += entry.value ?? 0;
            }
          }
        });
        obs.observe({ type: 'layout-shift', buffered: true });
      } catch {
        // Ignore if unsupported
      }
    }

    const markdown = [
      '# Synthetic Section Ribbon Fixture',
      '',
      'Synthetic plain section block with no sequence marker for baseline ribbon inspection.',
      '',
      'Synthetic section block carrying a missing move marker beside the left margin ribbon.',
      '',
      'Synthetic section block carrying a misplaced move marker beside the left margin ribbon.',
      '',
      'Synthetic section block carrying a foreign move marker beside the left margin ribbon.',
      '',
    ].join('\\n');

    const root = document.getElementById('editor-root');
    const ed = await createEditor({ root, markdown });
    ed.view.dispatch(ed.view.state.tr.setMeta('touch', true));

    const ids = [];
    ed.view.state.doc.descendants((node) => {
      if (typeof node.attrs.id === 'string') ids.push(node.attrs.id);
    });

    const plugin = signalDecorationsPlugin(() => [], {
      initiallyOn: false,
      initialGranularity: 'section',
    });
    ed.view.updateState(ed.view.state.reconfigure({
      plugins: [...ed.view.state.plugins, plugin],
    }));

    let docSteps = 0;
    const dispatchTracked = (tr) => {
      docSteps += tr.steps.length;
      ed.view.dispatch(tr);
    };

    const allSignals = [
      { node_id: ids[1], level: 'section', kind: 'context', confidence: 0.9, layer: 'confirmed' },
      { node_id: ids[2], level: 'section', kind: 'gap', confidence: 0.9, layer: 'confirmed', marker: 'missing' },
      { node_id: ids[3], level: 'section', kind: 'method', confidence: 0.9, layer: 'confirmed', marker: 'misplaced' },
      { node_id: ids[4], level: 'section', kind: 'finding', confidence: 0.9, layer: 'confirmed', marker: 'foreign' },
      { node_id: ids[1], level: 'paragraph', kind: 'context', confidence: 0.9, layer: 'confirmed' },
      { node_id: ids[2], level: 'paragraph', kind: 'gap', confidence: 0.9, layer: 'confirmed', marker: 'missing' },
      { node_id: ids[3], level: 'paragraph', kind: 'method', confidence: 0.9, layer: 'confirmed', marker: 'misplaced' },
      { node_id: ids[4], level: 'paragraph', kind: 'finding', confidence: 0.9, layer: 'confirmed', marker: 'foreign' },
    ];
    setSignals(allSignals)(ed.view.state, dispatchTracked);

    const nextFrame = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));

    const measureGeometry = () => {
      const blocks = [...ed.view.dom.querySelectorAll('h1, p')];
      return blocks.map((el) => {
        const r = el.getBoundingClientRect();
        const range = document.createRange();
        range.selectNodeContents(el);
        const lines = [...range.getClientRects()].map((lr) => [lr.left, lr.top, lr.right, lr.bottom]);
        return {
          box: [r.left, r.top, r.right, r.bottom],
          lines,
        };
      });
    };

    const readBlocks = () => {
      const blocks = [...ed.view.dom.querySelectorAll('p')];
      return blocks.map((el) => {
        const before = getComputedStyle(el, '::before');
        const after = getComputedStyle(el, '::after');
        return {
          level: el.getAttribute('data-signal-level'),
          kind: el.getAttribute('data-signal-kind'),
          marker: el.getAttribute('data-signal-marker'),
          inlineStyle: el.getAttribute('style'),
          attrNames: el.getAttributeNames(),
          beforeContent: before.content,
          after: {
            content: after.content,
            position: after.position,
            pointerEvents: after.pointerEvents,
            width: after.width,
            height: after.height,
            borderTopStyle: after.borderTopStyle,
            borderTopWidth: after.borderTopWidth,
            borderRadius: after.borderRadius,
            transform: after.transform,
            left: after.left,
            top: after.top,
          },
        };
      });
    };

    window.__ribbonBench = {
      markers: [...SECTION_MARKERS],
      async setState(on, granularity) {
        updateSignalOverlay({ on, granularity })(ed.view.state, dispatchTracked);
        await nextFrame();
        return {
          blocks: readBlocks(),
          geometry: measureGeometry(),
          docSteps,
          layoutShiftCount,
          layoutShiftScore,
          overflowPx: Math.max(0, document.documentElement.scrollWidth - document.documentElement.clientWidth),
          mediaMatchesDark: window.matchMedia('(prefers-color-scheme: dark)').matches,
        };
      },
    };
  </script>
</body>
</html>`;
}

/**
 * Compute max absolute coordinate delta across all blocks and text lines between two geometry snapshots.
 * @param {Array<{ box: number[], lines: number[][] }>} a
 * @param {Array<{ box: number[], lines: number[][] }>} b
 */
function maxGeometryDelta(a, b) {
  if (a.length !== b.length) return Infinity;
  let maxDelta = 0;
  for (let i = 0; i < a.length; i += 1) {
    for (let k = 0; k < 4; k += 1) {
      maxDelta = Math.max(maxDelta, Math.abs(a[i].box[k] - b[i].box[k]));
    }
    if (a[i].lines.length !== b[i].lines.length) return Infinity;
    for (let j = 0; j < a[i].lines.length; j += 1) {
      for (let k = 0; k < 4; k += 1) {
        maxDelta = Math.max(maxDelta, Math.abs(a[i].lines[j][k] - b[i].lines[j][k]));
      }
    }
  }
  return Number(maxDelta.toFixed(4));
}

/** @param {Record<string, string>} after */
function shapeKey(after) {
  return JSON.stringify({
    borderTopStyle: after.borderTopStyle,
    borderRadius: after.borderRadius,
    transform: after.transform,
    width: after.width,
    height: after.height,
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

async function main() {
  const outPath = parseOutArg(process.argv.slice(2));
  const chromeBin = findChrome();
  if (!chromeBin) throw new Error('Headless Chromium binary not found (set CHROME_BIN or install Playwright Chromium)');

  const genre = JSON.parse(readFileSync(join(DEFAULT_DIR, 'genre.json'), 'utf8'));
  const server = await startServer({ port: 0 });
  const harnessHtml = buildHarnessHtml(server.importMap, genre);

  const [demoHandler] = server.server.listeners('request');
  server.server.removeAllListeners('request');
  server.server.on('request', (req, reply) => {
    const pathname = new URL(req.url ?? '/', server.url).pathname;
    if (pathname === '/bench-ribbon-markers') {
      reply.writeHead(200, {
        'content-type': 'text/html; charset=utf-8',
        'cache-control': 'no-store',
      });
      reply.end(harnessHtml);
      return;
    }
    return demoHandler.call(server.server, req, reply);
  });

  const cases = [];
  let allPassed = true;
  let browserProduct = 'unknown';

  try {
    const { cdp, errors } = await connect(chromeBin, 're03-ribbon-markers-chrome-');
    const versionInfo = await cdp.send('Browser.getVersion');
    browserProduct = versionInfo.product ?? 'unknown';
    await cdp.send('Network.enable');

    let externalRequestsCount = 0;
    cdp.listeners.push((method, params) => {
      if (method === 'Network.requestWillBeSent') {
        const reqUrl = params?.request?.url ?? '';
        if (isExternalUrl(reqUrl)) externalRequestsCount += 1;
      }
    });

    for (const theme of THEMES) {
      for (const vp of VIEWPORTS) {
        const errorsBefore = errors.length;
        const extBefore = externalRequestsCount;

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
        await cdp.send('Page.navigate', { url: `${server.url}bench-ribbon-markers` });
        await waitFor(
          cdp,
          async () => errors.length > errorsBefore || Boolean(await cdp.eval('Boolean(window.__ribbonBench)')),
          `ribbon-markers harness for ${theme}/${vp.name}`,
          20_000,
        );
        if (errors.length > errorsBefore) {
          throw new Error(`page error during harness init (${theme}/${vp.name}): ${errors.slice(errorsBefore).join('; ')}`);
        }

        const sOff1 = await cdp.eval('window.__ribbonBench.setState(false, "section")');
        const sSec1 = await cdp.eval('window.__ribbonBench.setState(true, "section")');
        const sPara = await cdp.eval('window.__ribbonBench.setState(true, "paragraph")');
        const sSec2 = await cdp.eval('window.__ribbonBench.setState(true, "section")');
        const sOff2 = await cdp.eval('window.__ribbonBench.setState(false, "section")');

        const newErrors = errors.slice(errorsBefore);
        const caseExternalRequests = externalRequestsCount - extBefore;

        const maxShiftPx = Math.max(
          maxGeometryDelta(sOff1.geometry, sSec1.geometry),
          maxGeometryDelta(sSec1.geometry, sPara.geometry),
          maxGeometryDelta(sPara.geometry, sSec2.geometry),
          maxGeometryDelta(sSec2.geometry, sOff2.geometry),
        );

        const plainBlock = sSec1.blocks[0];
        const missingBlock = sSec1.blocks[1];
        const misplacedBlock = sSec1.blocks[2];
        const foreignBlock = sSec1.blocks[3];

        const plainAfterNone = plainBlock?.after?.content === 'none';
        const markerBlocks = [missingBlock, misplacedBlock, foreignBlock];
        const allMarkersRendered = markerBlocks.every(
          (b) => b && b.after.content !== 'none' && b.after.position === 'absolute' && b.after.pointerEvents === 'none',
        );
        const distinctShapeCount = new Set(markerBlocks.map((b) => shapeKey(b.after))).size;
        const sectionRibbonsRendered = sSec1.blocks.every((b) => b.beforeContent !== 'none');

        const paragraphAfterAllNone = sPara.blocks.every((b) => b.after.content === 'none');
        const off1AfterAllNone = sOff1.blocks.every((b) => b.after.content === 'none');
        const off2AfterAllNone = sOff2.blocks.every((b) => b.after.content === 'none');

        const inlineStyleViolations = [...sSec1.blocks, ...sPara.blocks]
          .filter((b) => b.inlineStyle !== null).length;
        const i8Violations = [...sSec1.blocks, ...sPara.blocks]
          .flatMap((b) => b.attrNames)
          .filter((a) => /error|fault|score|wrong|bad/i.test(a)).length;

        const maxOverflowPx = Math.max(
          sOff1.overflowPx,
          sSec1.overflowPx,
          sPara.overflowPx,
          sSec2.overflowPx,
          sOff2.overflowPx,
        );

        const themeMatch = sSec1.mediaMatchesDark === (theme === 'dark');
        const casePassed = (
          themeMatch
          && plainAfterNone
          && allMarkersRendered
          && distinctShapeCount === 3
          && sectionRibbonsRendered
          && paragraphAfterAllNone
          && off1AfterAllNone
          && off2AfterAllNone
          && maxShiftPx <= MAX_DELTA_PX
          && sOff2.layoutShiftCount === 0
          && sOff2.docSteps === 0
          && newErrors.length === 0
          && maxOverflowPx === 0
          && caseExternalRequests === 0
          && inlineStyleViolations === 0
          && i8Violations === 0
        );
        if (!casePassed) allPassed = false;

        cases.push({
          case_id: `${theme}_${vp.name}`,
          theme,
          viewport: { width: vp.width, height: vp.height },
          media_matches_dark: sSec1.mediaMatchesDark,
          plain_section_after_is_none: plainAfterNone,
          section_markers_rendered_count: markerBlocks.filter((b) => b.after.content !== 'none').length,
          distinct_marker_shape_count: distinctShapeCount,
          section_ribbons_rendered_count: sSec1.blocks.filter((b) => b.beforeContent !== 'none').length,
          paragraph_after_all_none: paragraphAfterAllNone,
          overlay_off_after_all_none: off1AfterAllNone && off2AfterAllNone,
          max_geometry_delta_px: maxShiftPx,
          layout_shift_entry_count: sOff2.layoutShiftCount,
          doc_steps: sOff2.docSteps,
          console_and_page_error_count: newErrors.length,
          horizontal_overflow_px: maxOverflowPx,
          external_requests_count: caseExternalRequests,
          inline_style_violations: inlineStyleViolations,
          i8_attribute_violations: i8Violations,
          marker_shapes: {
            missing: {
              border_top_style: missingBlock.after.borderTopStyle,
              border_radius: missingBlock.after.borderRadius,
              transform: missingBlock.after.transform,
              width: missingBlock.after.width,
              height: missingBlock.after.height,
            },
            misplaced: {
              border_top_style: misplacedBlock.after.borderTopStyle,
              border_radius: misplacedBlock.after.borderRadius,
              transform: misplacedBlock.after.transform,
              width: misplacedBlock.after.width,
              height: misplacedBlock.after.height,
            },
            foreign: {
              border_top_style: foreignBlock.after.borderTopStyle,
              border_radius: foreignBlock.after.borderRadius,
              transform: foreignBlock.after.transform,
              width: foreignBlock.after.width,
              height: foreignBlock.after.height,
            },
          },
          passed: casePassed,
        });
      }
    }
  } finally {
    await stopBrowser();
    await server.close();
  }

  const report = {
    schema_version: 1,
    item: 'RE-03-section-ribbon-markers-and-browser',
    assignment: 'R313/A885',
    provenance: 'LLM-built / synthetic browser verification (provisional)',
    expert_count: 0,
    browser: browserProduct,
    node: process.version,
    math_threads: {
      OPENBLAS_NUM_THREADS: process.env.OPENBLAS_NUM_THREADS ?? null,
      OMP_NUM_THREADS: process.env.OMP_NUM_THREADS ?? null,
      MKL_NUM_THREADS: process.env.MKL_NUM_THREADS ?? null,
    },
    invariants_checked: ['I3', 'I6', 'I8', 'I9'],
    max_geometry_delta_threshold_px: MAX_DELTA_PX,
    case_count: cases.length,
    passed_count: cases.filter((c) => c.passed).length,
    all_passed: allPassed,
    cases,
  };

  mkdirSync(dirname(outPath), { recursive: true });
  writeFileSync(outPath, JSON.stringify(report, null, 2) + '\n', 'utf8');
  console.log(`RE-03 ribbon markers browser check: ${report.passed_count}/${report.case_count} cases passed -> ${outPath}`);
  if (!allPassed) {
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
