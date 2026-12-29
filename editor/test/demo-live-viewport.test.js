// @ts-check
// R313/A870 (RE-02, D-210 P1, I3, I6, I8, I9):
// Live Stage-1 Workbench viewport-scoped decoration helpers and scroll/resize wiring tests.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { setupDom } from './dom.js';
import * as liveAnalysis from '../demo/live-analysis.js';
import { DEFAULT_VIEWPORT_MARGIN } from '../src/decorations.js';

const DEMO_DIR = fileURLToPath(new URL('../demo/', import.meta.url));
const DATA_DIR = fileURLToPath(new URL('../../examples/demo/', import.meta.url));
const INDEX_HTML = readFileSync(join(DEMO_DIR, 'index.html'), 'utf8');
const BODY_HTML = /<body>([\s\S]*)<\/body>/.exec(INDEX_HTML)[1].replace(/<script[\s\S]*?<\/script>/g, '');
const LEGEND = JSON.parse(readFileSync(join(DATA_DIR, 'legend.json'), 'utf8'));
const GENRE = JSON.parse(readFileSync(join(DATA_DIR, 'genre.json'), 'utf8'));

const jsonRes = (body, status = 200) => new Response(JSON.stringify(body), {
  status,
  headers: { 'content-type': 'application/json' },
});

/** Build a synthetic multi-paragraph Markdown document with `count` paragraphs. */
function makeLongMarkdown(count = 40) {
  const paras = ['# Synthetic Viewport Wiring Test'];
  for (let i = 1; i <= count; i += 1) {
    paras.push(`Paragraph ${i}: Synthetic structured observation text for viewport decoration testing with distinct tokens item-${i} and phrase-${i % 7}.`);
  }
  return `${paras.join('\n\n')}\n`;
}

/**
 * Boot an isolated instance of editor/demo/app.js in jsdom.
 * @param {string} caseTag
 * @param {{
 *   analysisStatus?: { enabled: boolean, url: string | null } | null,
 *   samples?: Record<string, string>,
 *   onBatch?: (items: any[]) => any,
 * }} opts
 */
async function bootDemo(caseTag, opts = {}) {
  const win = setupDom();
  document.head.innerHTML = '<style id="legend-css"></style>';
  document.body.innerHTML = BODY_HTML;

  const samples = opts.samples ?? { 'long-doc.md': makeLongMarkdown(40) };
  const sampleNames = Object.keys(samples);

  globalThis.fetch = async (url, init) => {
    const u = String(url);
    const method = (init?.method ?? 'GET').toUpperCase();
    if (u === '/api/analysis/status') {
      if (opts.analysisStatus === null) return jsonRes({ error: 'not found' }, 404);
      return jsonRes(opts.analysisStatus ?? { enabled: false, url: null });
    }
    if (u === '/api/analysis/batch' && method === 'POST') {
      const items = JSON.parse(String(init?.body ?? '[]'));
      const payload = opts.onBatch ? opts.onBatch(items) : { results: [] };
      return jsonRes(payload);
    }
    if (u === '/api/legend') return jsonRes(LEGEND);
    if (u === '/api/genre') return jsonRes(GENRE);
    if (u === '/api/samples') return jsonRes({ samples: sampleNames });
    if (u.startsWith('/api/sample/')) {
      const name = decodeURIComponent(u.slice('/api/sample/'.length));
      if (name in samples) return new Response(samples[name], { status: 200 });
      return jsonRes({ error: 'not found' }, 404);
    }
    if (u.startsWith('/api/corrections/')) return jsonRes([]);
    return jsonRes({ error: 'not found' }, 404);
  };

  const { demoState } = await import(`../demo/app.js?${caseTag}`);
  for (let i = 0; i < 300 && !demoState.editor; i += 1) {
    await new Promise((r) => setTimeout(r, 10));
  }
  await new Promise((r) => setTimeout(r, 80));
  assert.ok(demoState.editor, `demo editor should mount (${caseTag})`);
  return { win, demoState };
}

// ---------------------------------------------------------------------------
// 1. Pure helpers: viewportsEqual & computeVisibleDocViewport
// ---------------------------------------------------------------------------
test('viewportsEqual compares null/undefined and { from, to, margin } accurately', () => {
  assert.equal(typeof liveAnalysis.viewportsEqual, 'function', 'viewportsEqual must be exported');
  assert.equal(liveAnalysis.viewportsEqual(null, null), true);
  assert.equal(liveAnalysis.viewportsEqual(undefined, undefined), true);
  assert.equal(liveAnalysis.viewportsEqual(null, undefined), false);
  assert.equal(liveAnalysis.viewportsEqual({ from: 10, to: 50, margin: 2000 }, { from: 10, to: 50, margin: 2000 }), true);
  assert.equal(liveAnalysis.viewportsEqual({ from: 10, to: 50, margin: 2000 }, { from: 11, to: 50, margin: 2000 }), false);
  assert.equal(liveAnalysis.viewportsEqual({ from: 10, to: 50, margin: 2000 }, { from: 10, to: 51, margin: 2000 }), false);
  assert.equal(liveAnalysis.viewportsEqual({ from: 10, to: 50, margin: 2000 }, { from: 10, to: 50, margin: 100 }), false);
  assert.equal(liveAnalysis.viewportsEqual({ from: 10, to: 50, margin: 2000 }, null), false);
});

test('computeVisibleDocViewport returns null cleanly when layout or coords are unavailable', () => {
  assert.equal(typeof liveAnalysis.computeVisibleDocViewport, 'function', 'computeVisibleDocViewport must be exported');

  // Missing view / doc / dom
  assert.equal(liveAnalysis.computeVisibleDocViewport(null, { innerHeight: 900 }), null);
  assert.equal(liveAnalysis.computeVisibleDocViewport({}, { innerHeight: 900 }), null);

  // Zero-size rect (jsdom default)
  const zeroRectView = {
    state: { doc: { content: { size: 5000 } } },
    dom: { getBoundingClientRect: () => ({ top: 0, bottom: 0, left: 0, right: 0, width: 0, height: 0 }) },
    posAtCoords: () => ({ pos: 10, inside: 0 }),
  };
  assert.equal(liveAnalysis.computeVisibleDocViewport(zeroRectView, { innerHeight: 900 }), null);

  // Zero window innerHeight
  const validView = {
    state: { doc: { content: { size: 5000 } } },
    dom: { getBoundingClientRect: () => ({ top: 0, bottom: 3000, left: 100, right: 800, width: 700, height: 3000 }) },
    posAtCoords: () => ({ pos: 10, inside: 0 }),
  };
  assert.equal(liveAnalysis.computeVisibleDocViewport(validView, { innerHeight: 0 }), null);

  // posAtCoords returns null
  const nullHitView = {
    state: { doc: { content: { size: 5000 } } },
    dom: { getBoundingClientRect: () => ({ top: 0, bottom: 3000, left: 100, right: 800, width: 700, height: 3000 }) },
    posAtCoords: () => null,
  };
  assert.equal(liveAnalysis.computeVisibleDocViewport(nullHitView, { innerHeight: 900 }), null);

  // posAtCoords throws
  const throwingView = {
    state: { doc: { content: { size: 5000 } } },
    dom: { getBoundingClientRect: () => ({ top: 0, bottom: 3000, left: 100, right: 800, width: 700, height: 3000 }) },
    posAtCoords: () => { throw new Error('no layout'); },
  };
  assert.equal(liveAnalysis.computeVisibleDocViewport(throwingView, { innerHeight: 900 }), null);
});

test('computeVisibleDocViewport computes clamped { from, to, margin } from view.posAtCoords', () => {
  /** @type {Array<{ left: number, top: number }>} */
  const calls = [];
  const mockView = {
    state: { doc: { content: { size: 4000 } } },
    dom: { getBoundingClientRect: () => ({ top: -500, bottom: 2500, left: 100, right: 700, width: 600, height: 3000 }) },
    posAtCoords: (coords) => {
      calls.push(coords);
      // Map y coordinate linearly into doc positions
      if (coords.top < 100) return { pos: 600, inside: 590 };
      return { pos: 1400, inside: 1390 };
    },
  };

  const vp = liveAnalysis.computeVisibleDocViewport(mockView, { innerHeight: 900 });
  assert.deepEqual(vp, { from: 600, to: 1400, margin: DEFAULT_VIEWPORT_MARGIN });
  assert.equal(calls.length, 2);
  assert.ok(calls[0].left >= 100 && calls[0].left <= 700, 'probeX must lie within editor rect');
  assert.ok(calls[0].top >= 0 && calls[0].top <= 900, 'topY must lie within visible window');
  assert.ok(calls[1].top >= calls[0].top && calls[1].top <= 900, 'bottomY must lie within visible window');

  // Clamping to [0, doc.content.size] and custom margin
  const outOfRangeView = {
    state: { doc: { content: { size: 1000 } } },
    dom: { getBoundingClientRect: () => ({ top: 0, bottom: 1200, left: 0, right: 600, width: 600, height: 1200 }) },
    posAtCoords: (coords) => (coords.top < 100 ? { pos: -20 } : { pos: 9999 }),
  };
  assert.deepEqual(liveAnalysis.computeVisibleDocViewport(outOfRangeView, { innerHeight: 900 }, 250), {
    from: 0,
    to: 1000,
    margin: 250,
  });
});

// ---------------------------------------------------------------------------
// 2. Live app.js wiring: scroll updates viewport via rAF with 0 doc steps,
//    no-op scroll dispatches nothing, jsdom falls back to whole-doc, cleanup on switch
// ---------------------------------------------------------------------------
test('liveAnalysisPlugin scopes non-move decorations on scroll via rAF with 0 doc steps and cleans up on sample switch', async () => {
  const longMd = makeLongMarkdown(45);
  const shortMd = '# Short Doc\n\nSingle paragraph.\n';

  const { demoState, win } = await bootDemo('case=live-viewport-wiring', {
    analysisStatus: { enabled: true, url: 'http://127.0.0.1:9999' },
    samples: {
      'long-doc.md': longMd,
      'short-doc.md': shortMd,
    },
    onBatch: (items) => ({
      results: items.map((item, idx) => ({
        id: item.node_id,
        result: {
          node_id: item.node_id,
          signals: [
            {
              node_id: item.node_id,
              level: 'paragraph',
              kind: 'redundancy',
              overlay: 'redundancy',
              value: { other_node_id: items[(idx + 1) % items.length].node_id, similarity: 0.85 },
              confidence: 0.85,
              method_ref: 'rd/v1',
              layer: 'confirmed',
            },
          ],
        },
      })),
    }),
  });

  const editor = demoState.editor;
  const view = editor.view;
  const mdBefore = editor.getMarkdown();

  // Switch to paragraph granularity (D-218 defaults to sentence) and redundancy overlay -> in jsdom (zero-size rect), viewport is null so all blocks decorate (fallback).
  const granSelect = /** @type {HTMLSelectElement} */ (document.getElementById('granularity-select'));
  granSelect.value = 'paragraph';
  granSelect.dispatchEvent(new win.Event('change', { bubbles: true }));
  const overlaySelect = /** @type {HTMLSelectElement} */ (document.getElementById('overlay-select'));
  overlaySelect.value = 'redundancy';
  overlaySelect.dispatchEvent(new win.Event('change', { bubbles: true }));

  const fallbackCount = document.querySelectorAll('.ProseMirror .signal[data-signal-overlay="redundancy"]').length;
  assert.ok(fallbackCount >= 40, `jsdom fallback should decorate whole doc, got ${fallbackCount}`);

  // Now simulate real layout geometry on view.dom + view.posAtCoords so viewport scoping activates.
  const docSize = view.state.doc.content.size;
  let simulatedRange = { from: 0, to: Math.min(400, docSize) };
  view.dom.getBoundingClientRect = () => /** @type {any} */ ({
    top: 0,
    bottom: 6000,
    left: 50,
    right: 750,
    width: 700,
    height: 6000,
  });
  view.posAtCoords = (coords) => ({
    pos: coords.top < 100 ? simulatedRange.from : simulatedRange.to,
    inside: -1,
  });
  Object.defineProperty(win, 'innerHeight', { value: 900, configurable: true });

  // Intercept view.dispatch to count meta-only transactions and assert 0 doc steps.
  let viewportTxCount = 0;
  let docStepsTotal = 0;
  const origDispatch = view.dispatch.bind(view);
  view.dispatch = (tr) => {
    if (tr.getMeta('demo:liveViewport') !== undefined) viewportTxCount += 1;
    docStepsTotal += tr.steps.length;
    return origDispatch(tr);
  };

  // Trigger two rapid scroll events -> rAF should coalesce into a single viewport transaction.
  win.dispatchEvent(new win.Event('scroll'));
  win.dispatchEvent(new win.Event('scroll'));
  await new Promise((r) => setTimeout(r, 50));

  assert.equal(viewportTxCount, 1, 'rapid scroll events must coalesce via rAF into 1 viewport transaction');
  assert.equal(docStepsTotal, 0, 'viewport scroll update must produce 0 ProseMirror doc steps');
  assert.equal(editor.getMarkdown(), mdBefore);

  const topCount = document.querySelectorAll('.ProseMirror .signal[data-signal-overlay="redundancy"]').length;
  assert.ok(topCount > 0 && topCount < fallbackCount,
    `viewport-scoped decoration count (${topCount}) must be > 0 and strictly < total (${fallbackCount})`);

  // Dispatching another scroll with unchanged viewport must NOT dispatch any transaction.
  win.dispatchEvent(new win.Event('scroll'));
  await new Promise((r) => setTimeout(r, 50));
  assert.equal(viewportTxCount, 1, 'unchanged viewport must not dispatch redundant transactions');

  // Scroll to bottom region -> dispatches 1 new viewport transaction and updates decorated nodes.
  simulatedRange = { from: Math.max(0, docSize - 400), to: docSize };
  win.dispatchEvent(new win.Event('scroll'));
  await new Promise((r) => setTimeout(r, 50));
  assert.equal(viewportTxCount, 2, 'scrolling to a new region must dispatch 1 viewport transaction');
  assert.equal(docStepsTotal, 0, 'scrolling to bottom must still produce 0 doc steps');

  const bottomCount = document.querySelectorAll('.ProseMirror .signal[data-signal-overlay="redundancy"]').length;
  assert.ok(bottomCount > 0 && bottomCount < fallbackCount,
    `bottom viewport decoration count (${bottomCount}) must be > 0 and strictly < total (${fallbackCount})`);

  // Switch sample -> old editor's scroll listener must be cleaned up (no further dispatches to old view).
  const samplesSelect = /** @type {HTMLSelectElement} */ (document.getElementById('samples'));
  samplesSelect.value = 'short-doc.md';
  samplesSelect.dispatchEvent(new win.Event('change', { bubbles: true }));
  for (let i = 0; i < 200 && demoState.sample !== 'short-doc.md'; i += 1) {
    await new Promise((r) => setTimeout(r, 10));
  }
  await new Promise((r) => setTimeout(r, 80));

  const txAfterSwitch = viewportTxCount;
  simulatedRange = { from: 100, to: 500 };
  win.dispatchEvent(new win.Event('scroll'));
  await new Promise((r) => setTimeout(r, 50));
  assert.equal(viewportTxCount, txAfterSwitch, 'old editor scroll listener must be removed on sample switch');
});
