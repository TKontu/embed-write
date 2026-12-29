// @ts-check
// R313/A820 (D-200 Stage-1 UI, RE-09, RE-10, RE-11, RE-14, IN-01, IN-03, IN-04, D-197, I3, I4, I6, I8, I9):
// Live overlay/granularity/off controls and live support/register inspector wiring.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { setupDom } from './dom.js';
import * as liveAnalysis from '../demo/live-analysis.js';
import { registerFlag, supportEvidence } from '../src/inspector.js';

const DEMO_DIR = fileURLToPath(new URL('../demo/', import.meta.url));
const DATA_DIR = fileURLToPath(new URL('../../examples/demo/', import.meta.url));
const INDEX_HTML = readFileSync(join(DEMO_DIR, 'index.html'), 'utf8');
const BODY_HTML = /<body>([\s\S]*)<\/body>/.exec(INDEX_HTML)[1].replace(/<script[\s\S]*?<\/script>/g, '');
const LEGEND = JSON.parse(readFileSync(join(DATA_DIR, 'legend.json'), 'utf8'));
const GENRE = JSON.parse(readFileSync(join(DATA_DIR, 'genre.json'), 'utf8'));
const SAMPLE_MD = readFileSync(join(DATA_DIR, 'synthetic-sample-1.md'), 'utf8');
const SAMPLE_MOVES = JSON.parse(readFileSync(join(DATA_DIR, 'synthetic-sample-1.moves.json'), 'utf8'));

const jsonRes = (body, status = 200) => new Response(JSON.stringify(body), {
  status,
  headers: { 'content-type': 'application/json' },
});

/**
 * Minimal top-level ProseMirror-like doc fixture for pure unit tests.
 * @param {Array<{ id?: string, type?: string, text?: string }>} blocks
 */
function mockTopLevelDoc(blocks) {
  const children = blocks.map((b) => ({
    type: { name: b.type ?? 'paragraph' },
    attrs: b.id !== undefined ? { id: b.id } : {},
    textContent: b.text ?? '',
  }));
  return {
    childCount: children.length,
    child: (i) => children[i],
    forEach(fn) {
      let offset = 0;
      for (let i = 0; i < children.length; i += 1) {
        fn(children[i], offset, i);
        offset += 10;
      }
    },
  };
}

/**
 * Boot a fresh isolated instance of editor/demo/app.js in jsdom.
 * @param {string} caseTag
 * @param {{
 *   analysisStatus?: { enabled: boolean, url: string | null } | null,
 *   onBatch?: (items: any[], callIndex: number) => any,
 *   staticMoves?: Record<string, any[]>,
 *   staticSupport?: Record<string, any[]>,
 *   staticRegister?: Record<string, any[]>,
 *   samples?: Record<string, string>,
 * }} opts
 */
async function bootDemo(caseTag, opts = {}) {
  const win = setupDom();
  document.head.innerHTML = '<style id="legend-css"></style>';
  document.body.innerHTML = BODY_HTML;

  const samples = opts.samples ?? { 'live-doc.md': SAMPLE_MD };
  const sampleNames = Object.keys(samples);
  const staticMoves = opts.staticMoves ?? {};
  const staticSupport = opts.staticSupport ?? {};
  const staticRegister = opts.staticRegister ?? {};

  let batchCalls = 0;
  /** @type {any[][]} */
  const batchRequests = [];

  globalThis.fetch = async (url, init) => {
    const u = String(url);
    const method = (init?.method ?? 'GET').toUpperCase();
    if (u === '/api/analysis/status') {
      if (opts.analysisStatus === null) return jsonRes({ error: 'not found' }, 404);
      return jsonRes(opts.analysisStatus ?? { enabled: false, url: null });
    }
    if (u === '/api/analysis/batch' && method === 'POST') {
      const items = JSON.parse(String(init?.body ?? '[]'));
      batchCalls += 1;
      batchRequests.push(items);
      const payload = opts.onBatch ? opts.onBatch(items, batchCalls) : { results: [] };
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
    if (u.startsWith('/api/moves/')) {
      const name = decodeURIComponent(u.slice('/api/moves/'.length));
      if (name in staticMoves) return jsonRes(staticMoves[name]);
      return jsonRes({ error: 'not found' }, 404);
    }
    if (u.startsWith('/api/support/')) {
      const name = decodeURIComponent(u.slice('/api/support/'.length));
      if (name in staticSupport) return jsonRes(staticSupport[name]);
      return jsonRes({ error: 'not found' }, 404);
    }
    if (u.startsWith('/api/register/')) {
      const name = decodeURIComponent(u.slice('/api/register/'.length));
      if (name in staticRegister) return jsonRes(staticRegister[name]);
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

  return {
    win,
    demoState,
    getBatchCalls: () => batchCalls,
    batchRequests,
  };
}

/** Position of the start of top-level block `index` in a ProseMirror doc. */
function blockStartPos(doc, index) {
  let pos = 0;
  for (let i = 0; i < index; i += 1) pos += doc.child(i).nodeSize;
  return pos;
}

/** Collect all `.signal` elements inside `.ProseMirror`. */
function readSignalMarks() {
  return [...document.querySelectorAll('.ProseMirror .signal')].map((el) => ({
    kind: el.getAttribute('data-signal-kind'),
    overlay: el.getAttribute('data-signal-overlay'),
    level: el.getAttribute('data-signal-level'),
    layer: el.getAttribute('data-signal-layer'),
    move: el.getAttribute('data-move'),
    style: el.getAttribute('style') ?? '',
  }));
}

// ---------------------------------------------------------------------------
// 1. Pure helpers: filterLiveNonMoveSignals, buildLiveSupportFlags, buildLiveRegisterFlags
// ---------------------------------------------------------------------------
test('filterLiveNonMoveSignals enforces on/overlay/granularity, skips abstained/cautious/null/empty, and upholds I3/I4/I8/D-197', () => {
  assert.equal(typeof liveAnalysis.filterLiveNonMoveSignals, 'function', 'filterLiveNonMoveSignals must be exported');

  const signals = [
    // Move signal (must never be returned by filterLiveNonMoveSignals)
    { node_id: 'b1', level: 'paragraph', kind: 'move', value: 'context', confidence: 0.85, method_ref: 'fast/move', layer: 'provisional' },
    // Valid register paragraph signal (default level omitted -> 'paragraph')
    { node_id: 'b1', kind: 'register', value: { feature: 'colloquial phrasing' }, confidence: 0.78, method_ref: 'reg/v1', layer: 'provisional', color: '#ff0000' },
    // Valid register section signal
    { node_id: 'b0', level: 'section', kind: 'register', value: { feature: 'informal heading' }, confidence: 0.91, method_ref: 'reg/v1', layer: 'confirmed' },
    // Valid support paragraph signal (empty candidates = explicitly no evidence found)
    { node_id: 'b2', level: 'paragraph', kind: 'support', value: { candidates: [] }, confidence: 0.64, method_ref: 'sup/v1', layer: 'provisional' },
    // Valid redundancy paragraph signal
    { node_id: 'b3', level: 'paragraph', kind: 'redundancy', value: { other_node_id: 'b1', similarity: 0.88 }, confidence: 0.88, method_ref: 'rd/v1', layer: 'confirmed' },
    // Explicit overlay override
    { node_id: 'b2', level: 'paragraph', kind: 'lexical_shift', overlay: 'register', value: 'archaic idiom', confidence: 0.70, method_ref: 'reg/v2', layer: 'provisional' },
    // Skipped: abstained / cautious / null / empty
    { node_id: 'b4', level: 'paragraph', kind: 'register', value: { abstained: true, feature: 'slang' }, confidence: 0.5, method_ref: 'reg/v1', layer: 'provisional' },
    { node_id: 'b4', level: 'paragraph', kind: 'register', value: { status: 'cautious', feature: 'slang' }, confidence: 0.5, method_ref: 'reg/v1', layer: 'provisional' },
    { node_id: 'b4', level: 'paragraph', kind: 'register', value: null, confidence: 0.5, method_ref: 'reg/v1', layer: 'provisional' },
    { node_id: 'b4', level: 'paragraph', kind: 'register', value: '   ', confidence: 0.5, method_ref: 'reg/v1', layer: 'provisional' },
    { node_id: 'b4', level: 'paragraph', kind: 'register', value: {}, confidence: 0.5, method_ref: 'reg/v1', layer: 'provisional' },
    // Skipped: I4 violations
    { node_id: 'b4', level: 'paragraph', kind: 'register', value: 'casual', confidence: Number.NaN, method_ref: 'reg/v1', layer: 'provisional' },
    { node_id: 'b4', level: 'paragraph', kind: 'register', value: 'casual', confidence: 1.2, method_ref: 'reg/v1', layer: 'provisional' },
    { node_id: 'b4', level: 'paragraph', kind: 'register', value: 'casual', confidence: 0.8, method_ref: '', layer: 'provisional' },
    { node_id: 'b4', level: 'paragraph', kind: 'register', value: 'casual', confidence: 0.8, method_ref: 'reg/v1', layer: 'bogus' },
    // Skipped: I8 / D-197 forbidden vocabulary
    { node_id: 'b4', level: 'paragraph', kind: 'register', value: 'low quality phrasing', confidence: 0.8, method_ref: 'reg/v1', layer: 'provisional' },
    { node_id: 'b4', level: 'paragraph', kind: 'register', value: 'rewrite this sentence', confidence: 0.8, method_ref: 'reg/v1', layer: 'provisional' },
    { node_id: 'b4', level: 'paragraph', kind: 'register', value: { feature: 'filler phrase' }, confidence: 0.8, method_ref: 'reg/v1', layer: 'provisional' },
  ];

  // Off -> always []
  assert.deepEqual(liveAnalysis.filterLiveNonMoveSignals(signals, { on: false, overlay: 'register', granularity: 'paragraph' }), []);
  // Moves overlay -> always []
  assert.deepEqual(liveAnalysis.filterLiveNonMoveSignals(signals, { on: true, overlay: 'moves', granularity: 'paragraph' }), []);
  // Non-array -> []
  assert.deepEqual(liveAnalysis.filterLiveNonMoveSignals(/** @type {any} */ (null), { on: true, overlay: 'register', granularity: 'paragraph' }), []);

  // Register + paragraph
  const regPara = liveAnalysis.filterLiveNonMoveSignals(signals, { on: true, overlay: 'register', granularity: 'paragraph' });
  assert.equal(regPara.length, 2);
  assert.deepEqual(regPara.map((s) => s.node_id), ['b1', 'b2']);
  for (const s of regPara) {
    assert.equal(s.overlay, 'register');
    assert.equal(s.level, 'paragraph');
    assert.equal('color' in s, false, 'I3: must not compute or pass colour');
    assert.equal('colour' in s, false, 'I3: must not compute or pass colour');
  }

  // Register + section
  const regSec = liveAnalysis.filterLiveNonMoveSignals(signals, { on: true, overlay: 'register', granularity: 'section' });
  assert.equal(regSec.length, 1);
  assert.equal(regSec[0].node_id, 'b0');
  assert.equal(regSec[0].level, 'section');

  // Support + paragraph (empty candidates is valid, not skipped)
  const supPara = liveAnalysis.filterLiveNonMoveSignals(signals, { on: true, overlay: 'support', granularity: 'paragraph' });
  assert.equal(supPara.length, 1);
  assert.equal(supPara[0].node_id, 'b2');

  // Redundancy + paragraph
  const redPara = liveAnalysis.filterLiveNonMoveSignals(signals, { on: true, overlay: 'redundancy', granularity: 'paragraph' });
  assert.equal(redPara.length, 1);
  assert.equal(redPara[0].node_id, 'b3');
});

test('buildLiveSupportFlags maps node_id -> block, filters invalid/out-of-range/I4/I8/D-197, sorts deterministically, and is compatible with supportEvidence', () => {
  assert.equal(typeof liveAnalysis.buildLiveSupportFlags, 'function', 'buildLiveSupportFlags must be exported');

  const doc = mockTopLevelDoc([
    { id: 'b0', type: 'heading', text: 'Title' },
    { id: 'b1', type: 'paragraph', text: 'Claim paragraph.' },
    { id: 'b2', type: 'paragraph', text: 'Strong evidence paragraph.' },
    { id: 'b3', type: 'paragraph', text: 'Weaker evidence paragraph.' },
    { id: 'b4', type: 'paragraph', text: 'Unsupported claim paragraph.' },
  ]);

  const signals = [
    // Out-of-order block 4: explicit empty candidates ("No candidate evidence found")
    { node_id: 'b4', level: 'paragraph', kind: 'support', value: { candidates: [] }, confidence: 0.75, method_ref: 'sup/v1', layer: 'provisional' },
    // Block 1 provisional (should be superseded by confirmed below)
    {
      node_id: 'b1',
      level: 'paragraph',
      kind: 'support',
      value: { candidates: [{ node_id: 'b3', similarity: 0.55 }] },
      confidence: 0.90,
      method_ref: 'sup/fast',
      layer: 'provisional',
    },
    // Block 1 confirmed with mixed node_id + block + invalid candidates
    {
      node_id: 'b1',
      level: 'paragraph',
      kind: 'support',
      value: {
        candidates: [
          { node_id: 'b3', similarity: 0.62, excerpt: 'Weaker evidence' },
          { node_id: 'b2', score: 0.91, excerpt: 'Strong evidence' },
          { node_id: 'missing', score: 0.99 },
          { block: 99, score: 0.80 },
          { node_id: 'b0', score: Number.NaN },
          { node_id: 'b0', score: 1.4 },
        ],
      },
      confidence: 0.80,
      method_ref: 'sup/slow',
      layer: 'confirmed',
    },
    // Skipped: abstained / cautious / I4 violation / non-support
    { node_id: 'b2', level: 'paragraph', kind: 'support', value: { status: 'cautious', candidates: [] }, confidence: 0.6, method_ref: 'sup/v1', layer: 'provisional' },
    { node_id: 'b3', level: 'paragraph', kind: 'support', value: { candidates: [] }, confidence: -0.1, method_ref: 'sup/v1', layer: 'provisional' },
    { node_id: 'b2', level: 'paragraph', kind: 'move', value: 'context', confidence: 0.9, method_ref: 'mv/v1', layer: 'confirmed' },
  ];

  const flags = liveAnalysis.buildLiveSupportFlags(signals, doc);
  assert.equal(flags.length, 2);
  assert.deepEqual(flags.map((f) => f.block), [1, 4]);
  assert.deepEqual(flags[0].candidates.map((c) => ({ block: c.block, score: c.score })), [
    { block: 2, score: 0.91 },
    { block: 3, score: 0.62 },
  ]);
  assert.deepEqual(flags[1].candidates, []);

  // Strictly compatible with editor/src/inspector.js supportEvidence()
  const ev1 = supportEvidence(flags, 1);
  assert.deepEqual(ev1, { block: 1, candidates: [{ block: 2, score: 0.91 }, { block: 3, score: 0.62 }] });
  const ev4 = supportEvidence(flags, 4);
  assert.deepEqual(ev4, { block: 4, candidates: [] });
});

test('buildLiveRegisterFlags handles string/object values, sanitizes I8/D-197, resolves duplicates deterministically (ASCII <), and is compatible with registerFlag', () => {
  assert.equal(typeof liveAnalysis.buildLiveRegisterFlags, 'function', 'buildLiveRegisterFlags must be exported');

  const doc = mockTopLevelDoc([
    { id: 'b0', type: 'heading', text: 'Title' },
    { id: 'b1', type: 'paragraph', text: 'First paragraph.' },
    { id: 'b2', type: 'paragraph', text: 'Second paragraph.' },
    { id: 'b3', type: 'paragraph', text: 'Third paragraph.' },
  ]);

  const signals = [
    // Block 2: plain string value
    { node_id: 'b2', level: 'paragraph', kind: 'register', value: 'first-person pronoun', confidence: 0.72, method_ref: 'reg/v1', layer: 'provisional' },
    // Block 1: provisional vs confirmed -> confirmed wins
    { node_id: 'b1', level: 'paragraph', kind: 'register', value: { feature: 'informal idiom', note: 'spoken contraction', distance: 0.41 }, confidence: 0.95, method_ref: 'reg/fast', layer: 'provisional' },
    { node_id: 'b1', level: 'paragraph', kind: 'register', value: { feature: 'colloquial verb', note: 'conversational phrasing', distance: 0.63 }, confidence: 0.70, method_ref: 'reg/slow', layer: 'confirmed' },
    // Block 3: duplicate same layer & confidence -> ASCII `<` tie-break ('Zeta' < 'alpha')
    { node_id: 'b3', level: 'paragraph', kind: 'register', value: { feature: 'alpha phrasing', note: 'rewrite this' }, confidence: 0.80, method_ref: 'reg/v1', layer: 'provisional' },
    { node_id: 'b3', level: 'paragraph', kind: 'register', value: { feature: 'Zeta phrasing', note: 'archaic usage', distance: 0.52 }, confidence: 0.80, method_ref: 'reg/v1', layer: 'provisional' },
    // Skipped: abstained / cautious / I8 / D-197 / I4
    { node_id: 'b0', level: 'paragraph', kind: 'register', value: { status: 'cautious', feature: 'slang' }, confidence: 0.8, method_ref: 'reg/v1', layer: 'provisional' },
    { node_id: 'b0', level: 'paragraph', kind: 'register', value: 'quality score issue', confidence: 0.8, method_ref: 'reg/v1', layer: 'provisional' },
    { node_id: 'b0', level: 'paragraph', kind: 'register', value: 'filler text', confidence: 0.8, method_ref: 'reg/v1', layer: 'provisional' },
    { node_id: 'b0', level: 'paragraph', kind: 'register', value: 'casual', confidence: 0.8, method_ref: '', layer: 'provisional' },
  ];

  const flags = liveAnalysis.buildLiveRegisterFlags(signals, doc);
  assert.deepEqual(flags, [
    { block: 1, feature: 'colloquial verb', note: 'conversational phrasing', distance: 0.63 },
    { block: 2, feature: 'first-person pronoun' },
    { block: 3, feature: 'Zeta phrasing', note: 'archaic usage', distance: 0.52 },
  ]);

  // Strictly compatible with editor/src/inspector.js registerFlag()
  assert.deepEqual(registerFlag(flags, 1), { block: 1, feature: 'colloquial verb', note: 'conversational phrasing', distance: 0.63 });
  assert.deepEqual(registerFlag(flags, 2), { block: 2, feature: 'first-person pronoun' });
  assert.deepEqual(registerFlag(flags, 3), { block: 3, feature: 'Zeta phrasing', note: 'archaic usage', distance: 0.52 });
  assert.equal(registerFlag(flags, 0), null);
});

test('A819 nit: buildLiveBlockMoves filters status=cautious and breaks ties with ASCII <', () => {
  const doc = mockTopLevelDoc([
    { id: 'b0', type: 'paragraph', text: 'First.' },
    { id: 'b1', type: 'paragraph', text: 'Second.' },
  ]);
  const out = liveAnalysis.buildLiveBlockMoves([
    { node_id: 'b0', level: 'paragraph', kind: 'move', value: { status: 'cautious', move: 'context' }, confidence: 0.8, method_ref: 'm/1', layer: 'provisional' },
    { node_id: 'b1', level: 'paragraph', kind: 'move', value: 'alpha', confidence: 0.8, method_ref: 'm/1', layer: 'provisional' },
    { node_id: 'b1', level: 'paragraph', kind: 'move', value: 'Zeta', confidence: 0.8, method_ref: 'm/1', layer: 'provisional' },
  ], doc);
  assert.equal(out.length, 1);
  assert.equal(out[0].block, 1);
  assert.equal(out[0].move, 'Zeta', 'ASCII < places uppercase Zeta before lowercase alpha');
});

// ---------------------------------------------------------------------------
// 2. Live overlay & granularity switching (RE-09 / RE-10 / RE-11 / RE-14)
// ---------------------------------------------------------------------------
test('live overlays strictly obey Overlay selector, Granularity selector, and Overlay OFF with zero doc steps', async () => {
  const { demoState, win } = await bootDemo('case=live-overlays-granularity', {
    analysisStatus: { enabled: true, url: 'http://127.0.0.1:9999' },
    staticMoves: {},
    onBatch: (items) => {
      assert.ok(items.length >= 4, 'sample doc has at least 4 textblocks');
      return {
        results: [
          {
            id: items[0].node_id,
            result: {
              node_id: items[0].node_id,
              signals: [
                { node_id: items[0].node_id, level: 'section', kind: 'register', value: { feature: 'informal heading' }, confidence: 0.82, method_ref: 'reg/v1', layer: 'provisional' },
              ],
            },
          },
          {
            id: items[1].node_id,
            result: {
              node_id: items[1].node_id,
              signals: [
                { node_id: items[1].node_id, level: 'paragraph', kind: 'move', value: 'context', confidence: 0.88, method_ref: 'fast/move', layer: 'provisional' },
                { node_id: items[1].node_id, level: 'paragraph', kind: 'register', value: { feature: 'colloquial phrasing' }, confidence: 0.79, method_ref: 'reg/v1', layer: 'confirmed' },
              ],
            },
          },
          {
            id: items[2].node_id,
            result: {
              node_id: items[2].node_id,
              signals: [
                { node_id: items[2].node_id, level: 'paragraph', kind: 'support', value: { candidates: [{ node_id: items[1].node_id, similarity: 0.84 }] }, confidence: 0.84, method_ref: 'sup/v1', layer: 'provisional' },
              ],
            },
          },
          {
            id: items[3].node_id,
            result: {
              node_id: items[3].node_id,
              signals: [
                { node_id: items[3].node_id, level: 'paragraph', kind: 'redundancy', value: { other_node_id: items[1].node_id, similarity: 0.91 }, confidence: 0.91, method_ref: 'rd/v1', layer: 'confirmed' },
              ],
            },
          },
        ],
      };
    },
  });

  const editor = demoState.editor;
  const view = editor.view;
  const docBefore = editor.getMarkdown();
  let docChangedCount = 0;
  const origDispatch = view.dispatch.bind(view);
  view.dispatch = (tr) => {
    if (tr.docChanged) docChangedCount += 1;
    return origDispatch(tr);
  };

  // Switch to paragraph granularity (D-218 defaults to sentence) to verify paragraph-level overlays
  const overlaySelect = /** @type {HTMLSelectElement} */ (document.getElementById('overlay-select'));
  const granSelect = /** @type {HTMLSelectElement} */ (document.getElementById('granularity-select'));
  const overlayBtn = /** @type {HTMLButtonElement} */ (document.getElementById('overlay-btn'));
  assert.equal(granSelect.value, 'sentence', 'D-218 defaults granularity to sentence');
  granSelect.value = 'paragraph';
  granSelect.dispatchEvent(new win.Event('change', { bubbles: true }));

  // Paragraph mode (moves, paragraph, on): ONLY move marks, zero register/support/redundancy marks
  const defaultMarks = readSignalMarks();
  assert.equal(defaultMarks.length, 1, 'moves + paragraph + on should show only the 1 move mark');
  assert.equal(defaultMarks[0].overlay, 'moves');
  assert.equal(defaultMarks[0].kind, 'context');
  assert.equal(defaultMarks[0].level, 'paragraph');

  // Switch Overlay -> register (paragraph): ONLY register paragraph marks

  overlaySelect.value = 'register';
  overlaySelect.dispatchEvent(new win.Event('change', { bubbles: true }));
  const regParaMarks = readSignalMarks();
  assert.equal(regParaMarks.length, 1, 'register + paragraph should show only 1 register paragraph mark');
  assert.equal(regParaMarks[0].overlay, 'register');
  assert.equal(regParaMarks[0].level, 'paragraph');
  assert.equal(regParaMarks[0].move, null);

  // Switch Granularity -> section: ONLY register section marks
  granSelect.value = 'section';
  granSelect.dispatchEvent(new win.Event('change', { bubbles: true }));
  const regSecMarks = readSignalMarks();
  assert.equal(regSecMarks.length, 1, 'register + section should show only 1 register section mark');
  assert.equal(regSecMarks[0].overlay, 'register');
  assert.equal(regSecMarks[0].level, 'section');

  // Switch back to paragraph, then support -> ONLY support paragraph marks
  granSelect.value = 'paragraph';
  granSelect.dispatchEvent(new win.Event('change', { bubbles: true }));
  overlaySelect.value = 'support';
  overlaySelect.dispatchEvent(new win.Event('change', { bubbles: true }));
  const supMarks = readSignalMarks();
  assert.equal(supMarks.length, 1, 'support + paragraph should show only 1 support mark');
  assert.equal(supMarks[0].overlay, 'support');
  assert.equal(supMarks[0].level, 'paragraph');

  // Switch to redundancy -> ONLY redundancy paragraph marks
  overlaySelect.value = 'redundancy';
  overlaySelect.dispatchEvent(new win.Event('change', { bubbles: true }));
  const redMarks = readSignalMarks();
  assert.equal(redMarks.length, 1, 'redundancy + paragraph should show only 1 redundancy mark');
  assert.equal(redMarks[0].overlay, 'redundancy');
  assert.equal(redMarks[0].level, 'paragraph');

  // Toggle Overlay OFF -> 0 .signal elements (D-216 segmented [Overlays | Clean] toggle)
  const cleanBtn = win.document.getElementById('clean-btn');
  (cleanBtn ?? overlayBtn).click();
  assert.equal(readSignalMarks().length, 0, 'Overlay OFF must clear ALL live decorations');

  // Toggle Overlay ON -> restores active (redundancy, paragraph) marks
  overlayBtn.click();
  const restoredMarks = readSignalMarks();
  assert.equal(restoredMarks.length, 1, 'Overlay ON must restore active (redundancy, paragraph) marks');
  assert.equal(restoredMarks[0].overlay, 'redundancy');
  assert.equal(restoredMarks[0].level, 'paragraph');

  // Zero ProseMirror doc steps and Markdown unchanged
  assert.equal(docChangedCount, 0, 'overlay/granularity/off switching must produce zero doc steps');
  assert.equal(editor.getMarkdown(), docBefore);
});

// ---------------------------------------------------------------------------
// 3. Live IN-03 support & IN-04 register inspector + 4. Document switch cleanup
// ---------------------------------------------------------------------------
test('live support (IN-03) and register (IN-04) signals populate inspector on live-marked blocks and clear on doc switch', async () => {
  const secondDoc = '# Second report\n\nPlain paragraph in second document.\n';
  let currentDocTag = 'doc1';

  const { demoState, win } = await bootDemo('case=live-support-register-inspector', {
    analysisStatus: { enabled: true, url: 'http://127.0.0.1:9999' },
    samples: {
      'doc-1.md': SAMPLE_MD,
      'doc-2.md': secondDoc,
    },
    staticMoves: {},
    onBatch: (items) => {
      if (currentDocTag === 'doc2') {
        // Doc 2 returns ONLY a move signal (no support, no register) so we can confirm stale flags cleared
        return {
          results: [
            {
              id: items[1].node_id,
              result: {
                node_id: items[1].node_id,
                signals: [
                  { node_id: items[1].node_id, level: 'paragraph', kind: 'move', value: 'context', confidence: 0.85, method_ref: 'fast/move', layer: 'provisional' },
                ],
              },
            },
          ],
        };
      }
      /** @type {any[]} */
      const distinctBlocks = [];
      /** @type {Set<string>} */
      const seenBases = new Set();
      for (const it of items) {
        const base = String(it.node_id ?? '').replace(/::s\d+$/, '');
        if (!seenBases.has(base)) {
          seenBases.add(base);
          distinctBlocks.push(it);
        }
      }
      const b1 = distinctBlocks[1] ?? items[1];
      const b2 = distinctBlocks[2] ?? items[2];
      return {
        results: [
          {
            id: b1.node_id,
            result: {
              node_id: b1.node_id,
              signals: [
                { node_id: b1.node_id, level: 'paragraph', kind: 'move', value: 'finding', confidence: 0.90, method_ref: 'slow/move', layer: 'confirmed' },
                {
                  node_id: b1.node_id,
                  level: 'paragraph',
                  kind: 'support',
                  value: { candidates: [{ node_id: b2.node_id, similarity: 0.87 }] },
                  confidence: 0.87,
                  method_ref: 'sup/v1',
                  layer: 'confirmed',
                },
                {
                  node_id: b1.node_id,
                  level: 'paragraph',
                  kind: 'register',
                  value: { feature: 'conversational hedge', note: 'informal adverb', distance: 0.44 },
                  confidence: 0.79,
                  method_ref: 'reg/v1',
                  layer: 'provisional',
                },
              ],
            },
          },
          {
            id: b2.node_id,
            result: {
              node_id: b2.node_id,
              signals: [
                { node_id: b2.node_id, level: 'paragraph', kind: 'move', value: 'method', confidence: 0.81, method_ref: 'fast/move', layer: 'provisional' },
                {
                  node_id: b2.node_id,
                  level: 'paragraph',
                  kind: 'support',
                  value: { candidates: [] },
                  confidence: 0.72,
                  method_ref: 'sup/v1',
                  layer: 'provisional',
                },
              ],
            },
          },
        ],
      };
    },
  });

  const editor = demoState.editor;
  const view = editor.view;
  const mdBefore = editor.getMarkdown();

  // Switch to paragraph granularity so block-level live move/support/register inspector renders
  const granSelect2 = /** @type {HTMLSelectElement} */ (document.getElementById('granularity-select'));
  granSelect2.value = 'paragraph';
  granSelect2.dispatchEvent(new win.Event('change', { bubbles: true }));

  // Select block 1 (has live move + live support candidate + live register)
  const { Selection } = await import('@milkdown/prose/state');
  const sel1 = Selection.near(view.state.doc.resolve(blockStartPos(view.state.doc, 1) + 1));
  const tr1 = view.state.tr.setSelection(sel1);
  assert.equal(tr1.docChanged, false);
  view.dispatch(tr1);

  const supSection = document.querySelector('.inspector .inspector-support');
  assert.ok(supSection, 'IN-03 live support section must render in inspector');
  const supCandidate = document.querySelector('.inspector .inspector-support-candidate');
  assert.ok(supCandidate, 'IN-03 candidate evidence item must render');
  assert.equal(supCandidate.getAttribute('data-block'), '2');
  assert.match(supCandidate.textContent ?? '', /0\.87/);

  const regSection = document.querySelector('.inspector .inspector-register');
  assert.ok(regSection, 'IN-04 live register section must render in inspector');
  assert.match(document.querySelector('.inspector .inspector-register-feature')?.textContent ?? '', /conversational hedge/);
  assert.match(document.querySelector('.inspector .inspector-register-detail')?.textContent ?? '', /informal adverb/);
  assert.match(document.querySelector('.inspector .inspector-register-distance')?.textContent ?? '', /0\.44/);

  // Select block 2 (has live move + live empty support candidates -> "No candidate evidence found")
  const sel2 = Selection.near(view.state.doc.resolve(blockStartPos(view.state.doc, 2) + 1));
  view.dispatch(view.state.tr.setSelection(sel2));
  assert.equal(document.querySelector('.inspector .inspector-support-none')?.textContent, 'No candidate evidence found');
  assert.equal(document.querySelector('.inspector .inspector-register'), null);
  assert.equal(editor.getMarkdown(), mdBefore);

  // Switch document -> stale liveSupportFlags and liveRegisterFlags must be cleared
  currentDocTag = 'doc2';
  const samplesSelect = /** @type {HTMLSelectElement} */ (document.getElementById('samples'));
  samplesSelect.value = 'doc-2.md';
  samplesSelect.dispatchEvent(new win.Event('change', { bubbles: true }));
  for (let i = 0; i < 200 && demoState.sample !== 'doc-2.md'; i += 1) {
    await new Promise((r) => setTimeout(r, 10));
  }
  await new Promise((r) => setTimeout(r, 80));

  const view2 = demoState.editor.view;
  const selDoc2 = Selection.near(view2.state.doc.resolve(blockStartPos(view2.state.doc, 1) + 1));
  view2.dispatch(view2.state.tr.setSelection(selDoc2));

  assert.equal(document.querySelector('.inspector .inspector-support'), null, 'stale liveSupportFlags must not leak after doc switch');
  assert.equal(document.querySelector('.inspector .inspector-register'), null, 'stale liveRegisterFlags must not leak after doc switch');
});

// ---------------------------------------------------------------------------
// 5. Offline / static guard (I6)
// ---------------------------------------------------------------------------
test('I6 offline/static guard: when /api/analysis/status is disabled or absent, static demo behavior is unchanged', async () => {
  const { demoState, getBatchCalls } = await bootDemo('case=static-guard-i6', {
    analysisStatus: null,
    staticMoves: { 'live-doc.md': SAMPLE_MOVES },
    staticSupport: { 'live-doc.md': [{ block: 1, candidates: [{ block: 2, score: 0.77 }] }] },
    staticRegister: { 'live-doc.md': [{ block: 1, feature: 'static-register-feature' }] },
  });

  assert.equal(getBatchCalls(), 0, 'no /api/analysis/batch request in static mode');
  const granSelect3 = /** @type {HTMLSelectElement} */ (document.getElementById('granularity-select'));
  granSelect3.value = 'paragraph';
  granSelect3.dispatchEvent(new window.Event('change', { bubbles: true }));
  const view = demoState.editor.view;
  const { Selection } = await import('@milkdown/prose/state');
  view.dispatch(view.state.tr.setSelection(Selection.near(view.state.doc.resolve(blockStartPos(view.state.doc, 1) + 1))));

  assert.match(document.querySelector('.inspector .inspector-support-candidate')?.textContent ?? '', /0\.77/);
  assert.match(document.querySelector('.inspector .inspector-register-feature')?.textContent ?? '', /static-register-feature/);
});
