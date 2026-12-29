// @ts-check
// R313/A819 (D-200 Stage-1 UI, OV-01, OV-03, OV-04, IN-01, IN-05, DS-02, D-197, I3, I4, I6, I8, I9):
// Live analysis moves wired into Overview (minimap + open-issues) and Inspector (hover/focus + expert correction precedence).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { setupDom } from './dom.js';
import * as liveAnalysis from '../demo/live-analysis.js';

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
 *   samples?: Record<string, string>,
 *   initialCorrections?: Record<string, any[]>,
 * }} opts
 */
async function bootDemo(caseTag, opts = {}) {
  const win = setupDom();
  document.head.innerHTML = '<style id="legend-css"></style>';
  document.body.innerHTML = BODY_HTML;

  const samples = opts.samples ?? { 'live-doc.md': SAMPLE_MD };
  const sampleNames = Object.keys(samples);
  const staticMoves = opts.staticMoves ?? {};
  /** @type {Record<string, any[]>} */
  const correctionsStore = {};
  for (const name of sampleNames) {
    correctionsStore[name] = structuredClone(opts.initialCorrections?.[name] ?? []);
  }

  let batchCalls = 0;
  /** @type {any[][]} */
  const batchRequests = [];
  /** @type {Array<{ sample: string, body: any }>} */
  const correctionPuts = [];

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
    if (u.startsWith('/api/corrections/')) {
      const name = decodeURIComponent(u.slice('/api/corrections/'.length));
      if (method === 'PUT') {
        const body = JSON.parse(String(init?.body ?? '[]'));
        correctionsStore[name] = body;
        correctionPuts.push({ sample: name, body });
        return jsonRes({ saved: name, count: body.length });
      }
      return jsonRes(correctionsStore[name] ?? []);
    }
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
    correctionPuts,
    correctionsStore,
  };
}

/** Read minimap segments as `kind:start+count` strings. */
function readMinimapSegments() {
  return [...document.querySelectorAll('#minimap .minimap-segment')].map(
    (s) => `${s.getAttribute('data-signal-kind') ?? 'unlabeled'}:${s.getAttribute('data-start')}+${s.getAttribute('data-count')}`,
  );
}

/** Read inspector key-value fields. */
function readInspectorFields() {
  /** @type {Record<string, string>} */
  const out = {};
  for (const dd of document.querySelectorAll('.inspector dd[data-field]')) {
    const field = dd.getAttribute('data-field');
    if (field) out[field] = dd.textContent ?? '';
  }
  const methodLink = document.querySelector('.inspector > a');
  const corrected = document.querySelector('.inspector-corrected');
  return {
    fields: out,
    methodHref: methodLink?.getAttribute('href') ?? null,
    correctedText: corrected?.textContent ?? null,
    emptyText: document.querySelector('.inspector-empty')?.textContent ?? null,
  };
}

/** Position of the start of top-level block `index` in a ProseMirror doc. */
function blockStartPos(doc, index) {
  let pos = 0;
  for (let i = 0; i < index; i += 1) pos += doc.child(i).nodeSize;
  return pos;
}

// ---------------------------------------------------------------------------
// 1. Pure helper: buildLiveBlockMoves(signals, doc)
// ---------------------------------------------------------------------------
test('buildLiveBlockMoves maps node_id -> top-level block, filters invalid/abstained/non-move/non-paragraph, and resolves duplicates deterministically', () => {
  assert.equal(typeof liveAnalysis.buildLiveBlockMoves, 'function', 'buildLiveBlockMoves must be exported');
  const doc = mockTopLevelDoc([
    { id: 'b0', type: 'heading', text: 'Title' },
    { id: 'b1', type: 'paragraph', text: 'First paragraph.' },
    { id: 'b2', type: 'paragraph', text: 'Second paragraph.' },
    { id: 'b3', type: 'paragraph', text: 'Third paragraph.' },
    { id: 'b4', type: 'paragraph', text: 'Fourth paragraph.' },
  ]);

  const signals = [
    // Valid string value (provisional)
    { node_id: 'b1', level: 'paragraph', kind: 'move', value: 'context', confidence: 0.72, method_ref: 'fast/move-v1', layer: 'provisional' },
    // Duplicate on b1: confirmed outranks provisional even with lower confidence
    { node_id: 'b1', level: 'paragraph', kind: 'move', value: 'method', confidence: 0.65, method_ref: 'slow/move-v1', layer: 'confirmed' },
    // Duplicate on b1: confirmed with higher confidence outranks earlier confirmed
    { node_id: 'b1', level: 'paragraph', kind: 'move', value: 'gap', confidence: 0.91, method_ref: 'slow/move-v2', layer: 'confirmed' },
    // Duplicate on b2: same layer + same confidence -> lexicographical tie-break ('context' < 'finding')
    { node_id: 'b2', kind: 'move', value: { role: 'finding' }, confidence: 0.80, method_ref: 'fast/move-v1', layer: 'provisional' },
    { node_id: 'b2', level: 'paragraph', kind: 'move', value: { label: 'context' }, confidence: 0.80, method_ref: 'fast/move-v1', layer: 'provisional' },
    // Valid object { move } on b3 (out of order -> output must be sorted ascending)
    { node_id: 'b3', level: 'paragraph', kind: 'move', value: { move: 'finding' }, confidence: 0.88, method_ref: 'fast/move-v1', layer: 'provisional' },
    // Skipped: abstained / cautious / null / empty
    { node_id: 'b0', level: 'paragraph', kind: 'move', value: { abstained: true, move: 'context' }, confidence: 0.4, method_ref: 'fast/move-v1', layer: 'provisional' },
    { node_id: 'b4', level: 'paragraph', kind: 'move', value: null, confidence: 0.5, method_ref: 'fast/move-v1', layer: 'provisional' },
    { node_id: 'b4', level: 'paragraph', kind: 'move', value: '   ', confidence: 0.5, method_ref: 'fast/move-v1', layer: 'provisional' },
    // Skipped: non-move and non-paragraph
    { node_id: 'b0', level: 'paragraph', kind: 'redundancy', value: 'context', confidence: 0.9, method_ref: 'rd/v1', layer: 'provisional' },
    { node_id: 'b0', level: 'sentence', kind: 'move', value: 'context', confidence: 0.9, method_ref: 'fast/move-v1', layer: 'provisional' },
    { node_id: 'b0', level: 'section', kind: 'move', value: 'context', confidence: 0.9, method_ref: 'fast/move-v1', layer: 'provisional' },
    // Skipped: unknown node_id
    { node_id: 'missing-id', level: 'paragraph', kind: 'move', value: 'context', confidence: 0.9, method_ref: 'fast/move-v1', layer: 'provisional' },
    // Skipped: I4 violations
    { node_id: 'b0', level: 'paragraph', kind: 'move', value: 'context', confidence: Number.NaN, method_ref: 'fast/move-v1', layer: 'provisional' },
    { node_id: 'b0', level: 'paragraph', kind: 'move', value: 'context', confidence: 1.5, method_ref: 'fast/move-v1', layer: 'provisional' },
    { node_id: 'b0', level: 'paragraph', kind: 'move', value: 'context', confidence: 0.8, method_ref: '', layer: 'provisional' },
    { node_id: 'b0', level: 'paragraph', kind: 'move', value: 'context', confidence: 0.8, method_ref: 'fast/move-v1', layer: 'invalid' },
    // Skipped: I8 and D-197 forbidden vocabulary
    { node_id: 'b4', level: 'paragraph', kind: 'move', value: 'quality_score', confidence: 0.9, method_ref: 'fast/move-v1', layer: 'provisional' },
    { node_id: 'b4', level: 'paragraph', kind: 'move', value: 'filler', confidence: 0.9, method_ref: 'fast/move-v1', layer: 'provisional' },
    { node_id: 'b4', level: 'paragraph', kind: 'move', value: 'rewrite', confidence: 0.9, method_ref: 'fast/move-v1', layer: 'provisional' },
  ];

  const out = liveAnalysis.buildLiveBlockMoves(signals, doc);
  assert.deepEqual(out, [
    { block: 1, move: 'gap', confidence: 0.91, layer: 'confirmed', method_ref: 'slow/move-v2', overlay: 'moves', level: 'paragraph' },
    { block: 2, move: 'context', confidence: 0.80, layer: 'provisional', method_ref: 'fast/move-v1', overlay: 'moves', level: 'paragraph' },
    { block: 3, move: 'finding', confidence: 0.88, layer: 'provisional', method_ref: 'fast/move-v1', overlay: 'moves', level: 'paragraph' },
  ]);
  for (const entry of out) {
    assert.equal('color' in entry, false, 'I3: must not invent color');
    assert.equal('colour' in entry, false, 'I3: must not invent colour');
  }
});

// ---------------------------------------------------------------------------
// 2. Live overview (OV-01 / OV-03 / OV-04) + 3. Live inspector (IN-01)
// ---------------------------------------------------------------------------
test('live move signals populate OV-01 minimap (collapsed by default per OV-04), OV-03 open-issues, and IN-01 inspector with zero doc steps', async () => {
  const { win, demoState, getBatchCalls } = await bootDemo('case=live-ov-in', {
    analysisStatus: { enabled: true, url: 'http://127.0.0.1:9999' },
    staticMoves: {}, // no static .moves.json sidecar
    onBatch: (items) => {
      assert.ok(items.length >= 3, 'sample doc has at least 3 textblocks');
      return {
        results: [
          {
            id: items[0].node_id,
            result: {
              node_id: items[0].node_id,
              signals: [
                { node_id: items[0].node_id, level: 'paragraph', kind: 'move', value: 'context', confidence: 0.84, method_ref: 'fast/move-v1', layer: 'provisional' },
              ],
            },
          },
          {
            id: items[1].node_id,
            result: {
              node_id: items[1].node_id,
              signals: [
                { node_id: items[1].node_id, level: 'paragraph', kind: 'move', value: 'method', confidence: 0.93, method_ref: 'slow/move-v1', layer: 'confirmed' },
              ],
            },
          },
        ],
      };
    },
  });

  try {
    assert.equal(getBatchCalls(), 1, 'live batch should run on load');
    const editor = demoState.editor;
    const beforeMd = editor.getMarkdown();
    const blockCount = editor.view.state.doc.childCount;
    assert.ok(blockCount >= 3);

    // OV-04: minimap starts collapsed
    const minimapMount = document.getElementById('minimap');
    assert.equal(minimapMount.dataset.expanded, 'false', 'OV-04: minimap collapsed by default');
    assert.equal(minimapMount.querySelector('.minimap').hidden, true);

    // OV-01: expand minimap and verify exact live segments
    minimapMount.querySelector('.minimap-toggle').click();
    assert.equal(minimapMount.dataset.expanded, 'true');
    assert.equal(minimapMount.querySelector('.minimap').hidden, false);
    assert.deepEqual(readMinimapSegments(), [
      'context:0+1',
      'method:1+1',
      `unlabeled:2+${blockCount - 2}`,
    ]);

    // OV-03: open-issues lists missing moves (Gap, Finding) and unlabeled passage at block 2
    const issueItems = [...document.querySelectorAll('.issues li')].map((li) => ({
      kind: li.dataset.kind,
      text: li.textContent,
      block: li.querySelector('button')?.dataset.block ?? null,
    }));
    assert.ok(issueItems.some((i) => i.kind === 'missing-move' && i.text === 'Missing move: Gap'));
    assert.ok(issueItems.some((i) => i.kind === 'missing-move' && i.text === 'Missing move: Finding'));
    assert.ok(!issueItems.some((i) => i.text === 'Missing move: Context'));
    assert.ok(!issueItems.some((i) => i.text === 'Missing move: Method'));
    assert.equal(document.querySelector('.issues button[data-block="2"]'), null, 'D-216 suppresses Unlabeled passage spam');
    assert.equal(editor.getMarkdown(), beforeMd, 'overview rendering must not mutate document');

    // Switch to paragraph granularity so block-level inspector renders on hover
    const granSelect = /** @type {HTMLSelectElement} */ (document.getElementById('granularity-select'));
    granSelect.value = 'paragraph';
    granSelect.dispatchEvent(new win.Event('change', { bubbles: true }));

    // IN-01: hover block 0 (provisional context) and block 1 (confirmed method)
    const block0Dom = /** @type {HTMLElement} */ (editor.view.nodeDOM(blockStartPos(editor.view.state.doc, 0)));
    const block1Dom = /** @type {HTMLElement} */ (editor.view.nodeDOM(blockStartPos(editor.view.state.doc, 1)));
    assert.ok(block0Dom && block1Dom, 'block DOM nodes should exist');

    block0Dom.dispatchEvent(new win.MouseEvent('mouseover', { bubbles: true }));
    let insp = readInspectorFields();
    assert.equal(insp.fields.signal, 'Move');
    assert.equal(insp.fields.value, 'Context');
    assert.equal(insp.fields.confidence, '0.84');
    assert.equal(insp.fields.layer, 'provisional');
    assert.equal(insp.methodHref, '#method-context');

    block1Dom.dispatchEvent(new win.MouseEvent('mouseover', { bubbles: true }));
    insp = readInspectorFields();
    assert.equal(insp.fields.signal, 'Move');
    assert.equal(insp.fields.value, 'Method');
    assert.equal(insp.fields.confidence, '0.93');
    assert.equal(insp.fields.layer, 'confirmed');
    assert.equal(insp.methodHref, '#method-method');

    assert.equal(editor.getMarkdown(), beforeMd, 'live analysis & inspection must emit zero doc steps');
  } finally {
    await demoState.editor.destroy();
  }
});

// ---------------------------------------------------------------------------
// 4. Expert-correction precedence (IN-05 / DS-02) over subsequent live batches
// ---------------------------------------------------------------------------
test('IN-05 / DS-02: expert correction on live-marked block updates overview & inspector and survives subsequent live /v1/batch updates', async () => {
  let batchPhase = 1;
  const { demoState, correctionPuts } = await bootDemo('case=live-in05', {
    analysisStatus: { enabled: true, url: 'http://127.0.0.1:9999' },
    staticMoves: {},
    onBatch: (items) => {
      if (batchPhase === 1) {
        return {
          results: [
            {
              id: items[0].node_id,
              result: {
                node_id: items[0].node_id,
                signals: [
                  { node_id: items[0].node_id, level: 'paragraph', kind: 'move', value: 'context', confidence: 0.78, method_ref: 'fast/move-v1', layer: 'provisional' },
                ],
              },
            },
            {
              id: items[1].node_id,
              result: {
                node_id: items[1].node_id,
                signals: [
                  { node_id: items[1].node_id, level: 'paragraph', kind: 'move', value: 'method', confidence: 0.91, method_ref: 'slow/move-v1', layer: 'confirmed' },
                ],
              },
            },
          ],
        };
      }
      // Phase 2: subsequent live batch tries to overwrite block 1 with a confirmed 'finding' signal
      return {
        results: [
          {
            id: items[0].node_id,
            result: {
              node_id: items[0].node_id,
              signals: [
                { node_id: items[0].node_id, level: 'paragraph', kind: 'move', value: 'context', confidence: 0.80, method_ref: 'fast/move-v2', layer: 'provisional' },
              ],
            },
          },
          {
            id: items[1].node_id,
            result: {
              node_id: items[1].node_id,
              signals: [
                { node_id: items[1].node_id, level: 'paragraph', kind: 'move', value: 'finding', confidence: 0.99, method_ref: 'slow/move-v2', layer: 'confirmed' },
              ],
            },
          },
        ],
      };
    },
  });

  try {
    const editor = demoState.editor;
    const { Selection } = await import('@milkdown/prose/state');

    // Expand minimap first to confirm state preservation across correction & live batch
    const minimapMount = document.getElementById('minimap');
    minimapMount.querySelector('.minimap-toggle').click();
    assert.equal(minimapMount.dataset.expanded, 'true');

    // Switch to paragraph granularity so block-level Correct label control renders
    const granSelect2 = /** @type {HTMLSelectElement} */ (document.getElementById('granularity-select'));
    granSelect2.value = 'paragraph';
    granSelect2.dispatchEvent(new window.Event('change', { bubbles: true }));

    // Select block 1 so the inspector shows the "Correct label" control
    const pos1 = blockStartPos(editor.view.state.doc, 1);
    editor.view.dispatch(editor.view.state.tr.setSelection(Selection.near(editor.view.state.doc.resolve(pos1 + 1))));

    const select = /** @type {HTMLSelectElement | null} */ (document.querySelector('.inspector-correct-select'));
    const saveBtn = /** @type {HTMLButtonElement | null} */ (document.querySelector('.inspector-correct-save'));
    assert.ok(select && saveBtn, 'inspector should render Correct label control for selected live-marked block');
    assert.equal(select.value, 'method');

    // Expert corrects block 1 from 'method' -> 'gap'
    select.value = 'gap';
    saveBtn.click();
    await new Promise((r) => setTimeout(r, 40));

    assert.equal(correctionPuts.length, 1, 'correction PUT should persist');
    assert.equal(correctionPuts[0].body[0].block, 1);
    assert.equal(correctionPuts[0].body[0].label, 'gap');
    assert.equal(correctionPuts[0].body[0].previous, 'method');

    // Minimap, issues, and inspector reflect the expert correction immediately
    const blockCount = editor.view.state.doc.childCount;
    assert.deepEqual(readMinimapSegments(), [
      'context:0+1',
      'gap:1+1',
      `unlabeled:2+${blockCount - 2}`,
    ]);
    assert.equal(minimapMount.dataset.expanded, 'true', 'OV-04 expanded state preserved');
    assert.ok(![...document.querySelectorAll('.issues li')].some((li) => li.textContent === 'Missing move: Gap'));

    let insp = readInspectorFields();
    assert.equal(insp.fields.value, 'Gap');
    assert.equal(insp.fields.layer, 'expert correction');
    assert.match(insp.correctedText ?? '', /Corrected by expert \(was Method\)/);
    assert.equal(insp.methodHref, '#method-gap');

    // Trigger a subsequent live /api/analysis/batch update (phase 2) via a small doc edit
    batchPhase = 2;
    const endPos = editor.view.state.doc.content.size - 1;
    editor.view.dispatch(editor.view.state.tr.insertText(' ', endPos));
    await new Promise((r) => setTimeout(r, 260));

    // Expert correction on block 1 MUST survive the subsequent confirmed live signal!
    assert.deepEqual(readMinimapSegments(), [
      'context:0+1',
      'gap:1+1',
      `unlabeled:2+${blockCount - 2}`,
    ]);
    insp = readInspectorFields();
    assert.equal(insp.fields.value, 'Gap', 'expert correction must outrank subsequent confirmed live move');
    assert.equal(insp.fields.layer, 'expert correction');
  } finally {
    await demoState.editor.destroy();
  }
});

// ---------------------------------------------------------------------------
// 5. Offline / static guard (I6) + Document switch cleanup
// ---------------------------------------------------------------------------
test('I6: when /api/analysis/status is disabled or absent, static demo behavior is completely unchanged', async () => {
  const { demoState, getBatchCalls } = await bootDemo('case=static-i6', {
    analysisStatus: { enabled: false, url: null },
    samples: { 'synthetic-sample-1.md': SAMPLE_MD },
    staticMoves: { 'synthetic-sample-1.md': SAMPLE_MOVES },
  });

  try {
    assert.equal(getBatchCalls(), 0, 'must not call /api/analysis/batch when disabled');
    const minimapMount = document.getElementById('minimap');
    assert.equal(minimapMount.dataset.expanded, 'false');
    const segs = readMinimapSegments();
    assert.ok(segs.length > 0, 'static sidecar minimap segments still render');
    assert.ok(segs.some((s) => !s.startsWith('unlabeled:')), 'static sidecar moves are shown');
  } finally {
    await demoState.editor.destroy();
  }
});

test('switching documents clears stale live move state from the previous document', async () => {
  const secondDoc = '# Second\n\nOnly one paragraph here.\n';
  let currentSample = 'doc-a.md';
  const { win, demoState } = await bootDemo('case=doc-switch', {
    analysisStatus: { enabled: true, url: 'http://127.0.0.1:9999' },
    samples: { 'doc-a.md': SAMPLE_MD, 'doc-b.md': secondDoc },
    staticMoves: {},
    onBatch: (items) => {
      if (currentSample === 'doc-a.md') {
        return {
          results: [
            {
              id: items[0].node_id,
              result: {
                node_id: items[0].node_id,
                signals: [
                  { node_id: items[0].node_id, level: 'paragraph', kind: 'move', value: 'context', confidence: 0.85, method_ref: 'fast/move-v1', layer: 'provisional' },
                ],
              },
            },
          ],
        };
      }
      // doc-b returns no live moves -> must not retain doc-a's context label
      return { results: [] };
    },
  });

  try {
    assert.ok(readMinimapSegments()[0].startsWith('context:0+1'));
    currentSample = 'doc-b.md';
    const picker = /** @type {HTMLSelectElement} */ (document.getElementById('samples'));
    picker.value = 'doc-b.md';
    picker.dispatchEvent(new win.Event('change'));
    await new Promise((r) => setTimeout(r, 140));
    assert.equal(demoState.sample, 'doc-b.md');
    assert.deepEqual(readMinimapSegments(), ['unlabeled:0+2'], 'stale live moves from doc-a must be cleared');
  } finally {
    await demoState.editor.destroy();
  }
});
