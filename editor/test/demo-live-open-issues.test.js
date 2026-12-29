// @ts-check
// R313/A826 (OV-03 live open issues — support & register):
// Live support (candidates: []) and register signals populate .issues-mount > .issues with
// clickable buttons that select & reveal the target block with zero ProseMirror doc steps;
// switching documents clears stale live issues; static mode (!liveAnalysisEnabled) is unchanged (I6).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { setupDom } from './dom.js';

const DEMO_DIR = fileURLToPath(new URL('../demo/', import.meta.url));
const DATA_DIR = fileURLToPath(new URL('../../examples/demo/', import.meta.url));
const INDEX_HTML = readFileSync(join(DEMO_DIR, 'index.html'), 'utf8');
const BODY_HTML = /<body>([\s\S]*)<\/body>/.exec(INDEX_HTML)[1].replace(/<script[\s\S]*?<\/script>/g, '');
const LEGEND = JSON.parse(readFileSync(join(DATA_DIR, 'legend.json'), 'utf8'));
const GENRE = JSON.parse(readFileSync(join(DATA_DIR, 'genre.json'), 'utf8'));
const SAMPLE_1_MD = readFileSync(join(DATA_DIR, 'synthetic-sample-1.md'), 'utf8');
const SAMPLE_2_MD = readFileSync(join(DATA_DIR, 'synthetic-sample-2.md'), 'utf8');
const SAMPLE_1_MOVES = JSON.parse(readFileSync(join(DATA_DIR, 'synthetic-sample-1.moves.json'), 'utf8'));

const jsonRes = (body, status = 200) => new Response(JSON.stringify(body), {
  status,
  headers: { 'content-type': 'application/json' },
});

/**
 * Boot an isolated instance of editor/demo/app.js in jsdom.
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

  const samples = opts.samples ?? { 'live-doc.md': SAMPLE_1_MD };
  const sampleNames = Object.keys(samples);
  const staticMoves = opts.staticMoves ?? {};
  const staticSupport = opts.staticSupport ?? {};
  const staticRegister = opts.staticRegister ?? {};

  let batchCalls = 0;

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
  await new Promise((r) => setTimeout(r, 100));
  assert.ok(demoState.editor, `demo editor should mount (${caseTag})`);

  return { win, demoState, getBatchCalls: () => batchCalls };
}

function readRenderedIssues() {
  return [...document.querySelectorAll('.issues-mount > .issues > li')].map((li) => ({
    kind: li.getAttribute('data-kind'),
    block: li.querySelector('button')?.getAttribute('data-block') ?? null,
    text: li.querySelector('button')?.textContent ?? li.textContent,
  }));
}

function blockStartPos(doc, index) {
  let pos = 0;
  for (let i = 0; i < index; i += 1) pos += doc.child(i).nodeSize;
  return pos;
}

test('live mode: support (candidates: []) and register signals populate .issues-mount > .issues, click selects & reveals with zero doc steps', async () => {
  const { demoState } = await bootDemo('ov03-live-basic', {
    analysisStatus: { enabled: true, url: 'http://127.0.0.1:9999' },
    onBatch: (items) => {
      /** @type {Map<string, number>} */
      const blockIdxByBase = new Map();
      const firstBlockId = String(items[0]?.node_id ?? '').replace(/::s\d+$/, '');
      const results = items.map((item) => {
        const baseId = String(item.node_id ?? '').replace(/::s\d+$/, '');
        if (!blockIdxByBase.has(baseId)) blockIdxByBase.set(baseId, blockIdxByBase.size);
        const bIdx = blockIdxByBase.get(baseId);
        const signals = [];
        if (bIdx === 0) {
          signals.push({ node_id: item.node_id, kind: 'move', level: 'paragraph', value: 'context', confidence: 0.9, method_ref: 'fast/move', layer: 'provisional' });
        }
        if (bIdx === 1) {
          signals.push({ node_id: item.node_id, kind: 'move', level: 'paragraph', value: 'gap', confidence: 0.85, method_ref: 'fast/move', layer: 'provisional' });
          // Unsupported claim (candidates: [])
          signals.push({ node_id: item.node_id, kind: 'support', level: 'paragraph', value: { candidates: [] }, confidence: 0.72, method_ref: 'sup/v1', layer: 'provisional' });
        }
        if (bIdx === 2) {
          signals.push({ node_id: item.node_id, kind: 'move', level: 'paragraph', value: 'method', confidence: 0.88, method_ref: 'fast/move', layer: 'confirmed' });
          // Supported claim (candidates non-empty -> must NOT appear as unsupported-claim)
          signals.push({
            node_id: item.node_id,
            kind: 'support',
            level: 'paragraph',
            value: { candidates: [{ node_id: firstBlockId, similarity: 0.81 }] },
            confidence: 0.81,
            method_ref: 'sup/v1',
            layer: 'confirmed',
          });
        }
        if (bIdx === 3) {
          signals.push({ node_id: item.node_id, kind: 'move', level: 'paragraph', value: 'finding', confidence: 0.91, method_ref: 'fast/move', layer: 'confirmed' });
          signals.push({ node_id: item.node_id, kind: 'register', level: 'paragraph', value: { feature: 'passive voice' }, confidence: 0.77, method_ref: 'reg/v1', layer: 'provisional' });
        }
        return { id: item.node_id, signals };
      });
      return { results };
    },
  });

  const issues = readRenderedIssues();
  const unsupported = issues.filter((i) => i.kind === 'unsupported-claim');
  const offRegister = issues.filter((i) => i.kind === 'off-register');
  assert.deepEqual(unsupported, [{ kind: 'unsupported-claim', block: '1', text: 'Unsupported claim' }]);
  assert.deepEqual(offRegister, [{ kind: 'off-register', block: '3', text: 'Off-register passage: passive voice' }]);

  const view = demoState.editor.view;
  const beforeMd = demoState.editor.getMarkdown();

  // Spy on view.dispatch and window.scrollBy (revealBelowHeader)
  /** @type {number[]} */
  const docSteps = [];
  const origDispatch = view.dispatch.bind(view);
  view.dispatch = (tr) => {
    docSteps.push(tr.steps.length);
    return origDispatch(tr);
  };

  /** @type {Array<[number, number]>} */
  const scrollCalls = [];
  const origScrollBy = window.scrollBy;
  window.scrollBy = (x, y) => { scrollCalls.push([x, y]); };

  // Give the target block DOM a rect above the header so revealBelowHeader scrolls
  const bar = document.querySelector('header.bar');
  bar.getBoundingClientRect = () => ({ top: 0, bottom: 48, left: 0, right: 1200, width: 1200, height: 48, x: 0, y: 0, toJSON: () => ({}) });

  const b1Btn = document.querySelector('.issues-mount > .issues > li[data-kind="unsupported-claim"] > button');
  const b3Btn = document.querySelector('.issues-mount > .issues > li[data-kind="off-register"] > button');
  assert.ok(b1Btn && b3Btn);

  const b1Dom = view.nodeDOM(blockStartPos(view.state.doc, 1));
  if (b1Dom instanceof Element) {
    b1Dom.getBoundingClientRect = () => ({ top: -120, bottom: -60, left: 0, right: 600, width: 600, height: 60, x: 0, y: -120, toJSON: () => ({}) });
  }
  b1Btn.click();
  assert.equal(view.state.doc.resolve(view.state.selection.from).index(0), 1, 'clicking unsupported-claim selects block 1');
  assert.ok(scrollCalls.length >= 1, 'revealBelowHeader invoked window.scrollBy for block 1');

  const b3Dom = view.nodeDOM(blockStartPos(view.state.doc, 3));
  if (b3Dom instanceof Element) {
    b3Dom.getBoundingClientRect = () => ({ top: 1400, bottom: 1480, left: 0, right: 600, width: 600, height: 80, x: 0, y: 1400, toJSON: () => ({}) });
  }
  const prevScrolls = scrollCalls.length;
  b3Btn.click();
  assert.equal(view.state.doc.resolve(view.state.selection.from).index(0), 3, 'clicking off-register selects block 3');
  assert.ok(scrollCalls.length > prevScrolls, 'revealBelowHeader invoked window.scrollBy for block 3');

  assert.ok(docSteps.length >= 2, 'selection transactions were dispatched');
  assert.ok(docSteps.every((n) => n === 0), `expected zero ProseMirror doc steps, got ${JSON.stringify(docSteps)}`);
  assert.equal(demoState.editor.getMarkdown(), beforeMd, 'document text must be untouched');

  window.scrollBy = origScrollBy;
  await demoState.editor.destroy();
});

test('live mode: switching documents clears stale live support/register issues', async () => {
  const { win, demoState } = await bootDemo('ov03-live-switch-doc', {
    analysisStatus: { enabled: true, url: 'http://127.0.0.1:9999' },
    samples: { 'doc-a.md': SAMPLE_1_MD, 'doc-b.md': SAMPLE_2_MD },
    onBatch: (items, callIndex) => {
      if (callIndex === 1) {
        return {
          results: [
            {
              id: items[1].node_id,
              signals: [
                { node_id: items[1].node_id, kind: 'support', level: 'paragraph', value: { candidates: [] }, confidence: 0.7, method_ref: 'sup/v1', layer: 'provisional' },
                { node_id: items[1].node_id, kind: 'register', level: 'paragraph', value: { feature: 'informal phrasing' }, confidence: 0.75, method_ref: 'reg/v1', layer: 'provisional' },
              ],
            },
          ],
        };
      }
      // Second document returns zero live support/register signals
      return { results: [] };
    },
  });

  const before = readRenderedIssues();
  assert.ok(before.some((i) => i.kind === 'unsupported-claim'), 'doc-a should have live unsupported-claim');
  assert.ok(before.some((i) => i.kind === 'off-register'), 'doc-a should have live off-register');

  // Switch to doc-b.md
  const select = /** @type {HTMLSelectElement} */ (document.getElementById('samples'));
  select.value = 'doc-b.md';
  select.dispatchEvent(new win.Event('change'));
  for (let i = 0; i < 200 && demoState.sample !== 'doc-b.md'; i += 1) {
    await new Promise((r) => setTimeout(r, 10));
  }
  await new Promise((r) => setTimeout(r, 100));
  assert.equal(demoState.sample, 'doc-b.md');

  const after = readRenderedIssues();
  assert.equal(after.some((i) => i.kind === 'unsupported-claim'), false, 'stale unsupported-claim must be cleared on doc switch');
  assert.equal(after.some((i) => i.kind === 'off-register'), false, 'stale off-register must be cleared on doc switch');

  await demoState.editor.destroy();
});

test('static mode (!liveAnalysisEnabled): open issues are byte-for-byte unchanged even when static support/register files exist (I6)', async () => {
  const { demoState, getBatchCalls } = await bootDemo('ov03-static-unchanged', {
    analysisStatus: { enabled: false, url: null },
    staticMoves: { 'live-doc.md': SAMPLE_1_MOVES },
    staticSupport: { 'live-doc.md': [{ block: 1, candidates: [] }] },
    staticRegister: { 'live-doc.md': [{ block: 2, feature: 'passive voice' }] },
  });

  assert.equal(getBatchCalls(), 0, 'no live batch calls in static mode');
  const issues = readRenderedIssues();
  assert.equal(issues.some((i) => i.kind === 'unsupported-claim'), false, 'static mode must not emit unsupported-claim');
  assert.equal(issues.some((i) => i.kind === 'off-register'), false, 'static mode must not emit off-register');
  assert.ok(issues.some((i) => i.kind === 'missing-move'), 'static mode still emits missing-move');
  assert.equal(issues.some((i) => i.kind === 'unlabeled'), false, 'D-216 suppresses Unlabeled passage spam');

  await demoState.editor.destroy();
});
