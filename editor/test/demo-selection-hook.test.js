// @ts-check
// R313/A872 (IA-04, D-210 Priority #1, I3, I4, I6, I8, I9, D-197):
// Selection hook live wiring in the Stage-1 browser Workbench:
// - Selecting a non-empty passage in rich view enables #propose-rewrite-btn and lists overlapping signals.
// - Collapsing selection or selecting whitespace-only text disables #propose-rewrite-btn and clears signals.
// - Switching to source view (showSource()) or loading a read-only document disables #propose-rewrite-btn.
// - Clicking #propose-rewrite-btn produces 0 ProseMirror doc steps, 0 network calls (I6/I9), and shows
//   a G-02-gated status message without I8/D-197 directive or score wording.
// - Static placement pages (buildStaticPage) do not mount or break on the selection panel.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { TextSelection } from '@milkdown/prose/state';
import { setupDom } from './dom.js';
import { buildStaticPage } from '../demo/build-static.js';

const DEMO_DIR = fileURLToPath(new URL('../demo/', import.meta.url));
const DATA_DIR = fileURLToPath(new URL('../../examples/demo/', import.meta.url));
const INDEX_HTML = readFileSync(join(DEMO_DIR, 'index.html'), 'utf8');
const BODY_HTML = /<body>([\s\S]*)<\/body>/.exec(INDEX_HTML)[1].replace(/<script[\s\S]*?<\/script>/g, '');
const LEGEND = JSON.parse(readFileSync(join(DATA_DIR, 'legend.json'), 'utf8'));
const GENRE = JSON.parse(readFileSync(join(DATA_DIR, 'genre.json'), 'utf8'));

const FORBIDDEN_I8_RE = /quality|score|coherence|correct/i;

const SAMPLE_MD = [
  '# Synthetic Report',
  '',
  'First paragraph introduces the measurement protocol in neutral prose.',
  '',
  'Second paragraph repeats the measurement protocol details for comparison.',
  '',
  'Third paragraph summarises the observed counts.',
].join('\n') + '\n';

const jsonRes = (body, status = 200) => new Response(JSON.stringify(body), {
  status,
  headers: { 'content-type': 'application/json' },
});

/** Position of the start of top-level block `index` in a ProseMirror doc. */
function blockStartPos(doc, index) {
  let pos = 0;
  for (let i = 0; i < index; i += 1) pos += doc.child(i).nodeSize;
  return pos;
}

/**
 * Boot an isolated instance of editor/demo/app.js in jsdom.
 * @param {string} caseTag
 * @param {{
 *   analysisStatus?: { enabled: boolean, url: string | null } | null,
 *   onBatch?: (items: any[], callIndex: number) => any,
 *   staticMoves?: Record<string, any[]>,
 *   samples?: Record<string, string>,
 * }} [opts]
 */
async function bootDemo(caseTag, opts = {}) {
  const win = setupDom();
  document.head.innerHTML = '<style id="legend-css"></style>';
  document.body.innerHTML = BODY_HTML;

  const samples = opts.samples ?? { 'selection-doc.md': SAMPLE_MD };
  const sampleNames = Object.keys(samples);
  const staticMoves = opts.staticMoves ?? {};

  let batchCalls = 0;
  /** @type {Array<{ url: string, method: string }>} */
  const fetchLog = [];

  globalThis.fetch = async (url, init) => {
    const u = String(url);
    const method = (init?.method ?? 'GET').toUpperCase();
    fetchLog.push({ url: u, method });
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
    fetchLog,
    getBatchCalls: () => batchCalls,
  };
}

// ---------------------------------------------------------------------------
// 1. Selecting a non-empty passage enables #propose-rewrite-btn and shows live signals
// ---------------------------------------------------------------------------
test('IA-04: selecting a non-empty passage in rich view enables #propose-rewrite-btn and lists overlapping live signals', async () => {
  const { demoState } = await bootDemo('ia04-live-select', {
    analysisStatus: { enabled: true, url: 'http://127.0.0.1:9999' },
    onBatch: (items) => ({
      results: items.map((item, idx) => ({
        id: item.node_id,
        signals: idx === 1 && items[2]
          ? [{
              node_id: item.node_id,
              kind: 'redundancy',
              level: 'paragraph',
              value: { other_node_id: items[2].node_id, similarity: 0.87 },
              confidence: 0.87,
              method_ref: 'rd/v1',
              layer: 'confirmed',
            }]
          : [],
      })),
    }),
  });

  const panel = document.getElementById('selection-hook-panel');
  const btn = /** @type {HTMLButtonElement | null} */ (document.getElementById('propose-rewrite-btn'));
  const list = document.getElementById('selection-signals-list');
  assert.ok(panel, '#selection-hook-panel must exist');
  assert.equal(panel.hidden, false, '#selection-hook-panel must be visible on live workbench');
  assert.ok(btn, '#propose-rewrite-btn must exist');
  assert.ok(list, '#selection-signals-list must exist');

  // Initially collapsed -> disabled
  assert.equal(btn.disabled, true, 'button must start disabled on collapsed selection');

  // Select non-empty text in block 1 (first paragraph, which has the redundancy signal)
  const view = demoState.editor.view;
  const p1Start = blockStartPos(view.state.doc, 1) + 1;
  const p1End = p1Start + 15;
  view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, p1Start, p1End)));

  assert.equal(btn.disabled, false, 'selecting a non-empty passage must enable #propose-rewrite-btn');
  assert.equal(demoState.selectionSnapshot?.canProposeRewrite, true);
  assert.equal(demoState.selectionSnapshot?.signals.length, 1);

  const items = [...list.querySelectorAll('li')];
  assert.equal(items.length, 1, 'should render one overlapping signal');
  assert.equal(items[0].getAttribute('data-signal-kind'), 'redundancy');
  assert.equal(items[0].getAttribute('data-signal-layer'), 'confirmed');
  assert.equal(items[0].getAttribute('data-signal-level'), 'paragraph');
  assert.match(items[0].textContent ?? '', /redundancy/i);
  assert.match(items[0].textContent ?? '', /confirmed/i);
  assert.match(items[0].textContent ?? '', /paragraph/i);
  assert.equal(FORBIDDEN_I8_RE.test(items[0].textContent ?? ''), false, 'I8: no aggregate score wording');

  // Select passage in block 3 (no signals) -> button still enabled, empty-state shown
  const p3Start = blockStartPos(view.state.doc, 3) + 1;
  const p3End = p3Start + 12;
  view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, p3Start, p3End)));
  assert.equal(btn.disabled, false, 'selecting passage with 0 signals still allows propose rewrite');
  assert.equal(list.querySelectorAll('li').length, 0);
  const emptyNote = document.getElementById('selection-signals-empty');
  assert.ok(emptyNote && !emptyNote.hidden, 'empty-state note must be visible when 0 signals overlap');
});

// ---------------------------------------------------------------------------
// 2. Collapsing selection or whitespace-only selection disables #propose-rewrite-btn
// ---------------------------------------------------------------------------
test('IA-04: collapsing selection or selecting whitespace-only text disables #propose-rewrite-btn and clears passage signals', async () => {
  const { demoState } = await bootDemo('ia04-collapse-ws', {
    samples: {
      'ws.md': '# Heading\n\nWord   gap here.\n',
    },
    staticMoves: {
      'ws.md': [{ block: 1, move: 'context' }],
    },
  });

  const btn = /** @type {HTMLButtonElement} */ (document.getElementById('propose-rewrite-btn'));
  const list = /** @type {HTMLElement} */ (document.getElementById('selection-signals-list'));
  const view = demoState.editor.view;

  // Select "Word" in block 1 -> enabled + static overlay signal shown
  const p1Start = blockStartPos(view.state.doc, 1) + 1;
  view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, p1Start, p1Start + 4)));
  assert.equal(btn.disabled, false);
  assert.equal(list.querySelectorAll('li').length, 1, 'static overlay signal should appear for selected block');
  assert.equal(list.querySelector('li')?.getAttribute('data-signal-kind'), 'context');

  // Select whitespace-only (" ") between "Word" and "gap" -> disabled
  const p1Text = view.state.doc.child(1).textContent;
  const spaceIdx = p1Text.indexOf(' ');
  assert.ok(spaceIdx >= 0);
  view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, p1Start + spaceIdx, p1Start + spaceIdx + 1)));
  assert.equal(btn.disabled, true, 'whitespace-only selection must disable #propose-rewrite-btn');
  assert.equal(demoState.selectionSnapshot?.canProposeRewrite, false);

  // Collapse cursor -> disabled
  view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, p1Start, p1Start)));
  assert.equal(btn.disabled, true, 'collapsed selection must disable #propose-rewrite-btn');
  assert.equal(list.querySelectorAll('li').length, 0, 'collapsed selection clears passage signals list');
});

// ---------------------------------------------------------------------------
// 3. Source view and read-only documents disable #propose-rewrite-btn
// ---------------------------------------------------------------------------
test('IA-04: switching to source view disables #propose-rewrite-btn and switching back restores it', async () => {
  const { demoState } = await bootDemo('ia04-source-view');
  const btn = /** @type {HTMLButtonElement} */ (document.getElementById('propose-rewrite-btn'));
  const sourceBtn = /** @type {HTMLButtonElement} */ (document.getElementById('source-btn'));
  const view = demoState.editor.view;

  const p1Start = blockStartPos(view.state.doc, 1) + 1;
  view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, p1Start, p1Start + 10)));
  assert.equal(btn.disabled, false);

  // Toggle into source view
  sourceBtn.click();
  assert.equal(demoState.editor.isSourceView(), true);
  assert.equal(btn.disabled, true, 'source view must disable #propose-rewrite-btn');
  assert.equal(demoState.selectionSnapshot?.canProposeRewrite, false);

  // Toggle back to rich view and re-select
  sourceBtn.click();
  assert.equal(demoState.editor.isSourceView(), false);
  const p1StartAfter = blockStartPos(demoState.editor.view.state.doc, 1) + 1;
  demoState.editor.view.dispatch(
    demoState.editor.view.state.tr.setSelection(TextSelection.create(demoState.editor.view.state.doc, p1StartAfter, p1StartAfter + 10)),
  );
  assert.equal(btn.disabled, false, 'returning to rich view restores #propose-rewrite-btn on selection');
});

test('IA-04: read-only document keeps #propose-rewrite-btn disabled even when text is selected', async () => {
  // Unparseable/raw HTML fallback triggers read-only mode in createEditor (AP-08), or non-editable view.
  const { demoState } = await bootDemo('ia04-readonly');
  const btn = /** @type {HTMLButtonElement} */ (document.getElementById('propose-rewrite-btn'));
  const view = demoState.editor.view;

  // Simulate read-only view (editable: () => false)
  view.setProps({ editable: () => false });
  const p1Start = blockStartPos(view.state.doc, 1) + 1;
  view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, p1Start, p1Start + 10)));

  assert.equal(view.editable, false);
  assert.equal(btn.disabled, true, 'read-only editor must keep #propose-rewrite-btn disabled');
  assert.equal(demoState.selectionSnapshot?.canProposeRewrite, false);
});

// ---------------------------------------------------------------------------
// 4. Clicking #propose-rewrite-btn: 0 doc steps, 0 network calls, G-02 status (I6/I8/I9)
// ---------------------------------------------------------------------------
test('IA-04: clicking #propose-rewrite-btn produces 0 doc steps, 0 network calls, and shows G-02-gated status', async () => {
  const { demoState, fetchLog } = await bootDemo('ia04-click-propose', {
    analysisStatus: { enabled: true, url: 'http://127.0.0.1:9999' },
    onBatch: (items) => ({
      results: items.map((item, idx) => ({
        id: item.node_id,
        signals: idx === 1 && items[2]
          ? [{
              node_id: item.node_id,
              kind: 'redundancy',
              level: 'paragraph',
              value: { other_node_id: items[2].node_id, similarity: 0.91 },
              confidence: 0.91,
              method_ref: 'rd/v1',
              layer: 'confirmed',
            }]
          : [],
      })),
    }),
  });

  const view = demoState.editor.view;
  const btn = /** @type {HTMLButtonElement} */ (document.getElementById('propose-rewrite-btn'));
  const p1Start = blockStartPos(view.state.doc, 1) + 1;
  view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, p1Start, p1Start + 14)));
  assert.equal(btn.disabled, false);

  const beforeMd = demoState.editor.getMarkdown();
  const fetchCountBefore = fetchLog.length;
  let docSteps = 0;
  const origDispatch = view.dispatch.bind(view);
  view.dispatch = (tr) => {
    docSteps += tr.steps.length;
    return origDispatch(tr);
  };

  btn.click();

  assert.equal(docSteps, 0, 'clicking #propose-rewrite-btn must produce 0 ProseMirror doc steps');
  assert.equal(demoState.editor.getMarkdown(), beforeMd, 'document text must be unchanged');
  assert.equal(fetchLog.length, fetchCountBefore, 'I6/I9: clicking #propose-rewrite-btn must make 0 network calls');

  const statusEl = document.getElementById('selection-rewrite-status');
  assert.ok(statusEl, '#selection-rewrite-status must exist');
  assert.equal(statusEl.getAttribute('role'), 'status');
  assert.equal(statusEl.hidden, false);
  assert.match(statusEl.textContent ?? '', /G-02/, 'status must explain G-02 gate');
  assert.match(statusEl.textContent ?? '', /1\s+block/i, 'status must mention selected block count');
  assert.match(statusEl.textContent ?? '', /1\s+signal/i, 'status must mention overlapping signal count');
  assert.equal(FORBIDDEN_I8_RE.test(statusEl.textContent ?? ''), false, 'I8: status must contain no aggregate score wording');
});

// ---------------------------------------------------------------------------
// 5. Static placement pages (buildStaticPage) do not mount or break on the selection panel
// ---------------------------------------------------------------------------
test('IA-04: static placement page (buildStaticPage) keeps #selection-hook-panel hidden and unmounted', async () => {
  const tmp = mkdtempSync(join(tmpdir(), 'ia04-static-'));
  try {
    const reportPath = join(tmp, 'report.md');
    const placementPath = join(tmp, 'placement.json');
    const reportText = '# Title\n\nAlpha sentence one. Alpha sentence two.\n\nBeta paragraph.\n';
    writeFileSync(reportPath, reportText);
    const sha = createHash('sha256').update(Buffer.from(reportText, 'utf8')).digest('hex');
    writeFileSync(placementPath, JSON.stringify({
      schema_version: 1,
      report_sha256: sha,
      wording: { label: 'placement suggestion', limits: 'Synthetic test limits.' },
      items: [],
    }));

    const html = await buildStaticPage({ report: reportPath, placement: placementPath });
    setupDom();
    document.head.innerHTML = '<style id="legend-css"></style>';
    document.body.innerHTML = /<body>([\s\S]*)<\/body>/.exec(html)[1]
      .replace(/<script(?![^>]*id="demo-static")[\s\S]*?<\/script>/g, '');

    const { demoState } = await import('../demo/app.js?ia04-static-page');
    for (let i = 0; i < 300 && !demoState.editor; i += 1) {
      await new Promise((r) => setTimeout(r, 10));
    }
    await new Promise((r) => setTimeout(r, 60));
    assert.ok(demoState.editor, 'static placement editor should mount cleanly');

    const panel = document.getElementById('selection-hook-panel');
    assert.ok(panel, '#selection-hook-panel container exists in HTML');
    assert.equal(panel.hidden, true, 'static placement page must keep #selection-hook-panel hidden');
    assert.equal(document.getElementById('propose-rewrite-btn'), null, 'static placement page must not mount #propose-rewrite-btn');
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});
