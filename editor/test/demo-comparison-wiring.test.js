// @ts-check
// R313/A884 (OV-02 section-scoped comparison strip app wiring):
// TDD unit & jsdom tests for editor/demo/app.js section-scoped comparison strip:
// 1. Live demo mounts .comparison-mount with section-scoped corpusStats & sectionType from
//    /api/sections/<sample> (and switches section on selection change with 0 ProseMirror doc steps).
// 2. Per-move section_type in /api/moves/<sample> (when /api/sections/<sample> is 404) works too.
// 3. Graceful fallback to whole-document comparison when /api/sections/<sample> is 404 or has no
//    matching section type.
// 4. correctLabel() refreshes the comparison strip without mutating the document (DS-02 precedence).
// 5. Live analysis updates refresh the comparison strip cleanly.
// 6. Static build (buildStaticPage) and live placement mode keep .comparison-mount empty and make
//    zero extra network requests (I6/I9).
// 7. Zero inline colour styles (I3), "Pattern fit, not a verdict." caption, zero "undefined"
//    strings (OV-06), and zero I8 banned aggregate/verdict terms.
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

const BANNED_I8_PATTERNS = [
  /\bquality_score\b/i,
  /\boverall_score\b/i,
  /\bcombined_score\b/i,
  /\baggregate_score\b/i,
  /\bcomposite_score\b/i,
  /\btotal_score\b/i,
  /\boverall_quality\b/i,
  /\bdocument_score\b/i,
  /\bwriting_score\b/i,
];

const SAMPLE_TWO_SECTIONS_MD = [
  '# Synthetic Two-Section Report',
  '',
  'First introduction context paragraph for synthetic testing.',
  '',
  'Second introduction gap paragraph for synthetic testing.',
  '',
  '## Methods',
  '',
  'First methods paragraph describing the synthetic procedure.',
  '',
  'Second methods finding paragraph describing the synthetic outcome.',
  '',
].join('\n');

const SAMPLE_TWO_SECTIONS_2_MD = [
  '# Synthetic Second Report',
  '',
  'Background context paragraph in synthetic sample two.',
  '',
  'Research gap paragraph in synthetic sample two.',
  '',
  '## Methods',
  '',
  'Method design paragraph in synthetic sample two.',
  '',
  'Method outcome finding paragraph in synthetic sample two.',
  '',
].join('\n');

const sha256 = (text) => createHash('sha256').update(text, 'utf8').digest('hex');
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

const jsonRes = (body, status = 200) => new Response(JSON.stringify(body), {
  status,
  headers: { 'content-type': 'application/json' },
});

/** @param {any} doc @param {number} index */
function blockStartPos(doc, index) {
  let pos = 0;
  for (let i = 0; i < index; i += 1) pos += doc.child(i).nodeSize;
  return pos;
}

/** @param {HTMLElement | null} mount */
function assertComparisonInvariants(mount, label) {
  assert.ok(mount, `${label}: comparison mount must exist`);
  const root = mount.querySelector('.comparison');
  assert.ok(root, `${label}: .comparison element must be mounted`);
  const note = root.querySelector('.comparison-note')?.textContent ?? '';
  assert.match(note, /Pattern fit, not a verdict\./, `${label}: caption must state Pattern fit, not a verdict.`);
  const text = root.textContent ?? '';
  assert.doesNotMatch(text, /\bundefined\b/i, `${label}: must contain zero "undefined" strings (OV-06)`);
  for (const el of root.querySelectorAll('[title]')) {
    assert.doesNotMatch(el.getAttribute('title') ?? '', /\bundefined\b/i, `${label}: title must not contain undefined`);
  }
  const inlineColorViolations = [...root.querySelectorAll('*')].filter((el) =>
    /colou?r|background/i.test(el.getAttribute('style') ?? ''),
  );
  assert.equal(inlineColorViolations.length, 0, `${label}: zero inline colour styles (I3)`);
  for (const pat of BANNED_I8_PATTERNS) {
    assert.doesNotMatch(text, pat, `${label}: must not match I8 banned pattern ${pat}`);
  }
}

/**
 * Boot an isolated instance of editor/demo/app.js in jsdom.
 * @param {string} caseTag
 * @param {{
 *   samples?: Record<string, string>,
 *   moves?: Record<string, any[]>,
 *   sections?: Record<string, any>,
 *   placement?: Record<string, any>,
 *   analysisStatus?: { enabled: boolean, url: string | null } | null,
 *   onBatch?: (items: any[]) => any,
 *   onPutCorrection?: (sample: string, body: any) => void,
 * }} [opts]
 */
async function bootDemo(caseTag, opts = {}) {
  const win = setupDom();
  document.head.innerHTML = '<style id="legend-css"></style>';
  document.body.innerHTML = BODY_HTML;

  const samples = opts.samples ?? { 'sample-a.md': SAMPLE_TWO_SECTIONS_MD };
  const sampleNames = Object.keys(samples);
  const movesBySample = opts.moves ?? {};
  const sectionsBySample = opts.sections ?? {};
  const placementBySample = opts.placement ?? {};
  /** @type {Record<string, any[]>} */
  const correctionsBySample = {};
  /** @type {string[]} */
  const requestedUrls = [];

  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url, init) => {
    const u = String(url);
    const method = (init?.method ?? 'GET').toUpperCase();
    requestedUrls.push(`${method} ${u}`);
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
    if (u.startsWith('/api/moves/')) {
      const name = decodeURIComponent(u.slice('/api/moves/'.length));
      if (name in movesBySample) return jsonRes(movesBySample[name]);
      return jsonRes({ error: 'not found' }, 404);
    }
    if (u.startsWith('/api/sections/')) {
      const name = decodeURIComponent(u.slice('/api/sections/'.length));
      if (name in sectionsBySample) return jsonRes(sectionsBySample[name]);
      return jsonRes({ error: 'not found' }, 404);
    }
    if (u.startsWith('/api/placement/')) {
      const name = decodeURIComponent(u.slice('/api/placement/'.length));
      if (name in placementBySample) return jsonRes(placementBySample[name]);
      return jsonRes({ error: 'not found' }, 404);
    }
    if (u.startsWith('/api/corrections/')) {
      const name = decodeURIComponent(u.slice('/api/corrections/'.length));
      if (method === 'PUT') {
        const body = JSON.parse(String(init?.body ?? '[]'));
        correctionsBySample[name] = body;
        opts.onPutCorrection?.(name, body);
        return jsonRes({ saved: name, count: body.length });
      }
      return jsonRes(correctionsBySample[name] ?? []);
    }
    return jsonRes({ error: 'not found' }, 404);
  };

  const mod = await import(`../demo/app.js?${caseTag}-${Date.now()}`);
  for (let i = 0; i < 300 && !mod.demoState.editor; i += 1) {
    await wait(10);
  }
  await wait(80);
  assert.ok(mod.demoState.editor, `demo editor should mount (${caseTag})`);

  return {
    win,
    demoState: mod.demoState,
    requestedUrls,
    cleanup: async () => {
      try { await mod.demoState.editor?.destroy(); } catch { /* already destroyed */ }
      globalThis.fetch = origFetch;
    },
  };
}

test('OV-02 live wiring: mounts section-scoped comparison from /api/sections and switches on selection with 0 doc steps', async () => {
  const env = await bootDemo('ov02-sections-api', {
    samples: {
      'sample-a.md': SAMPLE_TWO_SECTIONS_MD,
      'sample-b.md': SAMPLE_TWO_SECTIONS_2_MD,
    },
    moves: {
      'sample-a.md': [
        { block: 0, move: 'context' },
        { block: 1, move: 'context' },
        { block: 2, move: 'gap' },
        { block: 3, move: 'method' },
        { block: 4, move: 'method' },
        { block: 5, move: 'finding' },
      ],
      'sample-b.md': [
        { block: 0, move: 'context' },
        { block: 1, move: 'context' },
        { block: 2, move: 'gap' },
        { block: 3, move: 'method' },
        { block: 4, move: 'method' },
        { block: 5, move: 'finding' },
      ],
    },
    sections: {
      'sample-a.md': [
        { section_type: 'introduction', start_block: 0, end_block: 2 },
        { section_type: 'methods', start_block: 3, end_block: 5 },
      ],
      'sample-b.md': [
        { section_type: 'introduction', start_block: 0, end_block: 2 },
        { section_type: 'methods', start_block: 3, end_block: 5 },
      ],
    },
  });

  try {
    const mount = /** @type {HTMLElement | null} */ (document.querySelector('.comparison-mount'));
    assertComparisonInvariants(mount, 'initial introduction');

    assert.equal(env.demoState.comparisonSectionType, 'introduction');
    const root1 = mount.querySelector('.comparison');
    assert.equal(root1?.getAttribute('data-section-type'), 'introduction');
    const typicalLabel1 = root1?.querySelector('.comparison-typical .comparison-label')?.textContent ?? '';
    assert.match(typicalLabel1, /introduction/i);
    assert.match(typicalLabel1, /2 samples/);
    assert.deepEqual(
      [...root1.querySelectorAll('.comparison-draft .minimap-segment')].map((s) => s.getAttribute('data-signal-kind')),
      ['context', 'gap'],
    );
    assert.deepEqual(
      [...root1.querySelectorAll('.comparison-typical .minimap-segment')].map((s) => s.getAttribute('data-signal-kind')),
      ['context', 'gap'],
    );

    // Move selection to block 4 (inside 'methods') and verify 0 ProseMirror doc steps
    const view = env.demoState.editor.view;
    const beforeMd = env.demoState.editor.getMarkdown();
    /** @type {number[]} */
    const stepCounts = [];
    const origDispatch = view.dispatch.bind(view);
    view.dispatch = (tr) => {
      stepCounts.push(tr.steps.length);
      return origDispatch(tr);
    };

    const posInMethods = blockStartPos(view.state.doc, 4) + 1;
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, posInMethods)));

    assert.equal(env.demoState.comparisonSectionType, 'methods');
    assertComparisonInvariants(mount, 'switched to methods');
    const root2 = mount.querySelector('.comparison');
    assert.equal(root2?.getAttribute('data-section-type'), 'methods');
    const typicalLabel2 = root2?.querySelector('.comparison-typical .comparison-label')?.textContent ?? '';
    assert.match(typicalLabel2, /methods/i);
    assert.match(typicalLabel2, /2 samples/);
    assert.deepEqual(
      [...root2.querySelectorAll('.comparison-draft .minimap-segment')].map((s) => s.getAttribute('data-signal-kind')),
      ['method', 'finding'],
    );
    assert.deepEqual(
      [...root2.querySelectorAll('.comparison-typical .minimap-segment')].map((s) => s.getAttribute('data-signal-kind')),
      ['method', 'finding'],
    );
    assert.ok(stepCounts.length >= 1 && stepCounts.every((n) => n === 0), `expected 0 doc steps, got ${JSON.stringify(stepCounts)}`);
    assert.equal(env.demoState.editor.getMarkdown(), beforeMd, 'document text must not change');
  } finally {
    await env.cleanup();
  }
});

test('OV-02 live wiring: supports per-move section_type when /api/sections returns 404', async () => {
  const env = await bootDemo('ov02-move-section-type', {
    samples: {
      'sample-a.md': SAMPLE_TWO_SECTIONS_MD,
      'sample-b.md': SAMPLE_TWO_SECTIONS_2_MD,
    },
    moves: {
      'sample-a.md': [
        { block: 0, move: 'context', section_type: 'introduction' },
        { block: 1, move: 'context', section_type: 'introduction' },
        { block: 2, move: 'gap', section_type: 'introduction' },
        { block: 3, move: 'method', section_type: 'methods' },
        { block: 4, move: 'method', section_type: 'methods' },
        { block: 5, move: 'finding', section_type: 'methods' },
      ],
      'sample-b.md': [
        { block: 0, move: 'context', section_type: 'introduction' },
        { block: 2, move: 'gap', section_type: 'introduction' },
        { block: 3, move: 'method', section_type: 'methods' },
        { block: 5, move: 'finding', section_type: 'methods' },
      ],
    },
  });

  try {
    const mount = /** @type {HTMLElement | null} */ (document.querySelector('.comparison-mount'));
    assertComparisonInvariants(mount, 'move section_type intro');
    assert.equal(env.demoState.comparisonSectionType, 'introduction');

    const view = env.demoState.editor.view;
    const posInMethods = blockStartPos(view.state.doc, 5) + 1;
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, posInMethods)));

    assert.equal(env.demoState.comparisonSectionType, 'methods');
    assert.equal(mount.querySelector('.comparison')?.getAttribute('data-section-type'), 'methods');
  } finally {
    await env.cleanup();
  }
});

test('OV-02 live wiring: graceful whole-doc fallback when /api/sections is 404 or has no matching section type', async () => {
  const env = await bootDemo('ov02-fallback-404', {
    samples: {
      'sample-a.md': SAMPLE_TWO_SECTIONS_MD,
      'sample-b.md': SAMPLE_TWO_SECTIONS_2_MD,
    },
    moves: {
      'sample-a.md': [
        { block: 0, move: 'context' },
        { block: 2, move: 'gap' },
        { block: 4, move: 'method' },
        { block: 5, move: 'finding' },
      ],
      'sample-b.md': [
        { block: 0, move: 'context' },
        { block: 2, move: 'gap' },
        { block: 4, move: 'method' },
        { block: 5, move: 'finding' },
      ],
    },
  });

  try {
    const mount = /** @type {HTMLElement | null} */ (document.querySelector('.comparison-mount'));
    assertComparisonInvariants(mount, 'whole-doc fallback');
    assert.equal(env.demoState.comparisonSectionType, null);
    const root = mount.querySelector('.comparison');
    assert.equal(root?.getAttribute('data-section-type'), null);
    const typicalLabel = root?.querySelector('.comparison-typical .comparison-label')?.textContent ?? '';
    assert.match(typicalLabel, /Typical sequence \(2 synthetic samples, LLM-built\)/);
    assert.deepEqual(
      [...root.querySelectorAll('.comparison-draft .minimap-segment')].map((s) => s.getAttribute('data-signal-kind')),
      ['context', 'gap', 'method', 'finding'],
    );
  } finally {
    await env.cleanup();
  }
});

test('OV-02 live wiring: correctLabel() refreshes comparison strip with DS-02 expert precedence and 0 doc steps', async () => {
  let putCount = 0;
  const env = await bootDemo('ov02-correct-label', {
    samples: {
      'sample-a.md': SAMPLE_TWO_SECTIONS_MD,
      'sample-b.md': SAMPLE_TWO_SECTIONS_2_MD,
    },
    moves: {
      'sample-a.md': [
        { block: 0, move: 'context' },
        { block: 1, move: 'context' },
        { block: 2, move: 'gap' },
        { block: 3, move: 'method' },
        { block: 4, move: 'method' },
        { block: 5, move: 'finding' },
      ],
      'sample-b.md': [
        { block: 0, move: 'context' },
        { block: 2, move: 'gap' },
        { block: 3, move: 'method' },
        { block: 5, move: 'finding' },
      ],
    },
    sections: {
      'sample-a.md': [
        { section_type: 'introduction', start_block: 0, end_block: 2 },
        { section_type: 'methods', start_block: 3, end_block: 5 },
      ],
      'sample-b.md': [
        { section_type: 'introduction', start_block: 0, end_block: 2 },
        { section_type: 'methods', start_block: 3, end_block: 5 },
      ],
    },
    onPutCorrection: () => { putCount += 1; },
  });

  try {
    const view = env.demoState.editor.view;
    const beforeMd = env.demoState.editor.getMarkdown();
    const mount = /** @type {HTMLElement | null} */ (document.querySelector('.comparison-mount'));
    assert.equal(env.demoState.comparisonSectionType, 'introduction');
    assert.deepEqual(
      [...mount.querySelectorAll('.comparison-draft .minimap-segment')].map((s) => s.getAttribute('data-signal-kind')),
      ['context', 'gap'],
    );

    // Switch to paragraph granularity so block-level inspector correction control renders
    const granSelect = /** @type {HTMLSelectElement} */ (document.getElementById('granularity-select'));
    granSelect.value = 'paragraph';
    granSelect.dispatchEvent(new env.win.Event('change', { bubbles: true }));

    // Trigger inspector on block 2 (currently 'gap') and submit expert correction -> 'finding'
    const posBlock2 = blockStartPos(view.state.doc, 2) + 1;
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, posBlock2)));
    await wait(30);

    const stepCounts = [];
    const origDispatch = view.dispatch.bind(view);
    view.dispatch = (tr) => {
      stepCounts.push(tr.steps.length);
      return origDispatch(tr);
    };

    const corrSelect = /** @type {HTMLSelectElement | null} */ (document.querySelector('.inspector-mount select'));
    const saveBtn = /** @type {HTMLButtonElement | null} */ (document.querySelector('.inspector-mount button'));
    assert.ok(corrSelect && saveBtn, 'inspector correction select and save button must be rendered for block 2');
    corrSelect.value = 'finding';
    corrSelect.dispatchEvent(new env.win.Event('change', { bubbles: true }));
    saveBtn.click();
    await wait(60);

    assert.equal(putCount, 1, 'PUT /api/corrections must have been called');
    assert.equal(env.demoState.comparisonSectionType, 'introduction');
    assertComparisonInvariants(mount, 'after expert correction');
    assert.deepEqual(
      [...mount.querySelectorAll('.comparison-draft .minimap-segment')].map((s) => s.getAttribute('data-signal-kind')),
      ['context', 'finding'],
      'draft strip must reflect DS-02 expert correction in active section',
    );
    assert.ok(stepCounts.every((n) => n === 0), `expected 0 doc steps on correction, got ${JSON.stringify(stepCounts)}`);
    assert.equal(env.demoState.editor.getMarkdown(), beforeMd, 'document text must not change');
  } finally {
    await env.cleanup();
  }
});

test('OV-02 live wiring: static page (buildStaticPage) keeps .comparison-mount empty and makes 0 network requests', async () => {
  const source = [
    '# Static Report',
    '',
    'First synthetic paragraph for static placement verification.',
    '',
    'Second synthetic paragraph for static placement verification.',
    '',
  ].join('\n');
  const target = 'First synthetic paragraph for static placement verification.';
  const other = 'Second synthetic paragraph for static placement verification.';
  const side = {
    schema: 1,
    row: 'DE-11',
    list: 'N',
    wording: { label: 'machine suggestion', limits: 'Synthetic test limits.' },
    report_sha256: sha256(source),
    items: [
      {
        list: 'N',
        score: 0.42,
        sentence: { paragraph: 0, start: source.indexOf(target), end: source.indexOf(target) + target.length },
        other: { paragraph: 1, start: source.indexOf(other), end: source.indexOf(other) + other.length },
      },
    ],
  };

  const root = mkdtempSync(join(tmpdir(), 'ov02-static-'));
  try {
    const reportPath = join(root, 'static-report.md');
    const placementPath = join(root, 'static-report.placement.json');
    writeFileSync(reportPath, source, 'utf8');
    writeFileSync(placementPath, JSON.stringify(side), 'utf8');
    const html = await buildStaticPage({ report: reportPath, placement: placementPath });

    setupDom();
    document.head.innerHTML = '<style id="legend-css"></style>';
    document.body.innerHTML = /<body>([\s\S]*)<\/body>/.exec(html)[1]
      .replace(/<script(?![^>]*id="demo-static")[\s\S]*?<\/script>/g, '');

    /** @type {string[]} */
    const requests = [];
    const origFetch = globalThis.fetch;
    globalThis.fetch = async (url) => {
      requests.push(String(url));
      throw new Error('no network on static page');
    };

    const mod = await import(`../demo/app.js?ov02-static-${Date.now()}`);
    try {
      const deadline = Date.now() + 5000;
      while (Date.now() < deadline && !(mod.demoState?.editor?.view && document.querySelector('.placement-mark'))) {
        await wait(15);
      }
      assert.ok(mod.demoState?.editor?.view, 'static page editor mounted');
      const mount = document.querySelector('.comparison-mount');
      assert.equal(mount ? mount.children.length : 0, 0, '.comparison-mount must remain empty on static page');
      assert.equal(mod.demoState.comparisonSectionType, null);
      assert.equal(requests.length, 0, 'static page must make 0 network requests (I9)');
    } finally {
      try { await mod.demoState.editor?.destroy(); } catch { /* already destroyed */ }
      globalThis.fetch = origFetch;
    }
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('OV-02 live wiring: live placement mode keeps .comparison-mount empty', async () => {
  const source = [
    '# Placement Report',
    '',
    'First synthetic paragraph for live placement verification.',
    '',
    'Second synthetic paragraph for live placement verification.',
    '',
  ].join('\n');
  const target = 'First synthetic paragraph for live placement verification.';
  const other = 'Second synthetic paragraph for live placement verification.';
  const side = {
    schema: 1,
    row: 'DE-07',
    list: 'N',
    wording: { label: 'machine suggestion', limits: 'Synthetic test limits.' },
    report_sha256: sha256(source),
    items: [
      {
        list: 'N',
        score: 0.42,
        sentence: { paragraph: 0, start: source.indexOf(target), end: source.indexOf(target) + target.length },
        other: { paragraph: 1, start: source.indexOf(other), end: source.indexOf(other) + other.length },
      },
    ],
  };

  const env = await bootDemo('ov02-live-placement', {
    samples: { 'placement-report.md': source },
    moves: { 'placement-report.md': [{ block: 0, move: 'context', section_type: 'introduction' }] },
    sections: { 'placement-report.md': [{ section_type: 'introduction', start_block: 0, end_block: 2 }] },
    placement: { 'placement-report.md': side },
  });

  try {
    const mount = document.querySelector('.comparison-mount');
    assert.equal(mount ? mount.children.length : 0, 0, '.comparison-mount must remain empty in placement mode');
    assert.equal(env.demoState.comparisonSectionType, null);
  } finally {
    await env.cleanup();
  }
});

test('OV-02 live wiring: live analysis updates refresh section-scoped comparison strip cleanly', async () => {
  const env = await bootDemo('ov02-live-analysis', {
    analysisStatus: { enabled: true, url: 'http://127.0.0.1:9999' },
    samples: {
      'sample-a.md': SAMPLE_TWO_SECTIONS_MD,
      'sample-b.md': SAMPLE_TWO_SECTIONS_2_MD,
    },
    moves: {
      'sample-a.md': [
        { block: 0, move: 'context' },
        { block: 1, move: 'context' },
        { block: 2, move: 'gap' },
        { block: 3, move: 'method' },
        { block: 4, move: 'method' },
        { block: 5, move: 'finding' },
      ],
      'sample-b.md': [
        { block: 0, move: 'context' },
        { block: 2, move: 'gap' },
        { block: 3, move: 'method' },
        { block: 5, move: 'finding' },
      ],
    },
    sections: {
      'sample-a.md': [
        { section_type: 'introduction', start_block: 0, end_block: 2 },
        { section_type: 'methods', start_block: 3, end_block: 5 },
      ],
      'sample-b.md': [
        { section_type: 'introduction', start_block: 0, end_block: 2 },
        { section_type: 'methods', start_block: 3, end_block: 5 },
      ],
    },
    onBatch: (items) => ({
      results: items.map((item, idx) => ({
        id: item.node_id,
        signals: [
          {
            node_id: item.node_id,
            kind: 'move',
            level: 'paragraph',
            value: idx === 2 ? 'finding' : (idx < 2 ? 'context' : 'method'),
            confidence: 0.9,
            method_ref: 'fast/move',
            layer: 'provisional',
          },
        ],
      })),
    }),
  });

  try {
    const mount = /** @type {HTMLElement | null} */ (document.querySelector('.comparison-mount'));
    assertComparisonInvariants(mount, 'live analysis introduction');
    assert.equal(env.demoState.comparisonSectionType, 'introduction');
    assert.deepEqual(
      [...mount.querySelectorAll('.comparison-draft .minimap-segment')].map((s) => s.getAttribute('data-signal-kind')),
      ['context', 'finding'],
      'draft strip must reflect live analysis moves for active section',
    );
  } finally {
    await env.cleanup();
  }
});
