// @ts-check
// R313/A888 (IN-02 section-scoped sequence evidence app wiring):
// TDD unit & jsdom tests for editor/demo/app.js evidenceFor() section-scoped sequence evidence:
// 1. Live demo inspector shows section-scoped sequence evidence ("... (<sectionType>)" and
//    section-opening text for the first block of a second section like `methods`) when
//    /api/sections/<sample> provides section ranges and sampleSectionStats is populated,
//    with 0 ProseMirror doc steps.
// 2. Graceful fallback to whole-document sequence evidence when /api/sections/<sample> returns
//    404 or has no matching section type in sampleSectionStats.
// 3. correctLabel() refreshes inspector sequence evidence with DS-02 expert precedence and 0 doc steps.
// 4. Live analysis updates refresh section-scoped inspector sequence evidence cleanly.
// 5. Static build (buildStaticPage) and placement mode make 0 extra network requests and keep
//    demoState.lastSequenceEvidence === null (I6/I9).
// 6. XSS-safe rendering of hostile sectionType via textContent, zero inline colour styles (I3),
//    "Pattern fit, not a verdict." note, zero "undefined" strings (OV-06), and zero I8 banned
//    directive/aggregate terms.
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
  /\bmust[_ -]fix\b/i,
  /\bshould[_ -](?:cut|trim|delete|remove|rewrite|shorten)\b/i,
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

/** @param {HTMLElement | null} mount @param {string} label */
function assertInspectorEvidenceInvariants(mount, label) {
  assert.ok(mount, `${label}: inspector mount must exist`);
  const section = mount.querySelector('.inspector-evidence');
  assert.ok(section, `${label}: .inspector-evidence section must be rendered`);
  const heading = section.querySelector('h3')?.textContent ?? '';
  assert.match(heading, /Sequence evidence \(synthetic samples, LLM-built\)/, `${label}: honest synthetic provenance heading`);
  const note = section.querySelector('.inspector-evidence-note')?.textContent ?? '';
  assert.match(note, /Pattern fit, not a verdict\./, `${label}: note must state Pattern fit, not a verdict.`);
  const text = section.textContent ?? '';
  assert.doesNotMatch(text, /\bundefined\b/i, `${label}: must contain zero "undefined" strings (OV-06)`);
  const inlineColorViolations = [section, ...section.querySelectorAll('*')].filter((el) =>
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
  // D-218 defaults granularity to sentence; switch to paragraph for block-level IN-02 inspector wiring tests
  const granSelect = /** @type {HTMLSelectElement | null} */ (document.getElementById('granularity-select'));
  if (granSelect && !opts.placement) {
    granSelect.value = 'paragraph';
    granSelect.dispatchEvent(new win.Event('change', { bubbles: true }));
    await wait(20);
  }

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

test('IN-02 live wiring: inspector shows section-scoped sequence evidence across introduction and methods with 0 doc steps', async () => {
  const env = await bootDemo('in02-sections-api', {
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
    const view = env.demoState.editor.view;
    const beforeMd = env.demoState.editor.getMarkdown();
    const mount = /** @type {HTMLElement | null} */ (document.querySelector('.inspector-mount'));

    /** @type {number[]} */
    const stepCounts = [];
    const origDispatch = view.dispatch.bind(view);
    view.dispatch = (tr) => {
      stepCounts.push(tr.steps.length);
      return origDispatch(tr);
    };

    // Inspect block 1 (context opening introduction)
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, blockStartPos(view.state.doc, 1) + 1)));
    assertInspectorEvidenceInvariants(mount, 'introduction opening');
    assert.equal(env.demoState.lastSequenceEvidence?.sectionType, 'introduction');
    assert.equal(env.demoState.lastSequenceEvidence?.unit, 'samples');
    assert.equal(env.demoState.lastSequenceEvidence?.from, null);
    assert.equal(
      mount?.querySelector('.inspector-evidence-text')?.textContent,
      'Context opens introduction in 2 of 2 samples',
    );

    // Inspect block 2 (gap following context inside introduction)
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, blockStartPos(view.state.doc, 2) + 1)));
    assertInspectorEvidenceInvariants(mount, 'introduction transition');
    assert.equal(env.demoState.lastSequenceEvidence?.sectionType, 'introduction');
    assert.equal(env.demoState.lastSequenceEvidence?.from, 'context');
    assert.equal(env.demoState.lastSequenceEvidence?.to, 'gap');
    assert.equal(
      mount?.querySelector('.inspector-evidence-text')?.textContent,
      'Gap follows Context in 2 of 2 samples (introduction)',
    );

    // Inspect block 4 (first move run of methods: must report opening methods, NOT following gap from introduction)
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, blockStartPos(view.state.doc, 4) + 1)));
    assertInspectorEvidenceInvariants(mount, 'methods opening');
    assert.equal(env.demoState.lastSequenceEvidence?.sectionType, 'methods');
    assert.equal(env.demoState.lastSequenceEvidence?.unit, 'samples');
    assert.equal(env.demoState.lastSequenceEvidence?.from, null);
    assert.equal(env.demoState.lastSequenceEvidence?.to, 'method');
    assert.equal(
      mount?.querySelector('.inspector-evidence-text')?.textContent,
      'Method opens methods in 2 of 2 samples',
    );

    // Inspect block 5 (finding following method inside methods)
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, blockStartPos(view.state.doc, 5) + 1)));
    assertInspectorEvidenceInvariants(mount, 'methods transition');
    assert.equal(env.demoState.lastSequenceEvidence?.sectionType, 'methods');
    assert.equal(env.demoState.lastSequenceEvidence?.from, 'method');
    assert.equal(env.demoState.lastSequenceEvidence?.to, 'finding');
    assert.equal(
      mount?.querySelector('.inspector-evidence-text')?.textContent,
      'Finding follows Method in 2 of 2 samples (methods)',
    );

    assert.ok(stepCounts.length >= 4 && stepCounts.every((n) => n === 0), `expected 0 doc steps, got ${JSON.stringify(stepCounts)}`);
    assert.equal(env.demoState.editor.getMarkdown(), beforeMd, 'document text must not change');
  } finally {
    await env.cleanup();
  }
});

test('IN-02 live wiring: graceful whole-doc fallback when /api/sections returns 404 or has no matching section type', async () => {
  const env = await bootDemo('in02-fallback-404', {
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
    const view = env.demoState.editor.view;
    const mount = /** @type {HTMLElement | null} */ (document.querySelector('.inspector-mount'));

    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, blockStartPos(view.state.doc, 0) + 1)));
    assertInspectorEvidenceInvariants(mount, 'whole-doc opening');
    assert.equal(env.demoState.lastSequenceEvidence?.sectionType, undefined);
    assert.equal(
      mount?.querySelector('.inspector-evidence-text')?.textContent,
      'Context opens the report in 2 of 2 samples',
    );

    // Block 4 is 'method' after 'gap' across the whole document
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, blockStartPos(view.state.doc, 4) + 1)));
    assertInspectorEvidenceInvariants(mount, 'whole-doc transition');
    assert.equal(env.demoState.lastSequenceEvidence?.sectionType, undefined);
    assert.equal(env.demoState.lastSequenceEvidence?.from, 'gap');
    assert.equal(env.demoState.lastSequenceEvidence?.to, 'method');
    assert.equal(
      mount?.querySelector('.inspector-evidence-text')?.textContent,
      'Method follows Gap in 2 of 2 samples',
    );
  } finally {
    await env.cleanup();
  }
});

test('IN-02 live wiring: correctLabel() refreshes section-scoped inspector evidence with DS-02 precedence and 0 doc steps', async () => {
  let putCount = 0;
  const env = await bootDemo('in02-correct-label', {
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
    const mount = /** @type {HTMLElement | null} */ (document.querySelector('.inspector-mount'));

    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, blockStartPos(view.state.doc, 2) + 1)));
    await wait(30);
    assert.equal(
      mount?.querySelector('.inspector-evidence-text')?.textContent,
      'Gap follows Context in 2 of 2 samples (introduction)',
    );

    /** @type {number[]} */
    const stepCounts = [];
    const origDispatch = view.dispatch.bind(view);
    view.dispatch = (tr) => {
      stepCounts.push(tr.steps.length);
      return origDispatch(tr);
    };

    const corrSelect = /** @type {HTMLSelectElement | null} */ (document.querySelector('.inspector-mount select'));
    const saveBtn = /** @type {HTMLButtonElement | null} */ (document.querySelector('.inspector-mount button'));
    assert.ok(corrSelect && saveBtn, 'inspector correction controls must be rendered');
    corrSelect.value = 'finding';
    corrSelect.dispatchEvent(new env.win.Event('change', { bubbles: true }));
    saveBtn.click();
    await wait(60);

    assert.equal(putCount, 1, 'PUT /api/corrections must have been called');
    assertInspectorEvidenceInvariants(mount, 'after expert correction');
    assert.equal(env.demoState.lastSequenceEvidence?.sectionType, 'introduction');
    assert.equal(env.demoState.lastSequenceEvidence?.from, 'context');
    assert.equal(env.demoState.lastSequenceEvidence?.to, 'finding');
    assert.equal(
      mount?.querySelector('.inspector-evidence-text')?.textContent,
      'No sample has Finding after Context (introduction)',
    );
    assert.ok(stepCounts.every((n) => n === 0), `expected 0 doc steps on correction, got ${JSON.stringify(stepCounts)}`);
    assert.equal(env.demoState.editor.getMarkdown(), beforeMd, 'document text must not change');
  } finally {
    await env.cleanup();
  }
});

test('IN-02 live wiring: live analysis updates refresh section-scoped sequence evidence cleanly', async () => {
  const env = await bootDemo('in02-live-analysis', {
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
            value: idx === 2 ? 'finding' : (idx < 2 ? 'context' : (idx < 5 ? 'method' : 'finding')),
            confidence: 0.9,
            method_ref: 'fast/move',
            layer: 'provisional',
          },
        ],
      })),
    }),
  });

  try {
    const view = env.demoState.editor.view;
    const mount = /** @type {HTMLElement | null} */ (document.querySelector('.inspector-mount'));

    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, blockStartPos(view.state.doc, 2) + 1)));
    assertInspectorEvidenceInvariants(mount, 'live analysis introduction');
    assert.equal(env.demoState.lastSequenceEvidence?.sectionType, 'introduction');
    assert.equal(env.demoState.lastSequenceEvidence?.to, 'finding');
    assert.equal(
      mount?.querySelector('.inspector-evidence-text')?.textContent,
      'No sample has Finding after Context (introduction)',
    );
  } finally {
    await env.cleanup();
  }
});

test('IN-02 live wiring: static page (buildStaticPage) and placement mode make 0 extra requests and keep lastSequenceEvidence null', async () => {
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

  // 1. Static build
  const root = mkdtempSync(join(tmpdir(), 'in02-static-'));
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

    const mod = await import(`../demo/app.js?in02-static-${Date.now()}`);
    try {
      const deadline = Date.now() + 5000;
      while (Date.now() < deadline && !(mod.demoState?.editor?.view && document.querySelector('.placement-mark'))) {
        await wait(15);
      }
      assert.ok(mod.demoState?.editor?.view, 'static page editor mounted');
      assert.equal(mod.demoState.lastSequenceEvidence, null, 'lastSequenceEvidence must be null on static page');
      assert.equal(requests.length, 0, 'static page must make 0 network requests (I9)');
    } finally {
      try { await mod.demoState.editor?.destroy(); } catch { /* already destroyed */ }
      globalThis.fetch = origFetch;
    }
  } finally {
    rmSync(root, { recursive: true, force: true });
  }

  // 2. Live placement mode
  const env = await bootDemo('in02-live-placement', {
    samples: { 'placement-report.md': source },
    moves: { 'placement-report.md': [{ block: 0, move: 'context', section_type: 'introduction' }] },
    sections: { 'placement-report.md': [{ section_type: 'introduction', start_block: 0, end_block: 2 }] },
    placement: { 'placement-report.md': side },
  });
  try {
    assert.equal(env.demoState.lastSequenceEvidence, null, 'lastSequenceEvidence must be null in placement mode');
  } finally {
    await env.cleanup();
  }
});

test('IN-02 live wiring: hostile sectionType renders safely via textContent (XSS-safe, I3/I8/OV-06 clean)', async () => {
  const hostileSection = '<img src=x onerror=alert(1)>';
  const env = await bootDemo('in02-xss-section', {
    samples: {
      'sample-a.md': SAMPLE_TWO_SECTIONS_MD,
      'sample-b.md': SAMPLE_TWO_SECTIONS_2_MD,
    },
    moves: {
      'sample-a.md': [
        { block: 0, move: 'context' },
        { block: 2, move: 'gap' },
      ],
      'sample-b.md': [
        { block: 0, move: 'context' },
        { block: 2, move: 'gap' },
      ],
    },
    sections: {
      'sample-a.md': [{ section_type: hostileSection, start_block: 0, end_block: 2 }],
      'sample-b.md': [{ section_type: hostileSection, start_block: 0, end_block: 2 }],
    },
  });

  try {
    const view = env.demoState.editor.view;
    const mount = /** @type {HTMLElement | null} */ (document.querySelector('.inspector-mount'));

    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, blockStartPos(view.state.doc, 2) + 1)));
    assertInspectorEvidenceInvariants(mount, 'hostile sectionType');
    assert.equal(mount?.querySelector('img'), null, 'hostile sectionType must not inject <img>');
    assert.equal(mount?.querySelector('script'), null, 'hostile sectionType must not inject <script>');
    assert.equal(env.demoState.lastSequenceEvidence?.sectionType, hostileSection);
    assert.equal(
      mount?.querySelector('.inspector-evidence-text')?.textContent,
      `Gap follows Context in 2 of 2 samples (${hostileSection})`,
    );
  } finally {
    await env.cleanup();
  }
});
