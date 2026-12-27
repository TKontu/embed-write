// @ts-check
// R313/A890 (UX-05, D-210 Priority #1, I3, I5, I6, I8, I9, D-197):
// Local acceptance statistics panel wiring in editor/demo/app.js backed by GET /api/edit-log:
// - Live demo mounts collapsible .acceptance-stats-panel (collapsed by default) on 200 GET /api/edit-log,
//   renders empty state for entries: [] and populated multi-genre counts/shares matching
//   computeAcceptanceStats with 0 ProseMirror doc steps (I5).
// - Refreshes automatically after edit-log entries are appended (accept, edit, reject) while
//   preserving the user's open/closed toggle state.
// - Gracefully hides/unmounts on 503 (edit-log disabled, I6), 404, or network error with 0 console
//   errors and demoState.lastAcceptanceStats === null.
// - Static build (buildStaticPage) and placement mode make 0 extra requests, do not mount the panel,
//   and keep demoState.lastAcceptanceStats === null (I6/I9).
// - XSS-safe rendering of hostile genre names via textContent, 0 inline colour styles (I3),
//   0 mutation controls inside .acceptance-stats (I5), 0 "undefined" strings, and 0 I8/D-197 banned terms.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { setupDom } from './dom.js';
import { buildStaticPage } from '../demo/build-static.js';
import { computeAcceptanceStats } from '../src/acceptance-stats.js';

const DEMO_DIR = fileURLToPath(new URL('../demo/', import.meta.url));
const DATA_DIR = fileURLToPath(new URL('../../examples/demo/', import.meta.url));
const LEGEND = JSON.parse(readFileSync(join(DATA_DIR, 'legend.json'), 'utf8'));
const GENRE = JSON.parse(readFileSync(join(DATA_DIR, 'genre.json'), 'utf8'));

const REAL_FETCH = globalThis.fetch;
const sha256 = (text) => createHash('sha256').update(Buffer.from(text, 'utf8')).digest('hex');
const jsonRes = (body, status = 200, headers = {}) => new Response(JSON.stringify(body), {
  status,
  headers: { 'content-type': 'application/json', ...headers },
});
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

const DIRECTIVE_RE = /\b(filler|fluff|cuttable|trim|keep|cut|delete|remove|rewrite|bloat|bloated|verbose|verbosity|wordy|shorten|condense|eliminate|must[_ -]fix|should[_ -](?:cut|trim|delete|remove|rewrite|shorten))\b/i;
const AGGREGATE_KEY_RE = /\b(quality_score|overall_score|combined_score|aggregate_score|acceptance_score|composite_score|total_score|overall_quality|document_score|writing_score)\b/i;
const BANNED_NON_CAPTION_RE = /\b(quality|score|correct|coherence)\b/i;

function currentBodyHtml() {
  const html = readFileSync(join(DEMO_DIR, 'index.html'), 'utf8');
  return /<body>([\s\S]*)<\/body>/.exec(html)[1].replace(/<script[\s\S]*?<\/script>/g, '');
}

/** Find a textblock node in `doc` by exact text content. */
function findBlockByText(doc, text) {
  let found = null;
  doc.descendants((node, pos) => {
    if (!found && node.isTextblock && node.textContent === text) {
      found = { id: node.attrs.id, pos, node };
    }
  });
  return found;
}

/** Assert strict I3, I5, I8/D-197, and no-"undefined" invariants on a rendered .acceptance-stats root. */
function assertStatsInvariants(section) {
  assert.ok(section, '.acceptance-stats section must exist');
  const styledNodes = [section, ...section.querySelectorAll('[style]')].filter((el) => el.hasAttribute('style'));
  assert.equal(styledNodes.length, 0, 'I3: .acceptance-stats must have 0 inline style attributes');

  const mutationControls = section.querySelectorAll('button, input, select, textarea, form');
  assert.equal(mutationControls.length, 0, 'I5: .acceptance-stats must have 0 mutation/form controls');

  const fullText = section.textContent ?? '';
  assert.equal(/\bundefined\b/i.test(fullText), false, 'rendered stats must contain 0 "undefined" strings');
  assert.equal(DIRECTIVE_RE.test(fullText), false, 'D-197: rendered stats must contain 0 directive words');
  assert.equal(AGGREGATE_KEY_RE.test(fullText), false, 'I8: rendered stats must contain 0 aggregate score keys');

  const clone = /** @type {HTMLElement} */ (section.cloneNode(true));
  for (const cap of clone.querySelectorAll('.acceptance-stats-caption')) cap.remove();
  assert.equal(
    BANNED_NON_CAPTION_RE.test(clone.textContent ?? ''),
    false,
    'I8: non-caption stats text must contain 0 quality/score/correct/coherence terms',
  );
}

/**
 * Boot an isolated instance of editor/demo/app.js in jsdom with a mock server.
 * @param {string} caseTag
 * @param {{
 *   samples?: Record<string, string>,
 *   placements?: Record<string, Record<string, unknown>>,
 *   initialEntries?: Array<Record<string, unknown>>,
 *   editLogStatus?: number,
 *   editLogThrows?: boolean,
 * }} [opts]
 */
async function bootDemo(caseTag, opts = {}) {
  setupDom({ url: 'http://localhost/?autosave=0&watch=0' });
  document.head.innerHTML = '<style id="legend-css"></style>';
  document.body.innerHTML = currentBodyHtml();

  const samples = opts.samples ?? {
    'alpha.md': '# Alpha Document\n\nHuman paragraph.\n\nMachine paragraph one.\n\nMachine paragraph two.\n',
  };
  const placements = opts.placements ?? {};
  const entries = (opts.initialEntries ?? []).map((e) => ({ ...e }));
  const editLogStatus = opts.editLogStatus ?? 200;

  /** @type {Array<{ url: string, method: string, status: number }>} */
  const editLogRequests = [];
  const consoleErrors = [];
  const origConsoleError = console.error;
  console.error = (...args) => { consoleErrors.push(args.join(' ')); origConsoleError(...args); };

  globalThis.fetch = async (url, init) => {
    const rawUrl = String(url);
    const parsed = new URL(rawUrl, 'http://localhost');
    const pathname = parsed.pathname;
    const method = (init?.method ?? 'GET').toUpperCase();

    if (pathname === '/api/legend') return jsonRes(LEGEND);
    if (pathname === '/api/genre') return jsonRes(GENRE);
    if (pathname === '/api/samples') return jsonRes({ samples: Object.keys(samples) });
    if (pathname === '/api/edit-log') {
      if (opts.editLogThrows) {
        editLogRequests.push({ url: rawUrl, method, status: 0 });
        throw new Error('synthetic network failure');
      }
      if (editLogStatus !== 200) {
        editLogRequests.push({ url: rawUrl, method, status: editLogStatus });
        return jsonRes({ enabled: false, error: 'edit log unavailable' }, editLogStatus);
      }
      if (method === 'GET') {
        editLogRequests.push({ url: rawUrl, method, status: 200 });
        return jsonRes({ schema_version: 1, count: entries.length, entries });
      }
      if (method === 'POST') {
        const entry = JSON.parse(String(init?.body ?? '{}'));
        entries.push(entry);
        editLogRequests.push({ url: rawUrl, method, status: 201 });
        return jsonRes({ id: entries.length, count: entries.length }, 201);
      }
      return jsonRes({ error: 'method not allowed' }, 405);
    }
    if (pathname.startsWith('/api/sample/')) {
      const name = decodeURIComponent(pathname.slice('/api/sample/'.length));
      if (name in samples) return new Response(samples[name], { status: 200 });
      return jsonRes({ error: 'not found' }, 404);
    }
    if (pathname.startsWith('/api/placement/')) {
      const name = decodeURIComponent(pathname.slice('/api/placement/'.length));
      if (name in placements) return jsonRes(placements[name]);
      return new Response(null, { status: 404 });
    }
    if (pathname.startsWith('/api/sidecar/')) return new Response(null, { status: 204 });
    if (pathname.startsWith('/api/moves/')) return jsonRes([{ block: 1, move: 'context' }, { block: 2, move: 'method' }]);
    if (pathname.startsWith('/api/corrections/')) return jsonRes([]);
    return jsonRes({ error: 'not found' }, 404);
  };

  const { demoState } = await import(`../demo/app.js?${caseTag}`);
  for (let i = 0; i < 300 && !(demoState.editor && /^Loaded/.test(document.getElementById('status')?.textContent ?? '')); i += 1) {
    await wait(10);
  }
  await demoState.flushEditLog();
  await wait(30);
  assert.ok(demoState.editor, `editor should mount (${caseTag})`);

  return {
    demoState,
    entries,
    editLogRequests,
    consoleErrors,
    restore: () => {
      console.error = origConsoleError;
      globalThis.fetch = REAL_FETCH;
    },
  };
}

// ---------------------------------------------------------------------------
// 1. Live demo mounts collapsed panel on 200 with entries: [] (empty state)
// ---------------------------------------------------------------------------
test('UX-05: live demo mounts collapsed acceptance-stats panel with empty state for entries: []', async () => {
  const ctx = await bootDemo('ux05-empty', { initialEntries: [] });
  try {
    const { demoState, consoleErrors } = ctx;
    const panel = /** @type {HTMLDetailsElement | null} */ (document.querySelector('aside.legend details.acceptance-stats-panel'));
    assert.ok(panel, 'collapsible details.acceptance-stats-panel must be mounted in aside.legend');
    assert.equal(panel.open, false, 'acceptance-stats panel must start collapsed by default');
    assert.equal(panel.querySelector('summary')?.textContent?.trim(), 'Acceptance statistics');

    const section = panel.querySelector('.acceptance-stats');
    assertStatsInvariants(section);
    assert.match(section?.querySelector('.acceptance-stats-empty')?.textContent ?? '', /No local proposal actions recorded yet\./);

    const expected = computeAcceptanceStats([]);
    assert.deepEqual(demoState.lastAcceptanceStats, expected);
    assert.equal(Object.isFrozen(demoState.lastAcceptanceStats), true, 'lastAcceptanceStats must be frozen');
    assert.equal(typeof demoState.refreshAcceptanceStats, 'function', 'refreshAcceptanceStats helper must be exposed');
    assert.deepEqual(consoleErrors, []);
  } finally {
    ctx.restore();
  }
});

// ---------------------------------------------------------------------------
// 2. Populated multi-genre counts/shares match computeAcceptanceStats with 0 doc steps
// ---------------------------------------------------------------------------
test('UX-05: populated multi-genre counts/shares match computeAcceptanceStats with 0 ProseMirror doc steps', async () => {
  const seed = [
    { genre: 'paper', action: 'accept' },
    { genre: 'paper', action: 'accept' },
    { genre: 'paper', action: 'edit' },
    { genre: 'grant', action: 'reject' },
    { genre: 'grant', action: 'accept' },
  ];
  const ctx = await bootDemo('ux05-populated', { initialEntries: seed });
  try {
    const { demoState, consoleErrors } = ctx;
    const expected = computeAcceptanceStats(seed);
    assert.deepEqual(demoState.lastAcceptanceStats, expected);

    const panel = /** @type {HTMLDetailsElement | null} */ (document.querySelector('aside.legend details.acceptance-stats-panel'));
    assert.ok(panel);
    assert.equal(panel.open, false, 'panel stays collapsed by default even when populated');

    const section = panel.querySelector('.acceptance-stats');
    assertStatsInvariants(section);

    const rows = [...panel.querySelectorAll('.acceptance-stats tbody tr')].map((tr) => (
      [...tr.querySelectorAll('td')].map((td) => td.textContent)
    ));
    assert.deepEqual(rows, [
      ['all', '5', '3 (60.0%)', '1 (20.0%)', '1 (20.0%)'],
      ['grant', '2', '1 (50.0%)', '0 (0.0%)', '1 (50.0%)'],
      ['paper', '3', '2 (66.7%)', '1 (33.3%)', '0 (0.0%)'],
    ]);

    // Calling refreshAcceptanceStats dispatches 0 ProseMirror doc steps (I5)
    let docSteps = 0;
    const view = demoState.editor.view;
    const origDispatch = view.dispatch.bind(view);
    view.dispatch = (tr) => {
      docSteps += tr.steps.length;
      return origDispatch(tr);
    };
    const mdBefore = demoState.editor.getMarkdown();
    await demoState.refreshAcceptanceStats();
    assert.equal(docSteps, 0, 'I5: refreshAcceptanceStats must dispatch 0 ProseMirror doc steps');
    assert.equal(demoState.editor.getMarkdown(), mdBefore);
    assert.deepEqual(consoleErrors, []);
  } finally {
    ctx.restore();
  }
});

// ---------------------------------------------------------------------------
// 3. Auto-refreshes after edit-log entries are appended and preserves open state
// ---------------------------------------------------------------------------
test('UX-05: panel auto-refreshes after edit-log entry is recorded and preserves open toggle state', async () => {
  const ctx = await bootDemo('ux05-auto-refresh', { initialEntries: [] });
  try {
    const { demoState, consoleErrors } = ctx;
    const panel = /** @type {HTMLDetailsElement | null} */ (document.querySelector('aside.legend details.acceptance-stats-panel'));
    assert.ok(panel);
    assert.equal(panel.open, false);

    // User expands the panel
    panel.open = true;
    assert.equal(demoState.lastAcceptanceStats?.total, 0);

    const view = demoState.editor.view;
    const p1 = findBlockByText(view.state.doc, 'Machine paragraph one.');
    const p2 = findBlockByText(view.state.doc, 'Machine paragraph two.');
    assert.ok(p1 && p2);

    demoState.markMachine('run-ux05-1', [p1.id, p2.id]);
    demoState.acceptMachine([p1.id]);
    await demoState.flushEditLog();

    assert.equal(panel.open, true, 'open toggle state must be preserved after accept refresh');
    assert.equal(demoState.lastAcceptanceStats?.total, 1);
    assert.equal(demoState.lastAcceptanceStats?.accept, 1);
    assert.equal(panel.querySelector('.acceptance-stats-empty'), null, 'empty notice must disappear once total > 0');

    // Manual edit + reject
    const p1After = findBlockByText(view.state.doc, 'Machine paragraph one.');
    assert.ok(p1After);
    view.dispatch(view.state.tr.insertText(' Edited.', p1After.pos + 1 + p1After.node.content.size));
    demoState.rejectMachine([p2.id]);
    await demoState.flushEditLog();

    assert.equal(panel.open, true, 'open toggle state must remain preserved across multiple refreshes');
    assert.equal(demoState.lastAcceptanceStats?.total, 3);
    assert.equal(demoState.lastAcceptanceStats?.accept, 1);
    assert.equal(demoState.lastAcceptanceStats?.edit, 1);
    assert.equal(demoState.lastAcceptanceStats?.reject, 1);
    assertStatsInvariants(panel.querySelector('.acceptance-stats'));
    assert.deepEqual(consoleErrors, []);
  } finally {
    ctx.restore();
  }
});

// ---------------------------------------------------------------------------
// 4. Graceful hidden/unmounted no-op on 503, 404, or network failure (I6)
// ---------------------------------------------------------------------------
test('UX-05: 503 (edit-log disabled) keeps panel hidden/unmounted with 0 console errors and lastAcceptanceStats === null', async () => {
  const ctx = await bootDemo('ux05-disabled-503', { editLogStatus: 503 });
  try {
    const { demoState, consoleErrors } = ctx;
    assert.equal(document.querySelector('.acceptance-stats-panel'), null, 'panel must not be mounted on 503');
    assert.equal(document.querySelector('.acceptance-stats'), null);
    assert.equal(demoState.lastAcceptanceStats, null);
    assert.deepEqual(consoleErrors, []);
  } finally {
    ctx.restore();
  }
});

test('UX-05: 404 and network errors keep panel hidden/unmounted with 0 console errors and lastAcceptanceStats === null', async () => {
  const ctx404 = await bootDemo('ux05-404', { editLogStatus: 404 });
  try {
    assert.equal(document.querySelector('.acceptance-stats-panel'), null);
    assert.equal(ctx404.demoState.lastAcceptanceStats, null);
    assert.deepEqual(ctx404.consoleErrors, []);
  } finally {
    ctx404.restore();
  }

  const ctxErr = await bootDemo('ux05-network-err', { editLogThrows: true });
  try {
    assert.equal(document.querySelector('.acceptance-stats-panel'), null);
    assert.equal(ctxErr.demoState.lastAcceptanceStats, null);
    assert.deepEqual(ctxErr.consoleErrors, []);
  } finally {
    ctxErr.restore();
  }
});

// ---------------------------------------------------------------------------
// 5. Static build (buildStaticPage) makes 0 extra requests and does not mount panel
// ---------------------------------------------------------------------------
test('UX-05: static build (buildStaticPage) makes 0 network requests and does not mount acceptance-stats panel', async () => {
  const source = [
    '# Synthetic Static Report',
    '',
    'First synthetic paragraph for static UX-05 verification.',
    '',
    'Second synthetic paragraph for static UX-05 verification.',
    '',
  ].join('\n');
  const target = 'First synthetic paragraph for static UX-05 verification.';
  const other = 'Second synthetic paragraph for static UX-05 verification.';
  const side = {
    schema: 1,
    row: 'DE-11',
    list: 'N',
    report_sha256: sha256(source),
    wording: { label: 'machine suggestion', limits: 'Synthetic limits text.' },
    items: [
      {
        list: 'N',
        score: 0.42,
        sentence: { paragraph: 0, start: source.indexOf(target), end: source.indexOf(target) + target.length },
        other: { paragraph: 1, start: source.indexOf(other), end: source.indexOf(other) + other.length },
      },
    ],
  };

  const tmp = mkdtempSync(join(tmpdir(), 'ux05-static-'));
  try {
    const reportFile = join(tmp, 'report.md');
    const placementFile = join(tmp, 'report.placement.json');
    writeFileSync(reportFile, source);
    writeFileSync(placementFile, JSON.stringify(side));
    const html = await buildStaticPage({ report: reportFile, placement: placementFile });

    setupDom();
    document.head.innerHTML = '<style id="legend-css"></style>';
    document.body.innerHTML = /<body>([\s\S]*)<\/body>/.exec(html)[1]
      .replace(/<script(?![^>]*id="demo-static")[\s\S]*?<\/script>/g, '');

    const requests = [];
    globalThis.fetch = async (url) => { requests.push(String(url)); throw new Error('no network on static page'); };

    const { demoState } = await import('../demo/app.js?ux05-static-page');
    for (let i = 0; i < 300 && !(demoState.editor && document.querySelector('.placement-mark')); i += 1) {
      await wait(10);
    }
    await demoState.refreshAcceptanceStats();

    assert.ok(demoState.editor);
    assert.deepEqual(requests, [], 'I9: static page must make 0 network requests');
    assert.equal(document.querySelector('.acceptance-stats-panel'), null, 'panel must be absent on static page');
    assert.equal(demoState.lastAcceptanceStats, null);
  } finally {
    globalThis.fetch = REAL_FETCH;
    rmSync(tmp, { recursive: true, force: true });
  }
});

// ---------------------------------------------------------------------------
// 6. Placement mode (non-static) does not mount panel and makes 0 extra requests
// ---------------------------------------------------------------------------
test('UX-05: placement mode does not mount acceptance-stats panel and keeps lastAcceptanceStats === null', async () => {
  const source = [
    '# Placement Report',
    '',
    'First placement paragraph.',
    '',
    'Second placement paragraph.',
    '',
  ].join('\n');
  const target = 'First placement paragraph.';
  const other = 'Second placement paragraph.';
  const placement = {
    schema: 1,
    row: 'DE-08',
    list: 'N',
    report_sha256: sha256(source),
    wording: { label: 'machine suggestion', limits: 'Synthetic limits text.' },
    items: [
      {
        list: 'N',
        score: 0.42,
        sentence: { paragraph: 0, start: source.indexOf(target), end: source.indexOf(target) + target.length },
        other: { paragraph: 1, start: source.indexOf(other), end: source.indexOf(other) + other.length },
      },
    ],
  };

  const ctx = await bootDemo('ux05-placement-mode', {
    samples: { 'placed.md': source },
    placements: { 'placed.md': placement },
    initialEntries: [{ genre: 'paper', action: 'accept' }],
  });
  try {
    const { demoState, editLogRequests, consoleErrors } = ctx;
    assert.ok(document.querySelector('.placement-mark'), 'placement mode must be active');
    assert.equal(document.querySelector('.acceptance-stats-panel'), null, 'panel must be absent in placement mode');
    assert.equal(demoState.lastAcceptanceStats, null);

    const beforeCount = editLogRequests.length;
    await demoState.refreshAcceptanceStats();
    assert.equal(editLogRequests.length, beforeCount, 'refreshAcceptanceStats must make 0 requests in placement mode');
    assert.equal(document.querySelector('.acceptance-stats-panel'), null);
    assert.equal(demoState.lastAcceptanceStats, null);
    assert.deepEqual(consoleErrors, []);
  } finally {
    ctx.restore();
  }
});

// ---------------------------------------------------------------------------
// 7. XSS-safe rendering of hostile genre names via textContent
// ---------------------------------------------------------------------------
test('UX-05: hostile genre names render safely via textContent with zero injected HTML elements', async () => {
  const hostileGenre = '<img src=x onerror=alert(1)><script>window.__xss=1</script>';
  const ctx = await bootDemo('ux05-xss', {
    initialEntries: [
      { genre: hostileGenre, action: 'accept' },
      { genre: hostileGenre, action: 'reject' },
    ],
  });
  try {
    const { demoState, consoleErrors } = ctx;
    const panel = document.querySelector('aside.legend details.acceptance-stats-panel');
    assert.ok(panel);
    const section = panel.querySelector('.acceptance-stats');
    assertStatsInvariants(section);
    assert.equal(panel.querySelectorAll('img, script').length, 0, 'hostile genre must not inject img or script elements');
    assert.equal(/** @type {any} */ (window).__xss, undefined);

    const genreCell = panel.querySelector('tbody tr:nth-child(2) td:first-child');
    assert.equal(genreCell?.textContent, hostileGenre);
    assert.equal(demoState.lastAcceptanceStats?.by_genre[0]?.genre, hostileGenre);
    assert.deepEqual(consoleErrors, []);
  } finally {
    ctx.restore();
  }
});
