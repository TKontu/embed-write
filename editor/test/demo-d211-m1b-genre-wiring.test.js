// @ts-check
// R313/A946 (D-211 M1b-fix): /api/genre resolution order and dynamic legend/inspector reload.
// Anti-hang rule: pure HTTP server tests and jsdom UI tests (in-memory mock fetch) are strictly separated.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { copyFile, mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { setupDom } from './dom.js';
import { startServer } from '../demo/server.js';

const REPO_DIR = resolve(fileURLToPath(new URL('../..', import.meta.url)));
const DEMO_DIR = resolve(REPO_DIR, 'examples', 'demo');
const GENRES_DIR = resolve(REPO_DIR, 'examples', 'genres');
const DEMO_UI_DIR = fileURLToPath(new URL('../demo/', import.meta.url));

const D161_GENRE = JSON.parse(readFileSync(join(GENRES_DIR, 'd161-academic.json'), 'utf8'));
const DEMO_GENRE = JSON.parse(readFileSync(join(DEMO_DIR, 'genre.json'), 'utf8'));
const LEGEND = JSON.parse(readFileSync(join(DEMO_DIR, 'legend.json'), 'utf8'));
const REAL_FETCH = globalThis.fetch;

const D161_ROLE_IDS = [
  'provide_background_or_context',
  'define_or_classify',
  'describe_method_or_procedure',
  'report_finding_or_observation',
  'explain_mechanism_or_cause',
  'compare_or_contrast',
  'state_limitation_or_caveat',
  'propose_or_recommend',
];

const jsonRes = (body, status = 200) => new Response(JSON.stringify(body), {
  status,
  headers: { 'content-type': 'application/json' },
});
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

function currentBodyHtml() {
  const html = readFileSync(join(DEMO_UI_DIR, 'index.html'), 'utf8');
  return /<body>([\s\S]*)<\/body>/.exec(html)[1].replace(/<script[\s\S]*?<\/script>/g, '');
}

function makeCustomGenre() {
  return {
    _note: 'Synthetic test genre for D211-M1b-fix.',
    genre: 'brief-memo',
    display_name: 'Brief Memo',
    version: 1,
    moves: [
      {
        id: 'summary_note',
        name: 'Summary Note',
        definition: 'Summarizes the key point of the memo.',
        positive_examples: ['This memo outlines the schedule.', 'The project timeline is unchanged.'],
        near_miss: 'An open question for later.',
      },
      {
        id: 'action_item',
        name: 'Action Item',
        definition: 'Records a concrete next step.',
        positive_examples: ['Prepare the draft by Friday.', 'Confirm room booking before noon.'],
        near_miss: 'Background context from last quarter.',
      },
    ],
    legend: {
      colors: {
        summary_note: '#123456',
        action_item: '#654321',
      },
      other: '#888888',
      dark: {
        colors: {
          summary_note: '#6688aa',
          action_item: '#aa8866',
        },
        other: '#666666',
      },
    },
  };
}

// ---------------------------------------------------------------------------
// Part 1: Pure HTTP server tests for GET /api/genre (no jsdom)
// ---------------------------------------------------------------------------

test('GET /api/genre in --report mode with genresDir returns d161-academic (8 frozen D-161 moves)', async () => {
  const work = await mkdtemp(join(tmpdir(), 'ew-d211-m1b-srv-'));
  const reportPath = join(work, 'paper.md');
  const storeFile = join(work, 'genre-store.json');
  await writeFile(reportPath, '# Paper\n\nA real manuscript paragraph.\n', 'utf8');

  const run = await startServer({
    port: 0,
    report: reportPath,
    genresDir: GENRES_DIR,
    genreStoreFile: storeFile,
  });
  try {
    const res = await fetch(`${run.url}api/genre`);
    assert.equal(res.status, 200);
    const body = await res.json();
    assert.equal(body.genre, 'd161-academic');
    assert.deepEqual(body.moves.map((m) => m.id), D161_ROLE_IDS);
  } finally {
    await run.close();
    await rm(work, { recursive: true, force: true });
  }
});

test('GET /api/genre supports ?genre=<id> (valid, unknown 404, traversal 400) and ?doc=<doc> from store', async () => {
  const work = await mkdtemp(join(tmpdir(), 'ew-d211-m1b-q-'));
  const reportPath = join(work, 'paper.md');
  const genresDir = join(work, 'genres');
  const storeFile = join(work, 'genre-store.json');
  await mkdir(genresDir, { recursive: true });
  await copyFile(join(GENRES_DIR, 'd161-academic.json'), join(genresDir, 'd161-academic.json'));
  const custom = makeCustomGenre();
  await writeFile(join(genresDir, 'brief-memo.json'), JSON.stringify(custom, null, 2), 'utf8');
  await writeFile(reportPath, '# Paper\n\nParagraph text.\n', 'utf8');

  const run = await startServer({
    port: 0,
    report: reportPath,
    genresDir,
    genreStoreFile: storeFile,
  });
  try {
    // Default (no query) prefers d161-academic over brief-memo even though brief-memo sorts first.
    const defRes = await fetch(`${run.url}api/genre`);
    assert.equal(defRes.status, 200);
    assert.equal((await defRes.json()).genre, 'd161-academic');

    // Explicit ?genre=brief-memo returns brief-memo.
    const byIdRes = await fetch(`${run.url}api/genre?genre=brief-memo`);
    assert.equal(byIdRes.status, 200);
    const byIdBody = await byIdRes.json();
    assert.equal(byIdBody.genre, 'brief-memo');
    assert.deepEqual(byIdBody.moves.map((m) => m.id), ['summary_note', 'action_item']);

    // Unknown ?genre=nonexistent -> 404.
    const unknownRes = await fetch(`${run.url}api/genre?genre=nonexistent`);
    assert.equal(unknownRes.status, 404);

    // Path traversal / invalid ?genre -> 400 or 404 (never 200).
    for (const bad of ['../genre', 'a/b', 'a\\b', '..']) {
      const badRes = await fetch(`${run.url}api/genre?genre=${encodeURIComponent(bad)}`);
      assert.ok(badRes.status === 400 || badRes.status === 404, `expected 400/404 for genre=${bad}, got ${badRes.status}`);
    }

    // Unassigned ?doc=paper.md falls back to d161-academic.
    const unassignedRes = await fetch(`${run.url}api/genre?doc=paper.md`);
    assert.equal(unassignedRes.status, 200);
    assert.equal((await unassignedRes.json()).genre, 'd161-academic');

    // Assign brief-memo via PUT /api/genre-selection?doc=paper.md, then GET /api/genre?doc=paper.md.
    const putRes = await fetch(`${run.url}api/genre-selection?doc=paper.md`, {
      method: 'PUT',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ genre_id: 'brief-memo' }),
    });
    assert.equal(putRes.status, 200);

    const assignedRes = await fetch(`${run.url}api/genre?doc=paper.md`);
    assert.equal(assignedRes.status, 200);
    assert.equal((await assignedRes.json()).genre, 'brief-memo');

    // Traversal in ?doc -> 400.
    const badDocRes = await fetch(`${run.url}api/genre?doc=${encodeURIComponent('../escape.md')}`);
    assert.equal(badDocRes.status, 400);
  } finally {
    await run.close();
    await rm(work, { recursive: true, force: true });
  }
});

test('GET /api/genre preserves --dir examples/demo genre.json and genreFallback: null 404 behavior', async () => {
  const demoRun = await startServer({ port: 0, dir: DEMO_DIR, genresDir: GENRES_DIR });
  try {
    const res = await fetch(`${demoRun.url}api/genre`);
    assert.equal(res.status, 200);
    const body = await res.json();
    assert.equal(body.genre, DEMO_GENRE.genre);
    assert.equal(body.moves.length, 4);
  } finally {
    await demoRun.close();
  }

  const emptyDir = await mkdtemp(join(tmpdir(), 'ew-d211-m1b-empty-'));
  const noFallbackRun = await startServer({ port: 0, dir: emptyDir, genreFallback: null });
  try {
    const res = await fetch(`${noFallbackRun.url}api/genre`);
    assert.equal(res.status, 404);
  } finally {
    await noFallbackRun.close();
    await rm(emptyDir, { recursive: true, force: true });
  }
});

// ---------------------------------------------------------------------------
// Part 2: jsdom UI tests with in-memory mocked globalThis.fetch (no live HTTP)
// ---------------------------------------------------------------------------

/**
 * Boot editor/demo/app.js in jsdom with an in-memory mock fetch supporting /api/genre and /api/genre-selection.
 * @param {string} caseTag
 * @param {{ initialAssignedGenreId?: string | null }} [opts]
 */
async function bootGenreApp(caseTag, opts = {}) {
  setupDom({ url: 'http://localhost/?autosave=0&watch=0' });
  document.head.innerHTML = '<style id="legend-css"></style>';
  document.body.innerHTML = currentBodyHtml();

  const customGenre = makeCustomGenre();
  const genresById = {
    'd161-academic': D161_GENRE,
    'brief-memo': customGenre,
  };
  const catalogEntries = [
    {
      genre_id: 'brief-memo',
      display_name: customGenre.display_name,
      version: 1,
      content_hash: 'a'.repeat(64),
      moves: customGenre.moves.map((m) => m.id),
    },
    {
      genre_id: 'd161-academic',
      display_name: D161_GENRE.display_name,
      version: 1,
      content_hash: 'b'.repeat(64),
      moves: D161_GENRE.moves.map((m) => m.id),
    },
  ];
  let assignedGenreId = opts.initialAssignedGenreId ?? null;
  const genreRequests = [];

  const sampleText = '# Manuscript\n\nCoastal tide gauges recorded seasonal shifts.\n';

  const makeSelectionPayload = (docKey) => {
    const entry = assignedGenreId ? catalogEntries.find((e) => e.genre_id === assignedGenreId) ?? null : null;
    const selection = entry
      ? {
        doc_key: docKey,
        genre_id: entry.genre_id,
        version: entry.version,
        content_hash: entry.content_hash,
        selected_at: '2026-12-28T12:00:00Z',
      }
      : null;
    const resolved = entry
      ? {
        doc_key: docKey,
        status: 'ok',
        selection,
        entry,
      }
      : {
        doc_key: docKey,
        status: 'unassigned',
        selection: null,
        entry: null,
      };
    return {
      enabled: true,
      doc_key: docKey,
      catalog: { folder: '/mock/genres', entries: catalogEntries },
      selection,
      resolved,
    };
  };

  globalThis.fetch = async (input, init) => {
    const rawUrl = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
    const parsed = new URL(rawUrl, 'http://localhost');
    const pathname = parsed.pathname;
    const method = (init?.method ?? 'GET').toUpperCase();

    if (pathname === '/api/legend') return jsonRes(LEGEND);
    if (pathname === '/api/genre') {
      genreRequests.push(parsed.pathname + parsed.search);
      const qGenre = parsed.searchParams.get('genre');
      if (qGenre) {
        return genresById[qGenre] ? jsonRes(genresById[qGenre]) : jsonRes({ error: 'not found' }, 404);
      }
      const qDoc = parsed.searchParams.get('doc');
      if (qDoc && assignedGenreId && genresById[assignedGenreId]) {
        return jsonRes(genresById[assignedGenreId]);
      }
      return jsonRes(D161_GENRE);
    }
    if (pathname === '/api/genre-selection') {
      const docKey = parsed.searchParams.get('doc') ?? 'paper.md';
      if (method === 'GET') return jsonRes(makeSelectionPayload(docKey));
      if (method === 'PUT') {
        const body = JSON.parse(String(init?.body ?? '{}'));
        assignedGenreId = body.genre_id;
        return jsonRes(makeSelectionPayload(docKey));
      }
      if (method === 'DELETE') {
        assignedGenreId = null;
        return jsonRes(makeSelectionPayload(docKey));
      }
    }
    if (pathname === '/api/samples') return jsonRes({ samples: ['paper.md'] });
    if (pathname === '/api/sample/paper.md') return new Response(sampleText, { status: 200 });
    if (pathname === '/api/moves/paper.md') return jsonRes([]);
    if (pathname.startsWith('/api/corrections/')) return jsonRes([]);
    if (pathname.startsWith('/api/sidecar/')) return new Response(null, { status: 204 });
    if (pathname === '/api/analysis/status') {
      return jsonRes({ enabled: true, url: 'http://127.0.0.1:8123', active_flags: ['provisional_moves'] });
    }
    if (pathname === '/api/analysis/batch') {
      const reqItems = JSON.parse(String(init?.body ?? '[]'));
      const results = (Array.isArray(reqItems) ? reqItems : []).map((item) => ({
        node_id: item.node_id,
        hash: item.hash,
        result: {
          signals: [
            {
              node_id: item.node_id,
              level: 'paragraph',
              kind: 'move',
              value: 'provide_background_or_context',
              confidence: 0.91,
              layer: 'provisional',
              method_ref: 'modernbert-hf:v1',
            },
          ],
        },
      }));
      return jsonRes({ results });
    }
    if (pathname === '/api/analysis/debug') return jsonRes({ error: 'disabled' }, 503);
    if (pathname === '/api/edit-log') return jsonRes({ enabled: false }, 503);
    if (pathname === '/api/settings') return jsonRes({ enabled: false }, 503);
    if (pathname === '/api/recent-files') return jsonRes({ enabled: false }, 503);
    if (pathname === '/api/proposals/status') return jsonRes({ enabled: false }, 503);
    return jsonRes({ error: 'not found' }, 404);
  };

  const { demoState } = await import(`../demo/app.js?${caseTag}`);
  for (let i = 0; i < 300 && !(
    demoState.editor
    && document.querySelector('#genre-selector-host .genre-selector-select')
  ); i += 1) {
    await wait(10);
  }
  await wait(40);
  assert.ok(demoState.editor, `editor should mount (${caseTag}); status=${document.getElementById('status')?.textContent}`);

  // Switch to paragraph granularity (D-218 defaults to sentence) so block-level IN-05 correction dropdown renders.
  const granSelectBoot = /** @type {HTMLSelectElement | null} */ (document.getElementById('granularity-select'));
  if (granSelectBoot) {
    granSelectBoot.value = 'paragraph';
    granSelectBoot.dispatchEvent(new window.Event('change', { bubbles: true }));
    await wait(30);
  }

  // Place cursor inside the second block (the move-marked paragraph) so IN-05 correction dropdown renders.
  const view = demoState.editor.view;
  let pos = 0;
  for (let i = 0; i < view.state.doc.childCount; i += 1) {
    const child = view.state.doc.child(i);
    if (i === 1) {
      const SelectionCtor = /** @type {any} */ (view.state.selection.constructor);
      view.dispatch(view.state.tr.setSelection(SelectionCtor.create(view.state.doc, pos + 2)));
      break;
    }
    pos += child.nodeSize;
  }
  await wait(20);

  return {
    demoState,
    genreRequests,
    restore: () => {
      globalThis.fetch = REAL_FETCH;
    },
  };
}

test('jsdom UI loads all 8 D-161 roles into #legend-css, #legend-panel, and IN-05 dropdown, and reloads dynamically on genre PUT/DELETE without mutating doc', async () => {
  const ctx = await bootGenreApp('d211-m1b-dynamic-reload');
  try {
    const legendCssText = document.getElementById('legend-css')?.textContent ?? '';
    for (const id of D161_ROLE_IDS) {
      assert.ok(legendCssText.includes(`[data-signal-kind="${id}"]`), `legend-css should include ${id}`);
    }
    // D-218: #legend-panel renders the clean 2-section D-208 Legend (9 Rhetorical Roles + 8 Discourse Marks)
    const legendRolePills = [...document.querySelectorAll('#legend-panel .d208-legend-sec .legend-list .role-pill')];
    assert.equal(legendRolePills.length, 9, '8 D-208 roles + other in clean Legend');
    assert.equal(document.querySelectorAll('#legend-panel table').length, 0, 'zero legacy tables in Legend');
    // Switch to paragraph granularity so IN-05 inspector dropdown renders for the selected block
    const granSelect = /** @type {HTMLSelectElement} */ (document.getElementById('granularity-select'));
    granSelect.value = 'paragraph';
    granSelect.dispatchEvent(new window.Event('change', { bubbles: true }));

    // IN-05 inspector dropdown has all 8 D-161 roles
    const initialOptions = [...document.querySelectorAll('.inspector-mount .inspector-correct select option')].map((o) => o.value);
    assert.deepEqual(initialOptions, D161_ROLE_IDS);

    const docBefore = ctx.demoState.editor.view.state.doc.toJSON();

    // Select 'brief-memo' in the genre selector -> PUT /api/genre-selection -> reloads /api/genre
    const genreSelect = /** @type {HTMLSelectElement} */ (document.querySelector('#genre-selector-host .genre-selector-select'));
    assert.ok(genreSelect, 'genre selector dropdown should be mounted');
    genreSelect.value = 'brief-memo';
    genreSelect.dispatchEvent(new window.Event('change', { bubbles: true }));

    for (let i = 0; i < 100 && !(document.getElementById('legend-css')?.textContent ?? '').includes('summary_note'); i += 1) {
      await wait(10);
    }
    assert.ok((document.getElementById('legend-css')?.textContent ?? '').includes('[data-signal-kind="summary_note"]'));
    assert.deepEqual(
      [...document.querySelectorAll('.inspector-mount .inspector-correct select option')].map((o) => o.value),
      ['summary_note', 'action_item'],
    );
    // IA-02: ProseMirror doc must be untouched by genre switch
    assert.deepEqual(ctx.demoState.editor.view.state.doc.toJSON(), docBefore);

    // Clear genre selection -> DELETE /api/genre-selection -> restores default d161-academic
    const clearBtn = /** @type {HTMLButtonElement | null} */ (document.querySelector('#genre-selector-host .genre-selector-clear'));
    assert.ok(clearBtn, 'genre selector clear button should exist');
    clearBtn.click();

    for (let i = 0; i < 100 && !(document.getElementById('legend-css')?.textContent ?? '').includes('provide_background_or_context'); i += 1) {
      await wait(10);
    }
    assert.ok((document.getElementById('legend-css')?.textContent ?? '').includes('[data-signal-kind="provide_background_or_context"]'));
    assert.deepEqual(
      [...document.querySelectorAll('.inspector-mount .inspector-correct select option')].map((o) => o.value),
      D161_ROLE_IDS,
    );
    assert.deepEqual(ctx.demoState.editor.view.state.doc.toJSON(), docBefore);
  } finally {
    ctx.restore();
  }
});

test('jsdom UI reloads /api/genre on startup when probeGenreSelector resolves a pre-assigned genre differing from default', async () => {
  const ctx = await bootGenreApp('d211-m1b-preassigned', { initialAssignedGenreId: 'brief-memo' });
  try {
    for (let i = 0; i < 100 && !(document.getElementById('legend-css')?.textContent ?? '').includes('summary_note'); i += 1) {
      await wait(10);
    }
    assert.ok((document.getElementById('legend-css')?.textContent ?? '').includes('[data-signal-kind="summary_note"]'));
    const granSelect2 = /** @type {HTMLSelectElement} */ (document.getElementById('granularity-select'));
    granSelect2.value = 'paragraph';
    granSelect2.dispatchEvent(new window.Event('change', { bubbles: true }));
    assert.deepEqual(
      [...document.querySelectorAll('.inspector-mount .inspector-correct select option')].map((o) => o.value),
      ['summary_note', 'action_item'],
    );
    assert.ok(
      ctx.genreRequests.some((r) => r.includes('genre=brief-memo')),
      `expected reload request for brief-memo, got: ${JSON.stringify(ctx.genreRequests)}`,
    );
  } finally {
    ctx.restore();
  }
});
