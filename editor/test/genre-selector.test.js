// AP-03: Browser-safe Stage-1 genre selector UI component tests (invariants I3/I8/I9, D-197).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { resolve } from 'node:path';
import { setupDom } from './dom.js';

setupDom();

const {
  GENRE_STORE_SCHEMA_VERSION,
  GENRE_RESOLUTION_STATUSES,
  validateGenreCatalogEntry,
  validateGenreCatalog,
  validateDocumentGenreSelection,
  validateResolvedDocumentGenre,
  resolveDocumentGenre,
  renderGenreSelector,
  mountGenreSelector,
} = await import('../src/index.js');

const REPO_DIR = resolve(fileURLToPath(new URL('../..', import.meta.url)));
const SHARED_VENV_PYTHON = '/work/embed-write/.venv/bin/python';

/**
 * Resolve a Python executable portably across local worktrees and CI runners (LP-16).
 * @param {{
 *   env?: Record<string, string | undefined>,
 *   repoDir?: string,
 *   sharedPythonBin?: string,
 *   exists?: (path: string) => boolean,
 * }} [options]
 * @returns {string}
 */
function resolvePythonBin({
  env = process.env,
  repoDir = REPO_DIR,
  sharedPythonBin = SHARED_VENV_PYTHON,
  exists = existsSync,
} = {}) {
  const fromEnv = typeof env?.PYTHON_BIN === 'string' ? env.PYTHON_BIN.trim() : '';
  if (fromEnv) return fromEnv;
  const localVenv = resolve(repoDir, '.venv', 'bin', 'python');
  if (exists(localVenv)) return localVenv;
  if (sharedPythonBin && exists(sharedPythonBin)) return sharedPythonBin;
  return 'python3';
}

const PYTHON_BIN = resolvePythonBin();

/** Recursively freeze an object tree to assert non-mutation. */
function deepFreeze(obj) {
  if (obj && typeof obj === 'object' && !Object.isFrozen(obj)) {
    Object.freeze(obj);
    for (const value of Object.values(obj)) deepFreeze(value);
  }
  return obj;
}

function makeCatalog() {
  return [
    {
      genre_id: 'demo-synthetic',
      display_name: 'Demo Synthetic',
      version: 1,
      content_hash: 'sha256:aaa111',
      moves: ['context', 'gap', 'method', 'finding'],
    },
    {
      genre_id: 'field-report',
      display_name: 'Field Report',
      version: 2,
      content_hash: 'sha256:bbb222',
    },
  ];
}

function makeSelection(overrides = {}) {
  return {
    doc_key: 'notes/draft.md',
    genre_id: 'demo-synthetic',
    version: 1,
    content_hash: 'sha256:aaa111',
    selected_at: '2026-12-26T20:00:00Z',
    ...overrides,
  };
}

test('exported constants are frozen and match service/genre_folder.py', () => {
  assert.equal(GENRE_STORE_SCHEMA_VERSION, 1);
  assert.deepEqual(GENRE_RESOLUTION_STATUSES, [
    'unassigned',
    'ok',
    'version_changed',
    'missing_genre',
  ]);
  assert.equal(Object.isFrozen(GENRE_RESOLUTION_STATUSES), true);
});

test('validateGenreCatalogEntry and validateGenreCatalog validate entries, preserve order, and reject duplicates/bad versions', () => {
  const catalog = deepFreeze(makeCatalog());
  const validated = validateGenreCatalog(catalog);
  assert.deepEqual(validated, catalog);
  assert.notEqual(validated, catalog);
  assert.notEqual(validated[0], catalog[0]);
  assert.notEqual(validated[0].moves, catalog[0].moves);

  // Duplicate genre_id rejected
  assert.throws(
    () => validateGenreCatalog([catalog[0], { ...catalog[1], genre_id: 'demo-synthetic' }]),
    /duplicate/i,
  );

  // Invalid versions rejected: bool, float, NaN, 0, -1, string
  for (const badVersion of [true, false, 1.5, Number.NaN, 0, -1, '1', null, undefined]) {
    assert.throws(
      () => validateGenreCatalogEntry({ ...catalog[0], version: badVersion }),
      /version/i,
      `expected version=${String(badVersion)} to fail`,
    );
  }

  // Empty/non-string required fields rejected
  for (const field of ['genre_id', 'display_name', 'content_hash']) {
    for (const bad of ['', '   ', null, 42]) {
      assert.throws(
        () => validateGenreCatalogEntry({ ...catalog[0], [field]: bad }),
        new RegExp(field, 'i'),
      );
    }
  }

  // Invalid moves rejected
  assert.throws(() => validateGenreCatalogEntry({ ...catalog[0], moves: 'context' }), TypeError);
  assert.throws(() => validateGenreCatalogEntry({ ...catalog[0], moves: ['context', '   '] }), /moves/i);
  assert.throws(() => validateGenreCatalogEntry({ ...catalog[0], moves: [123] }), TypeError);

  // Non-array catalog rejected
  for (const bad of [null, undefined, {}, 'catalog']) {
    assert.throws(() => validateGenreCatalog(bad), TypeError);
  }
});

test('validateDocumentGenreSelection rejects path traversal, NUL bytes, bad versions, and empty strings', () => {
  const valid = deepFreeze(makeSelection());
  const validated = validateDocumentGenreSelection(valid);
  assert.deepEqual(validated, valid);
  assert.notEqual(validated, valid);

  // Path traversal and NUL bytes in doc_key
  for (const badKey of ['../secret.md', 'a/../b.md', 'a\\..\\b.md', '..', 'doc\0.md', '', '   ']) {
    assert.throws(
      () => validateDocumentGenreSelection(makeSelection({ doc_key: badKey })),
      /doc_key/i,
      `expected doc_key=${JSON.stringify(badKey)} to fail`,
    );
  }

  // Invalid version
  for (const badVersion of [true, 0, -2, 2.5, Number.NaN, '2']) {
    assert.throws(
      () => validateDocumentGenreSelection(makeSelection({ version: badVersion })),
      /version/i,
    );
  }

  // Missing/empty strings
  for (const field of ['genre_id', 'content_hash', 'selected_at']) {
    assert.throws(
      () => validateDocumentGenreSelection(makeSelection({ [field]: '  ' })),
      new RegExp(field, 'i'),
    );
  }
});

test('validators enforce Invariant I8 by recursively rejecting aggregate/score keys case-insensitively', () => {
  const forbiddenKeys = [
    'quality_score',
    'OVERALL_SCORE',
    'Combined_Score',
    'aggregate_score',
    'overall_disagreement',
    'composite_score',
    'writing_score',
  ];

  for (const key of forbiddenKeys) {
    assert.throws(
      () => validateGenreCatalogEntry({ ...makeCatalog()[0], [key]: 0.9 }),
      (err) => err instanceof RangeError && err.message.includes('I8') && err.message.includes(key),
    );
    assert.throws(
      () => validateDocumentGenreSelection({ ...makeSelection(), [key]: 0.5 }),
      (err) => err instanceof RangeError && err.message.includes('I8') && err.message.includes(key),
    );
    assert.throws(
      () =>
        validateResolvedDocumentGenre({
          doc_key: 'notes/draft.md',
          status: 'unassigned',
          selection: null,
          entry: null,
          meta: { nested: { [key]: 1 } },
        }),
      (err) => err instanceof RangeError && err.message.includes('I8') && err.message.includes(key),
    );
  }
});

test('resolveDocumentGenre and validateResolvedDocumentGenre handle all 4 statuses and reject mismatches', () => {
  const catalog = makeCatalog();
  const docKey = 'notes/draft.md';

  // 1. unassigned
  const unassigned = resolveDocumentGenre(docKey, null, catalog);
  assert.deepEqual(unassigned, {
    doc_key: docKey,
    status: 'unassigned',
    selection: null,
    entry: null,
  });

  // 2. ok
  const okSel = makeSelection();
  const ok = resolveDocumentGenre(docKey, okSel, catalog);
  assert.equal(ok.status, 'ok');
  assert.deepEqual(ok.selection, okSel);
  assert.deepEqual(ok.entry, catalog[0]);

  // 3. version_changed (different version or different content_hash)
  const changedVer = resolveDocumentGenre(docKey, makeSelection({ version: 2 }), catalog);
  assert.equal(changedVer.status, 'version_changed');
  assert.equal(changedVer.entry.genre_id, 'demo-synthetic');

  const changedHash = resolveDocumentGenre(
    docKey,
    makeSelection({ content_hash: 'sha256:different' }),
    catalog,
  );
  assert.equal(changedHash.status, 'version_changed');

  // 4. missing_genre
  const missing = resolveDocumentGenre(
    docKey,
    makeSelection({ genre_id: 'archived-genre' }),
    catalog,
  );
  assert.equal(missing.status, 'missing_genre');
  assert.equal(missing.entry, null);
  assert.equal(missing.selection.genre_id, 'archived-genre');

  // Status-to-fields mismatches rejected by validateResolvedDocumentGenre
  assert.throws(
    () =>
      validateResolvedDocumentGenre({
        doc_key: docKey,
        status: 'unassigned',
        selection: okSel,
        entry: null,
      }),
    /unassigned/i,
  );
  assert.throws(
    () =>
      validateResolvedDocumentGenre({
        doc_key: docKey,
        status: 'ok',
        selection: okSel,
        entry: { ...catalog[0], version: 99 },
      }),
    /ok/i,
  );
  assert.throws(
    () =>
      validateResolvedDocumentGenre({
        doc_key: docKey,
        status: 'version_changed',
        selection: okSel,
        entry: catalog[0],
      }),
    /version_changed/i,
  );
  assert.throws(
    () =>
      validateResolvedDocumentGenre({
        doc_key: docKey,
        status: 'version_changed',
        selection: okSel,
        entry: catalog[1],
      }),
    /genre_id/i,
  );
  assert.throws(
    () =>
      validateResolvedDocumentGenre({
        doc_key: docKey,
        status: 'missing_genre',
        selection: okSel,
        entry: catalog[0],
      }),
    /missing_genre/i,
  );
  assert.throws(
    () =>
      validateResolvedDocumentGenre({
        doc_key: docKey,
        status: 'unknown_status',
        selection: null,
        entry: null,
      }),
    /status/i,
  );
  assert.throws(
    () =>
      validateResolvedDocumentGenre({
        doc_key: 'other.md',
        status: 'ok',
        selection: okSel,
        entry: catalog[0],
      }),
    /doc_key/i,
  );
});

test('renderGenreSelector renders all 4 statuses, preserves catalog order, and wires onSelect/onClear', () => {
  const catalog = makeCatalog();
  const docKey = 'notes/draft.md';

  // 1. unassigned: no Clear button even when onClear is passed
  const unassignedResolved = resolveDocumentGenre(docKey, null, catalog);
  const selectedCalls = [];
  const clearedCalls = [];
  const unassignedEl = renderGenreSelector({
    docKey,
    catalog,
    resolved: unassignedResolved,
    onSelect: (genreId, entry) => selectedCalls.push({ genreId, entry }),
    onClear: (key) => clearedCalls.push(key),
    document,
  });

  assert.equal(unassignedEl.tagName, 'SECTION');
  assert.equal(unassignedEl.className, 'genre-selector');
  assert.equal(unassignedEl.getAttribute('aria-label'), 'Document genre');

  const statusUnassigned = unassignedEl.querySelector('[data-genre-status]');
  assert.equal(statusUnassigned?.getAttribute('data-genre-status'), 'unassigned');
  assert.ok(statusUnassigned.textContent.trim().length > 0);
  assert.equal(unassignedEl.querySelector('button.genre-selector-clear'), null);

  const selectUnassigned = unassignedEl.querySelector('select.genre-selector-select');
  assert.equal(selectUnassigned?.getAttribute('aria-label'), 'Genre');
  const optsUnassigned = [...selectUnassigned.querySelectorAll('option')];
  assert.deepEqual(
    optsUnassigned.map((o) => [o.value, o.textContent]),
    [
      ['', 'Unassigned'],
      ['demo-synthetic', 'Demo Synthetic (v1)'],
      ['field-report', 'Field Report (v2)'],
    ],
  );
  assert.equal(selectUnassigned.value, '');

  // Selecting a catalog entry invokes onSelect(genreId, entry)
  selectUnassigned.value = 'field-report';
  selectUnassigned.dispatchEvent(new window.Event('change', { bubbles: true }));
  assert.equal(selectedCalls.length, 1);
  assert.equal(selectedCalls[0].genreId, 'field-report');
  assert.deepEqual(selectedCalls[0].entry, catalog[1]);

  // Selecting empty "" invokes onClear(docKey)
  selectUnassigned.value = '';
  selectUnassigned.dispatchEvent(new window.Event('change', { bubbles: true }));
  assert.deepEqual(clearedCalls, [docKey]);

  // 2. ok: shows Clear genre button and selects current genre
  const okResolved = resolveDocumentGenre(docKey, makeSelection(), catalog);
  const okCleared = [];
  const okEl = renderGenreSelector({
    docKey,
    catalog,
    resolved: okResolved,
    onClear: (key) => okCleared.push(key),
    document,
  });
  assert.equal(okEl.querySelector('[data-genre-status]')?.getAttribute('data-genre-status'), 'ok');
  assert.equal(okEl.querySelector('select.genre-selector-select')?.value, 'demo-synthetic');
  const clearBtn = okEl.querySelector('button.genre-selector-clear');
  assert.ok(clearBtn);
  assert.equal(clearBtn.type, 'button');
  assert.equal(clearBtn.textContent, 'Clear genre');
  clearBtn.click();
  assert.deepEqual(okCleared, [docKey]);

  // 3. version_changed
  const vcResolved = resolveDocumentGenre(docKey, makeSelection({ version: 3 }), catalog);
  const vcEl = renderGenreSelector({
    docKey,
    catalog,
    resolved: vcResolved,
    document,
  });
  assert.equal(
    vcEl.querySelector('[data-genre-status]')?.getAttribute('data-genre-status'),
    'version_changed',
  );
  assert.equal(vcEl.querySelector('select.genre-selector-select')?.value, 'demo-synthetic');
  assert.equal(vcEl.querySelector('button.genre-selector-clear'), null, 'no clear button when onClear omitted');

  // 4. missing_genre: disabled selected indicator option with missing genre_id (I3)
  const missingResolved = resolveDocumentGenre(
    docKey,
    makeSelection({ genre_id: 'retired-genre' }),
    catalog,
  );
  const missingEl = renderGenreSelector({
    docKey,
    catalog,
    resolved: missingResolved,
    onClear: () => {},
    document,
  });
  assert.equal(
    missingEl.querySelector('[data-genre-status]')?.getAttribute('data-genre-status'),
    'missing_genre',
  );
  const missingSelect = missingEl.querySelector('select.genre-selector-select');
  const disabledSelectedOpt = [...missingSelect.querySelectorAll('option')].find(
    (o) => o.disabled && o.selected,
  );
  assert.ok(disabledSelectedOpt, 'missing_genre renders disabled selected indicator option');
  assert.ok(disabledSelectedOpt.textContent.includes('retired-genre'));
  assert.ok(missingEl.querySelector('button.genre-selector-clear'));

  // Rejects docKey mismatch with resolved.doc_key
  assert.throws(
    () =>
      renderGenreSelector({
        docKey: 'different.md',
        catalog,
        resolved: okResolved,
        document,
      }),
    /docKey|doc_key/i,
  );
});

test('renderGenreSelector renders hostile XSS strings strictly as text (zero injected elements)', () => {
  const xss = '<img src=x onerror=alert(1)><script>window.__xss=1</script>';
  const catalog = [
    {
      genre_id: xss,
      display_name: xss,
      version: 1,
      content_hash: 'sha256:xss',
    },
  ];
  const docKey = `notes/${xss}.md`;
  const resolved = resolveDocumentGenre(
    docKey,
    makeSelection({ doc_key: docKey, genre_id: xss, content_hash: 'sha256:xss' }),
    catalog,
  );
  const el = renderGenreSelector({ docKey, catalog, resolved, onClear: () => {}, document });
  assert.equal(el.querySelectorAll('img, script, svg, iframe').length, 0);
  const opt = [...el.querySelectorAll('option')].find((o) => o.value === xss);
  assert.ok(opt);
  assert.ok(opt.textContent.includes(xss));
});

test('mountGenreSelector supports update() and destroy(), with post-destroy update() as safe no-op', () => {
  const host = document.body.appendChild(document.createElement('div'));
  try {
    const catalog = makeCatalog();
    const docKey = 'notes/draft.md';
    const selected = [];
    const cleared = [];

    const handle = mountGenreSelector(host, {
      docKey,
      catalog,
      resolved: resolveDocumentGenre(docKey, null, catalog),
      onSelect: (genreId, entry) => selected.push({ genreId, entry }),
      onClear: (key) => cleared.push(key),
      document,
    });

    assert.equal(
      host.querySelector('[data-genre-status]')?.getAttribute('data-genre-status'),
      'unassigned',
    );

    const firstSelect = host.querySelector('select.genre-selector-select');
    handle.update({
      resolved: resolveDocumentGenre(docKey, makeSelection(), catalog),
    });

    assert.equal(
      host.querySelector('[data-genre-status]')?.getAttribute('data-genre-status'),
      'ok',
    );
    // Old detached select listener was removed on update
    firstSelect.value = 'field-report';
    firstSelect.dispatchEvent(new window.Event('change', { bubbles: true }));
    assert.equal(selected.length, 0);

    // New mounted select works
    const activeSelect = host.querySelector('select.genre-selector-select');
    activeSelect.value = 'field-report';
    activeSelect.dispatchEvent(new window.Event('change', { bubbles: true }));
    assert.equal(selected.length, 1);
    assert.equal(selected[0].genreId, 'field-report');

    const activeClearBtn = host.querySelector('button.genre-selector-clear');
    assert.ok(activeClearBtn);

    // destroy removes listeners and clears host
    handle.destroy();
    assert.equal(host.childNodes.length, 0);

    // Firing events on detached controls does not invoke callbacks
    activeSelect.value = '';
    activeSelect.dispatchEvent(new window.Event('change', { bubbles: true }));
    activeClearBtn.click();
    assert.equal(cleared.length, 0);

    // Post-destroy update() and destroy() are safe no-ops
    assert.doesNotThrow(() =>
      handle.update({
        resolved: resolveDocumentGenre(docKey, null, catalog),
      }),
    );
    assert.equal(host.childNodes.length, 0);
    assert.doesNotThrow(() => handle.destroy());
  } finally {
    host.remove();
  }
});

test('real Python<->JS contract: service.genre_folder load_genre_folder + DocumentGenreStore across all 4 states', () => {
  const pyScript = [
    'import json, shutil, tempfile',
    'from pathlib import Path',
    'from service.genre_folder import DocumentGenreStore, load_genre_folder',
    '',
    'def ser_entry(e):',
    '    if e is None:',
    '        return None',
    '    return {',
    '        "genre_id": e.genre_id,',
    '        "display_name": e.display_name,',
    '        "version": e.version,',
    '        "content_hash": e.content_hash,',
    '        "moves": [m["id"] for m in e.genre.get("moves", [])],',
    '    }',
    '',
    'def ser_sel(s):',
    '    if s is None:',
    '        return None',
    '    return {',
    '        "doc_key": s.doc_key,',
    '        "genre_id": s.genre_id,',
    '        "version": s.version,',
    '        "content_hash": s.content_hash,',
    '        "selected_at": s.selected_at,',
    '    }',
    '',
    'def ser_res(r):',
    '    return {',
    '        "doc_key": r.doc_key,',
    '        "status": r.status,',
    '        "selection": ser_sel(r.selection),',
    '        "entry": ser_entry(r.entry),',
    '    }',
    '',
    'with tempfile.TemporaryDirectory() as tmp:',
    '    root = Path(tmp)',
    '    genres_dir = root / "genres"',
    '    genres_dir.mkdir()',
    '    genre_file = genres_dir / "genre.json"',
    '    shutil.copy2(Path("examples/demo/genre.json"), genre_file)',
    '    store = DocumentGenreStore(root / "selections.json")',
    '    doc_key = "docs/paper.md"',
    '',
    '    cat_v1 = load_genre_folder(genres_dir)',
    '    res_unassigned = store.resolve(doc_key, cat_v1)',
    '',
    '    store.select(doc_key, "demo-synthetic", cat_v1, now=lambda: "2026-12-26T21:00:00Z")',
    '    res_ok = store.resolve(doc_key, cat_v1)',
    '',
    '    # Bump version in temp genre.json to trigger version_changed',
    '    data = json.loads(genre_file.read_text(encoding="utf-8"))',
    '    data["version"] = int(data["version"]) + 1',
    '    genre_file.write_text(json.dumps(data, indent=2), encoding="utf-8")',
    '    cat_v2 = load_genre_folder(genres_dir)',
    '    res_version_changed = store.resolve(doc_key, cat_v2)',
    '',
    '    # Remove genre file to trigger missing_genre',
    '    genre_file.unlink()',
    '    cat_empty = load_genre_folder(genres_dir)',
    '    res_missing = store.resolve(doc_key, cat_empty)',
    '',
    '    out = {',
    '        "doc_key": doc_key,',
    '        "catalog_v1": [ser_entry(e) for e in cat_v1.list_genres()],',
    '        "catalog_v2": [ser_entry(e) for e in cat_v2.list_genres()],',
    '        "catalog_empty": [ser_entry(e) for e in cat_empty.list_genres()],',
    '        "unassigned": ser_res(res_unassigned),',
    '        "ok": ser_res(res_ok),',
    '        "version_changed": ser_res(res_version_changed),',
    '        "missing_genre": ser_res(res_missing),',
    '    }',
    '    print(json.dumps(out), end="")',
  ].join('\n');

  const res = spawnSync(PYTHON_BIN, ['-c', pyScript], {
    cwd: REPO_DIR,
    encoding: 'utf8',
    timeout: 20_000,
  });
  assert.equal(res.status, 0, `Python genre_folder contract failed (${PYTHON_BIN}): ${res.stderr}`);
  const py = JSON.parse(res.stdout);

  const catV1 = validateGenreCatalog(py.catalog_v1);
  const catV2 = validateGenreCatalog(py.catalog_v2);
  const catEmpty = validateGenreCatalog(py.catalog_empty);

  const states = [
    ['unassigned', py.unassigned, catV1],
    ['ok', py.ok, catV1],
    ['version_changed', py.version_changed, catV2],
    ['missing_genre', py.missing_genre, catEmpty],
  ];

  for (const [expectedStatus, pyResolved, catalog] of states) {
    const validated = validateResolvedDocumentGenre(pyResolved);
    assert.equal(validated.status, expectedStatus);

    const jsResolved = resolveDocumentGenre(py.doc_key, validated.selection, catalog);
    assert.deepEqual(jsResolved, validated, `JS resolveDocumentGenre parity for ${expectedStatus}`);

    const el = renderGenreSelector({
      docKey: py.doc_key,
      catalog,
      resolved: validated,
      onClear: () => {},
      document,
    });
    assert.equal(
      el.querySelector('[data-genre-status]')?.getAttribute('data-genre-status'),
      expectedStatus,
    );
  }
});
