// AP-03: Opt-in local genre catalog & selection endpoints (GET /api/genres, GET/PUT/DELETE /api/genre-selection)
// and Python<->Node round-trip tests against service.genre_folder.DocumentGenreStore.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { copyFile, mkdtemp, readFile, rm, stat, symlink, unlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { join, resolve } from 'node:path';
import { createDemoServer, startServer } from '../demo/server.js';
import { validateGenreCatalog, validateResolvedDocumentGenre } from '../src/genre-selector.js';

const REPO_DIR = resolve(fileURLToPath(new URL('../..', import.meta.url)));
const DEMO_GENRE_FILE = join(REPO_DIR, 'examples', 'demo', 'genre.json');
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

/** Build a second valid synthetic genre JSON object for multi-genre catalog tests. */
function makeSecondGenre(overrides = {}) {
  return {
    _note: 'Synthetic test genre for AP-03 demo wiring tests.',
    genre: 'alpha-report',
    display_name: 'Alpha Report',
    version: 2,
    moves: [
      {
        id: 'background',
        name: 'Background',
        definition: 'Sets the starting context.',
        positive_examples: ['Example one.', 'Example two.'],
        near_miss: 'A result statement.',
      },
      {
        id: 'result',
        name: 'Result',
        definition: 'States an observed outcome.',
        positive_examples: ['Outcome one.', 'Outcome two.'],
        near_miss: 'A background note.',
      },
    ],
    legend: {
      colors: {
        background: '#4f7cac',
        result: '#4f9d69',
      },
      other: '#9a9a9a',
    },
    ...overrides,
  };
}

test('GET /api/genres and /api/genre-selection return 503 when disabled; unsupported methods return 405', async () => {
  const run = await startServer({ port: 0 });
  try {
    const getGenres = await fetch(`${run.url}api/genres`);
    assert.equal(getGenres.status, 503);
    const getGenresBody = await getGenres.json();
    assert.equal(getGenresBody.enabled, false);
    assert.match(getGenresBody.error, /not configured/i);

    for (const method of ['POST', 'PUT', 'DELETE']) {
      const res = await fetch(`${run.url}api/genres`, { method });
      assert.equal(res.status, 405, `expected 405 for ${method} /api/genres`);
    }

    for (const method of ['GET', 'PUT', 'DELETE']) {
      const res = await fetch(`${run.url}api/genre-selection?doc=sample.md`, {
        method,
        headers: method === 'PUT' ? { 'content-type': 'application/json' } : undefined,
        body: method === 'PUT' ? JSON.stringify({ genre_id: 'demo-synthetic' }) : undefined,
      });
      assert.equal(res.status, 503, `expected 503 for ${method} /api/genre-selection`);
      const body = await res.json();
      assert.equal(body.enabled, false);
    }

    const postSel = await fetch(`${run.url}api/genre-selection?doc=sample.md`, { method: 'POST' });
    assert.equal(postSel.status, 405);
  } finally {
    await run.close();
  }
});

test('GET /api/genres loads sorted catalog entries matching validateGenreCatalog and refuses symlinks, invalid JSON, and duplicates', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'ew-genres-cat-'));
  const genresDir = join(dir, 'genres');
  await rm(genresDir, { recursive: true, force: true });
  const { mkdir } = await import('node:fs/promises');
  await mkdir(genresDir, { recursive: true });
  await copyFile(DEMO_GENRE_FILE, join(genresDir, 'z-demo.json'));
  await writeFile(join(genresDir, 'a-alpha.json'), JSON.stringify(makeSecondGenre(), null, 2), 'utf8');
  await writeFile(join(genresDir, '.hidden.json'), 'NOT JSON', 'utf8');
  await writeFile(join(genresDir, 'readme.txt'), 'ignored', 'utf8');

  const run = await createDemoServer({ port: 0, genresDir });
  try {
    const res = await fetch(`${run.url}api/genres`);
    assert.equal(res.status, 200);
    const body = await res.json();
    assert.equal(body.enabled, true);
    assert.equal(body.catalog.folder, genresDir);
    const validated = validateGenreCatalog(body.catalog.entries);
    assert.deepEqual(
      validated.map((e) => e.genre_id),
      ['alpha-report', 'demo-synthetic'],
      'catalog entries must be sorted by genre_id',
    );
    assert.equal(validated[0].display_name, 'Alpha Report');
    assert.equal(validated[0].version, 2);
    assert.match(validated[0].content_hash, /^[0-9a-f]{64}$/);
    assert.equal(validated[1].display_name, 'demo-synthetic');
    assert.equal(validated[1].version, 1);
    assert.match(validated[1].content_hash, /^[0-9a-f]{64}$/);

    // Duplicate genre id -> 500 without leaking raw file content
    const dupPath = join(genresDir, 'dup.json');
    await writeFile(
      dupPath,
      JSON.stringify(makeSecondGenre({ _note: 'DUP_SECRET_MARKER_DO_NOT_LEAK' }), null, 2),
      'utf8',
    );
    const dupRes = await fetch(`${run.url}api/genres`);
    assert.equal(dupRes.status, 500);
    const dupText = await dupRes.text();
    assert.ok(!dupText.includes('DUP_SECRET_MARKER_DO_NOT_LEAK'));
    await unlink(dupPath);

    // Corrupt JSON -> 500 without leaking raw file content
    const badPath = join(genresDir, 'corrupt.json');
    await writeFile(badPath, 'CORRUPT_GENRE_SECRET_CONTENT {{{', 'utf8');
    const badRes = await fetch(`${run.url}api/genres`);
    assert.equal(badRes.status, 500);
    const badText = await badRes.text();
    assert.ok(!badText.includes('CORRUPT_GENRE_SECRET_CONTENT'));
    await unlink(badPath);

    // Symlinked genre file -> 500 without leaking raw file content
    const secretTarget = join(dir, 'secret-genre.json');
    await writeFile(secretTarget, 'SYMLINK_GENRE_SECRET_CONTENT', 'utf8');
    const linkPath = join(genresDir, 'linked.json');
    await symlink(secretTarget, linkPath);
    const linkRes = await fetch(`${run.url}api/genres`);
    assert.equal(linkRes.status, 500);
    const linkText = await linkRes.text();
    assert.ok(!linkText.includes('SYMLINK_GENRE_SECRET_CONTENT'));
    await unlink(linkPath);
  } finally {
    await run.close();
    await rm(dir, { recursive: true, force: true });
  }
});

test('GET/PUT/DELETE /api/genre-selection validates doc_key, I8, I3 all 4 states, 0o600 atomicWrite, and symlink/corrupt refusal', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'ew-genre-sel-'));
  const genresDir = join(dir, 'genres');
  const storeFile = join(dir, 'genre-store.json');
  const { mkdir } = await import('node:fs/promises');
  await mkdir(genresDir, { recursive: true });
  const demoGenreCopy = join(genresDir, 'demo.json');
  await copyFile(DEMO_GENRE_FILE, demoGenreCopy);
  await writeFile(join(genresDir, 'alpha.json'), JSON.stringify(makeSecondGenre(), null, 2), 'utf8');

  const run = await createDemoServer({ port: 0, genresDir, genreStoreFile: storeFile });
  try {
    // 1. Invalid doc_key -> 400
    for (const badDoc of ['', '   ', '../escape.md', 'a/b.md', 'a\\b.md', 'doc..name.md', 'bad\x00.md', 'bad\n.md']) {
      const res = await fetch(`${run.url}api/genre-selection?doc=${encodeURIComponent(badDoc)}`);
      assert.equal(res.status, 400, `expected 400 for doc=${JSON.stringify(badDoc)}`);
    }
    const missingDoc = await fetch(`${run.url}api/genre-selection`);
    assert.equal(missingDoc.status, 400);

    // 2. Initial GET -> unassigned
    const getInit = await fetch(`${run.url}api/genre-selection?doc=sample-1.md`);
    assert.equal(getInit.status, 200);
    const initBody = await getInit.json();
    assert.equal(initBody.enabled, true);
    assert.equal(initBody.doc_key, 'sample-1.md');
    assert.equal(initBody.selection, null);
    assert.equal(validateResolvedDocumentGenre(initBody.resolved).status, 'unassigned');

    // 3. PUT invalid JSON -> 400
    const badJson = await fetch(`${run.url}api/genre-selection?doc=sample-1.md`, {
      method: 'PUT',
      headers: { 'content-type': 'application/json' },
      body: '{bad-json',
    });
    assert.equal(badJson.status, 400);

    // 4. PUT unknown genre_id -> 400
    const unknownGenre = await fetch(`${run.url}api/genre-selection?doc=sample-1.md`, {
      method: 'PUT',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ genre_id: 'nonexistent-genre' }),
    });
    assert.equal(unknownGenre.status, 400);

    // 5. PUT I8 aggregate key -> 400
    const i8Res = await fetch(`${run.url}api/genre-selection?doc=sample-1.md`, {
      method: 'PUT',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ genre_id: 'demo-synthetic', quality_score: 0.91 }),
    });
    assert.equal(i8Res.status, 400);
    assert.match((await i8Res.json()).error, /I8|quality_score/i);

    // 6. Valid PUT persists atomically with 0o600 and returns ok
    const putOk = await fetch(`${run.url}api/genre-selection?doc=sample-1.md`, {
      method: 'PUT',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ genre_id: 'demo-synthetic' }),
    });
    assert.equal(putOk.status, 200);
    const putBody = await putOk.json();
    assert.equal(putBody.enabled, true);
    assert.equal(putBody.doc_key, 'sample-1.md');
    assert.equal(putBody.selection.genre_id, 'demo-synthetic');
    assert.equal(putBody.selection.version, 1);
    assert.equal(validateResolvedDocumentGenre(putBody.resolved).status, 'ok');

    const st = await stat(storeFile);
    assert.equal(st.mode & 0o777, 0o600);
    const persisted = JSON.parse(await readFile(storeFile, 'utf8'));
    assert.equal(persisted.schema_version, 1);
    assert.equal(persisted.selections['sample-1.md'].genre_id, 'demo-synthetic');
    assert.equal(persisted.selections['sample-1.md'].version, 1);

    // 7. version_changed when genre file version bumps
    const bumped = JSON.parse(await readFile(demoGenreCopy, 'utf8'));
    bumped.version = 2;
    await writeFile(demoGenreCopy, JSON.stringify(bumped, null, 2), 'utf8');
    const getChanged = await fetch(`${run.url}api/genre-selection?doc=sample-1.md`);
    assert.equal(getChanged.status, 200);
    const changedBody = await getChanged.json();
    assert.equal(validateResolvedDocumentGenre(changedBody.resolved).status, 'version_changed');
    assert.equal(changedBody.resolved.selection.version, 1);
    assert.equal(changedBody.resolved.entry.version, 2);

    // 8. missing_genre when genre file is removed (I3: no silent substitution to alpha-report)
    await unlink(demoGenreCopy);
    const getMissing = await fetch(`${run.url}api/genre-selection?doc=sample-1.md`);
    assert.equal(getMissing.status, 200);
    const missingBody = await getMissing.json();
    assert.equal(validateResolvedDocumentGenre(missingBody.resolved).status, 'missing_genre');
    assert.equal(missingBody.resolved.entry, null);
    assert.equal(missingBody.resolved.selection.genre_id, 'demo-synthetic');

    // 9. DELETE clears selection and is idempotent
    const del1 = await fetch(`${run.url}api/genre-selection?doc=sample-1.md`, { method: 'DELETE' });
    assert.equal(del1.status, 200);
    const del1Body = await del1.json();
    assert.equal(del1Body.selection, null);
    assert.equal(validateResolvedDocumentGenre(del1Body.resolved).status, 'unassigned');

    const del2 = await fetch(`${run.url}api/genre-selection?doc=sample-1.md`, { method: 'DELETE' });
    assert.equal(del2.status, 200);
    const del2Body = await del2.json();
    assert.equal(del2Body.selection, null);
    assert.equal(validateResolvedDocumentGenre(del2Body.resolved).status, 'unassigned');
  } finally {
    await run.close();
  }

  // 10. Symlink and corrupt store refusal without leaking raw file contents
  const secretTarget = join(dir, 'secret-store.txt');
  const linkStore = join(dir, 'store-link.json');
  const corruptStore = join(dir, 'store-corrupt.json');
  await writeFile(secretTarget, 'STORE_SYMLINK_SECRET_MARKER', 'utf8');
  await symlink(secretTarget, linkStore);
  await writeFile(corruptStore, 'STORE_CORRUPT_SECRET_MARKER {{{', 'utf8');

  const runLink = await createDemoServer({ port: 0, genresDir, genreStoreFile: linkStore });
  const runCorrupt = await createDemoServer({ port: 0, genresDir, genreStoreFile: corruptStore });
  try {
    const resLink = await fetch(`${runLink.url}api/genre-selection?doc=sample-1.md`);
    assert.equal(resLink.status, 500);
    assert.ok(!(await resLink.text()).includes('STORE_SYMLINK_SECRET_MARKER'));

    const resCorrupt = await fetch(`${runCorrupt.url}api/genre-selection?doc=sample-1.md`);
    assert.equal(resCorrupt.status, 500);
    assert.ok(!(await resCorrupt.text()).includes('STORE_CORRUPT_SECRET_MARKER'));

    const putLink = await fetch(`${runLink.url}api/genre-selection?doc=sample-1.md`, {
      method: 'PUT',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ genre_id: 'alpha-report' }),
    });
    assert.equal(putLink.status, 500);
    assert.equal(await readFile(secretTarget, 'utf8'), 'STORE_SYMLINK_SECRET_MARKER');
  } finally {
    await runLink.close();
    await runCorrupt.close();
    await rm(dir, { recursive: true, force: true });
  }
});

test('Python<->Node round-trip: store written by PUT /api/genre-selection resolves cleanly via service.genre_folder', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'ew-genre-py-'));
  const genresDir = join(dir, 'genres');
  const storeFile = join(dir, 'selections.json');
  const { mkdir } = await import('node:fs/promises');
  await mkdir(genresDir, { recursive: true });
  await copyFile(DEMO_GENRE_FILE, join(genresDir, 'demo.json'));
  await writeFile(join(genresDir, 'alpha.json'), JSON.stringify(makeSecondGenre(), null, 2), 'utf8');

  const run = await createDemoServer({ port: 0, genresDir, genreStoreFile: storeFile });
  try {
    const putRes = await fetch(`${run.url}api/genre-selection?doc=draft.md`, {
      method: 'PUT',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ genre_id: 'demo-synthetic' }),
    });
    assert.equal(putRes.status, 200);
    const putBody = await putRes.json();

    const pyCode = [
      'import json, sys',
      'from pathlib import Path',
      'from service.genre_folder import DocumentGenreStore, load_genre_folder',
      'catalog = load_genre_folder(Path(sys.argv[1]))',
      'store = DocumentGenreStore(Path(sys.argv[2]))',
      'resolved = store.resolve("draft.md", catalog)',
      'out = {',
      '    "doc_key": resolved.doc_key,',
      '    "status": resolved.status,',
      '    "selection": {',
      '        "doc_key": resolved.selection.doc_key,',
      '        "genre_id": resolved.selection.genre_id,',
      '        "version": resolved.selection.version,',
      '        "content_hash": resolved.selection.content_hash,',
      '        "selected_at": resolved.selection.selected_at,',
      '    } if resolved.selection else None,',
      '    "entry": {',
      '        "genre_id": resolved.entry.genre_id,',
      '        "display_name": resolved.entry.display_name,',
      '        "version": resolved.entry.version,',
      '        "content_hash": resolved.entry.content_hash,',
      '    } if resolved.entry else None,',
      '}',
      'print(json.dumps(out), end="")',
    ].join('\n');

    const pyRes = spawnSync(PYTHON_BIN, ['-c', pyCode, genresDir, storeFile], {
      cwd: REPO_DIR,
      encoding: 'utf8',
      timeout: 20_000,
    });
    assert.equal(pyRes.status, 0, `Python DocumentGenreStore.resolve() failed (${PYTHON_BIN}): ${pyRes.stderr}`);
    const pyResolved = JSON.parse(pyRes.stdout);

    assert.equal(pyResolved.status, 'ok');
    assert.equal(pyResolved.doc_key, 'draft.md');
    assert.deepEqual(pyResolved.selection, putBody.selection);
    assert.equal(pyResolved.entry.genre_id, putBody.resolved.entry.genre_id);
    assert.equal(pyResolved.entry.display_name, putBody.resolved.entry.display_name);
    assert.equal(pyResolved.entry.version, putBody.resolved.entry.version);
    assert.equal(pyResolved.entry.content_hash, putBody.resolved.entry.content_hash);
  } finally {
    await run.close();
    await rm(dir, { recursive: true, force: true });
  }
});
