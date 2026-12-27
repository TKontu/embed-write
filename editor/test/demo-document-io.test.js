// AP-02: Opt-in recent-files, external-change check, conflict guard on PUT, and Python<->Node round-trip tests.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { mkdtemp, readFile, realpath, rm, stat, symlink, unlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { startDemoServer, startServer } from '../demo/server.js';
import { validateExternalChange, validateRecentFiles } from '../src/document-io-bar.js';

const REPO_DIR = resolve(fileURLToPath(new URL('../..', import.meta.url)));
const SHARED_VENV_PYTHON = '/work/embed-write/.venv/bin/python';

/**
 * Resolve a Python executable portably across local worktrees and CI runners.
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
const sha256 = (text) => createHash('sha256').update(Buffer.from(text, 'utf8')).digest('hex');

test('GET /api/recent-files returns 503 when disabled and 405 for non-GET', async () => {
  const run = await startServer({ port: 0 });
  try {
    const getRes = await fetch(`${run.url}api/recent-files`);
    assert.equal(getRes.status, 503);
    const body = await getRes.json();
    assert.equal(body.enabled, false);
    assert.match(body.error, /not configured/i);

    for (const method of ['POST', 'PUT', 'DELETE']) {
      const res = await fetch(`${run.url}api/recent-files`, { method });
      assert.equal(res.status, 405, `expected 405 for ${method} /api/recent-files`);
    }
  } finally {
    await run.close();
  }
});

test('GET/PUT /api/sample records recent files (newest-first, deduped, capped, 0o600) and exposes sha256 & mtime_ns', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'ew-doc-io-recent-'));
  const samplesDir = join(dir, 'samples');
  const recentFile = join(dir, 'state', 'recent.json');
  const { mkdir } = await import('node:fs/promises');
  await mkdir(samplesDir, { recursive: true });

  const docs = {
    'a.md': '# Doc A\n\nFirst paragraph.\n',
    'b.md': '# Doc B\n\nSecond paragraph.\n',
    'c.md': '# Doc C\n\nThird paragraph.\n',
  };
  for (const [name, content] of Object.entries(docs)) {
    await writeFile(join(samplesDir, name), content, 'utf8');
  }

  const run = await startDemoServer({
    dir: samplesDir,
    port: 0,
    recentFilesFile: recentFile,
    recentFilesMaxEntries: 2,
  });
  try {
    // Initially empty
    const initRes = await fetch(`${run.url}api/recent-files`);
    assert.equal(initRes.status, 200);
    const initBody = validateRecentFiles(await initRes.json());
    assert.equal(initBody.schema_version, 1);
    assert.deepEqual(initBody.entries, []);

    // GET a.md -> records a.md and includes sha256 & mtime_ns headers
    const getA = await fetch(`${run.url}api/sample/a.md`);
    assert.equal(getA.status, 200);
    assert.equal(await getA.text(), docs['a.md']);
    assert.equal(getA.headers.get('x-content-sha256'), sha256(docs['a.md']));
    assert.match(getA.headers.get('x-mtime-ns') ?? '', /^\d+$/);

    // GET b.md -> newest-first: [b, a]
    const getB = await fetch(`${run.url}api/sample/b.md`);
    assert.equal(getB.status, 200);

    // PUT a.md -> updates sha256, deduplicates & moves a.md to front: [a, b]
    const updatedA = '# Doc A\n\nUpdated paragraph.\n';
    const putA = await fetch(`${run.url}api/sample/a.md`, {
      method: 'PUT',
      headers: { 'content-type': 'text/markdown' },
      body: updatedA,
    });
    assert.equal(putA.status, 200);
    const putABody = await putA.json();
    assert.equal(putABody.saved, 'a.md');
    assert.equal(putABody.sha256, sha256(updatedA));
    assert.equal(typeof putABody.mtime_ns, 'number');
    assert.ok(Number.isInteger(putABody.mtime_ns) && putABody.mtime_ns > 0);
    assert.equal(putA.headers.get('x-content-sha256'), sha256(updatedA));

    const afterPut = validateRecentFiles(await (await fetch(`${run.url}api/recent-files`)).json());
    assert.equal(afterPut.entries.length, 2);
    assert.equal(afterPut.entries[0].path, await realpath(join(samplesDir, 'a.md')));
    assert.equal(afterPut.entries[0].content_sha256, sha256(updatedA));
    assert.equal(afterPut.entries[1].path, await realpath(join(samplesDir, 'b.md')));

    // GET c.md -> cap=2 evicts b.md: [c, a]
    assert.equal((await fetch(`${run.url}api/sample/c.md`)).status, 200);
    const capped = validateRecentFiles(await (await fetch(`${run.url}api/recent-files`)).json());
    assert.equal(capped.entries.length, 2);
    assert.equal(capped.entries[0].path, await realpath(join(samplesDir, 'c.md')));
    assert.equal(capped.entries[1].path, await realpath(join(samplesDir, 'a.md')));

    // Store permissions are 0o600
    const st = await stat(recentFile);
    assert.equal(st.mode & 0o777, 0o600);
  } finally {
    await run.close();
    await rm(dir, { recursive: true, force: true });
  }
});

test('GET /api/recent-files fails closed with 500 on symlink or corrupt store without leaking raw contents', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'ew-doc-io-corrupt-'));
  const secretTarget = join(dir, 'secret.txt');
  const linkStore = join(dir, 'recent-link.json');
  const corruptStore = join(dir, 'recent-corrupt.json');
  await writeFile(secretTarget, 'RECENT_SYMLINK_SECRET_DO_NOT_LEAK', 'utf8');
  await symlink(secretTarget, linkStore);
  await writeFile(corruptStore, 'RECENT_CORRUPT_SECRET_DO_NOT_LEAK {{{', 'utf8');

  const runLink = await startDemoServer({ port: 0, recentFilesFile: linkStore });
  const runCorrupt = await startDemoServer({ port: 0, recentFilesFile: corruptStore });
  try {
    const resLink = await fetch(`${runLink.url}api/recent-files`);
    assert.equal(resLink.status, 500);
    assert.ok(!(await resLink.text()).includes('RECENT_SYMLINK_SECRET_DO_NOT_LEAK'));

    const resCorrupt = await fetch(`${runCorrupt.url}api/recent-files`);
    assert.equal(resCorrupt.status, 500);
    assert.ok(!(await resCorrupt.text()).includes('RECENT_CORRUPT_SECRET_DO_NOT_LEAK'));
  } finally {
    await runLink.close();
    await runCorrupt.close();
    await rm(dir, { recursive: true, force: true });
  }
});

test('GET /api/external-change reports unchanged, changed, missing, validates inputs (400), and enforces GET (405)', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'ew-doc-io-ext-'));
  const filePath = join(dir, 'doc.md');
  const v1 = '# Title\n\nVersion one.\n';
  const v2 = '# Title\n\nVersion two.\n';
  await writeFile(filePath, v1, 'utf8');

  const run = await startDemoServer({ dir, port: 0 });
  try {
    // 405 on non-GET
    for (const method of ['POST', 'PUT', 'DELETE']) {
      const res = await fetch(`${run.url}api/external-change?name=doc.md&sha256=${sha256(v1)}`, { method });
      assert.equal(res.status, 405);
    }

    // 400 on invalid name or sha256
    for (const q of [
      '',
      'name=../escape.md&sha256=' + sha256(v1),
      'name=bad.txt&sha256=' + sha256(v1),
      'name=doc.md',
      'name=doc.md&sha256=not-hex',
      'name=doc.md&sha256=' + 'a'.repeat(63),
    ]) {
      const res = await fetch(`${run.url}api/external-change?${q}`);
      assert.equal(res.status, 400, `expected 400 for query ${q}`);
    }

    // unchanged
    const rUnchanged = await fetch(`${run.url}api/external-change?name=doc.md&sha256=${sha256(v1)}`);
    assert.equal(rUnchanged.status, 200);
    const bUnchanged = validateExternalChange(await rUnchanged.json());
    assert.equal(bUnchanged.name, 'doc.md');
    assert.equal(bUnchanged.status, 'unchanged');
    assert.equal(bUnchanged.expected_sha256, sha256(v1));
    assert.equal(bUnchanged.current_sha256, sha256(v1));
    assert.ok(typeof bUnchanged.mtime_ns === 'number' && bUnchanged.mtime_ns > 0);

    // changed
    await writeFile(filePath, v2, 'utf8');
    const rChanged = await fetch(`${run.url}api/external-change?name=doc.md&sha256=${sha256(v1)}`);
    assert.equal(rChanged.status, 200);
    const bChanged = validateExternalChange(await rChanged.json());
    assert.equal(bChanged.status, 'changed');
    assert.equal(bChanged.expected_sha256, sha256(v1));
    assert.equal(bChanged.current_sha256, sha256(v2));

    // missing
    await unlink(filePath);
    const rMissing = await fetch(`${run.url}api/external-change?name=doc.md&sha256=${sha256(v1)}`);
    assert.equal(rMissing.status, 200);
    const bMissing = validateExternalChange(await rMissing.json());
    assert.equal(bMissing.status, 'missing');
    assert.equal(bMissing.current_sha256, null);
    assert.equal(bMissing.mtime_ns, null);
  } finally {
    await run.close();
    await rm(dir, { recursive: true, force: true });
  }
});

test('PUT /api/sample conflict guard returns 409 external_change on ?expected_sha256= or If-Match mismatch and leaves disk untouched', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'ew-doc-io-conflict-'));
  const recentFile = join(dir, 'recent.json');
  const filePath = join(dir, 'doc.md');
  const v1 = '# Title\n\nInitial.\n';
  const external = '# Title\n\nExternal edit.\n';
  const local = '# Title\n\nLocal edit.\n';
  await writeFile(filePath, v1, 'utf8');

  const run = await startDemoServer({ dir, port: 0, recentFilesFile: recentFile });
  try {
    // External writer modifies file
    await writeFile(filePath, external, 'utf8');

    // Conflict via ?expected_sha256=
    const rQuery = await fetch(`${run.url}api/sample/doc.md?expected_sha256=${sha256(v1)}`, {
      method: 'PUT',
      headers: { 'content-type': 'text/markdown' },
      body: local,
    });
    assert.equal(rQuery.status, 409);
    const bQuery = await rQuery.json();
    assert.equal(bQuery.error, 'external_change');
    assert.equal(bQuery.expected_sha256, sha256(v1));
    assert.equal(bQuery.current_sha256, sha256(external));
    assert.ok(typeof bQuery.mtime_ns === 'number' && bQuery.mtime_ns > 0);
    assert.equal(await readFile(filePath, 'utf8'), external);

    // Invalid ?expected_sha256= -> 400
    const rBad = await fetch(`${run.url}api/sample/doc.md?expected_sha256=not-hex`, {
      method: 'PUT',
      headers: { 'content-type': 'text/markdown' },
      body: local,
    });
    assert.equal(rBad.status, 400);
    assert.equal(await readFile(filePath, 'utf8'), external);

    // Conflict via If-Match
    const rHeader = await fetch(`${run.url}api/sample/doc.md`, {
      method: 'PUT',
      headers: { 'content-type': 'text/markdown', 'if-match': `"${sha256(v1)}"` },
      body: local,
    });
    assert.equal(rHeader.status, 409);
    const bHeader = await rHeader.json();
    assert.equal(bHeader.error, 'external_change');
    assert.equal(bHeader.expected_sha256, sha256(v1));
    assert.equal(bHeader.current_sha256, sha256(external));
    assert.equal(await readFile(filePath, 'utf8'), external);

    // Matching ?expected_sha256= succeeds
    const rOk = await fetch(`${run.url}api/sample/doc.md?expected_sha256=${sha256(external)}`, {
      method: 'PUT',
      headers: { 'content-type': 'text/markdown' },
      body: local,
    });
    assert.equal(rOk.status, 200);
    assert.equal(await readFile(filePath, 'utf8'), local);
  } finally {
    await run.close();
    await rm(dir, { recursive: true, force: true });
  }
});

test('Python<->Node round-trip: recent-files store written by demo server loads cleanly in service.document_io.RecentFilesStore', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'ew-doc-io-py-'));
  const samplesDir = join(dir, 'samples');
  const recentFile = join(dir, 'recent.json');
  const { mkdir } = await import('node:fs/promises');
  await mkdir(samplesDir, { recursive: true });

  const text1 = '# Report One\n\nSynthetic text one.\n';
  const text2 = '# Report Two\n\nSynthetic text two.\n';
  await writeFile(join(samplesDir, 'one.md'), text1, 'utf8');
  await writeFile(join(samplesDir, 'two.md'), text2, 'utf8');

  const run = await startDemoServer({ dir: samplesDir, port: 0, recentFilesFile: recentFile });
  try {
    assert.equal((await fetch(`${run.url}api/sample/one.md`)).status, 200);
    assert.equal((await fetch(`${run.url}api/sample/two.md`)).status, 200);
    const nodeRecent = validateRecentFiles(await (await fetch(`${run.url}api/recent-files`)).json());

    const pyCode = [
      'import json, sys',
      'from pathlib import Path',
      'from service.document_io import RecentFilesStore',
      'store = RecentFilesStore(Path(sys.argv[1]))',
      'entries = store.list_recent()',
      'out = {',
      '    "schema_version": 1,',
      '    "entries": [',
      '        {"path": e.path, "opened_at": e.opened_at, "content_sha256": e.content_sha256}',
      '        for e in entries',
      '    ],',
      '}',
      'print(json.dumps(out), end="")',
    ].join('\n');

    const pyRes = spawnSync(PYTHON_BIN, ['-c', pyCode, recentFile], {
      cwd: REPO_DIR,
      encoding: 'utf8',
      timeout: 20_000,
    });
    assert.equal(pyRes.status, 0, `Python RecentFilesStore.list_recent() failed (${PYTHON_BIN}): ${pyRes.stderr}`);
    const pyRecent = JSON.parse(pyRes.stdout);

    assert.deepEqual(pyRecent, nodeRecent);
    assert.equal(pyRecent.entries.length, 2);
    assert.equal(pyRecent.entries[0].path, await realpath(join(samplesDir, 'two.md')));
    assert.equal(pyRecent.entries[0].content_sha256, sha256(text2));
    assert.equal(pyRecent.entries[1].path, await realpath(join(samplesDir, 'one.md')));
    assert.equal(pyRecent.entries[1].content_sha256, sha256(text1));
  } finally {
    await run.close();
    await rm(dir, { recursive: true, force: true });
  }
});
