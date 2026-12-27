// IA-05: Opt-in append-only /api/edit-log endpoints (EL-01, I6, I7, I8, I9) and Python<->Node round-trip tests.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { mkdtemp, readFile, rm, stat, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { EditorState } from '@milkdown/prose/state';
import { parseMarkdown, assignIds, idPlugin, provenancePlugin, provenanceKey } from 'docmodel';
import { editLogHookPlugin } from '../src/edit-log.js';
import { startDemoServer, startServer } from '../demo/server.js';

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

function makeValidEntry(overrides = {}) {
  return {
    genre: 'research-paper',
    section_type: 'methods',
    move: 'describe-sample',
    original_text: 'Original synthetic sentence.',
    candidate: 'Candidate synthetic sentence.',
    final_text: 'Final synthetic sentence.',
    action: 'accept',
    panel_values: { grounding: 'supported', length_delta: 2, nested: { ok: true } },
    generation_run_id: 'run-ia05-1',
    timestamp: '2026-12-27T10:00:00.000Z',
    ...overrides,
  };
}

test('GET/POST /api/edit-log return 503 when --edit-log is omitted (I6 opt-in) and 405 for disallowed methods (I7)', async () => {
  const run = await startServer({ port: 0 });
  try {
    assert.equal(run.editLogFile, null);

    const getRes = await fetch(`${run.url}api/edit-log`);
    assert.equal(getRes.status, 503);
    const getBody = await getRes.json();
    assert.equal(getBody.enabled, false);
    assert.match(getBody.error, /not configured/i);

    const postRes = await fetch(`${run.url}api/edit-log`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(makeValidEntry()),
    });
    assert.equal(postRes.status, 503);
    const postBody = await postRes.json();
    assert.equal(postBody.enabled, false);

    for (const method of ['PUT', 'PATCH', 'DELETE']) {
      const res = await fetch(`${run.url}api/edit-log`, { method });
      assert.equal(res.status, 405, `expected 405 for ${method} /api/edit-log`);
    }
  } finally {
    await run.close();
  }
});

test('POST and GET /api/edit-log append canonical 10-field EL-01 JSONL with 0o600 permissions and enforce append-only 405', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'ew-edit-log-'));
  const editLogFile = join(dir, 'nested', 'edit-log.jsonl');
  const run = await startDemoServer({ port: 0, editLogFile });
  try {
    assert.equal(run.editLogFile, editLogFile);

    // Append-only: PUT/PATCH/DELETE refused with 405 even when configured
    for (const method of ['PUT', 'PATCH', 'DELETE']) {
      const res = await fetch(`${run.url}api/edit-log`, { method });
      assert.equal(res.status, 405, `expected 405 for ${method} /api/edit-log`);
    }

    // Initially empty before file exists
    const initRes = await fetch(`${run.url}api/edit-log`);
    assert.equal(initRes.status, 200);
    assert.deepEqual(await initRes.json(), { schema_version: 1, count: 0, entries: [] });

    // POST an entry with extra hook metadata (node_id/from_kind/to_kind/cause): only canonical 10 fields persisted
    const e1 = makeValidEntry({
      action: 'accept',
      timestamp: '2026-12-27T10:01:00+00:00',
    });
    const post1 = await fetch(`${run.url}api/edit-log`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ ...e1, node_id: 'n1', from_kind: 'machine', to_kind: 'machine', cause: 'accept' }),
    });
    assert.equal(post1.status, 201);
    assert.deepEqual(await post1.json(), { id: 1, count: 1 });

    // Concurrent POSTs serialize cleanly without corrupting JSONL lines
    const e2 = makeValidEntry({ action: 'edit', final_text: 'Edited synthetic.', timestamp: '2026-12-27T10:02:00Z' });
    const e3 = makeValidEntry({ action: 'reject', final_text: '', timestamp: '2026-12-27T10:03:00-00:00' });
    const [post2, post3] = await Promise.all([
      fetch(`${run.url}api/edit-log`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(e2),
      }),
      fetch(`${run.url}api/edit-log`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(e3),
      }),
    ]);
    assert.equal(post2.status, 201);
    assert.equal(post3.status, 201);
    const ids = [(await post2.json()).id, (await post3.json()).id].sort((a, b) => a - b);
    assert.deepEqual(ids, [2, 3]);

    // Permissions are 0o600
    const st = await stat(editLogFile);
    assert.equal(st.mode & 0o777, 0o600);

    // GET returns schema_version 1, count 3, and canonical 10-field entries
    const getRes = await fetch(`${run.url}api/edit-log`);
    assert.equal(getRes.status, 200);
    const body = await getRes.json();
    assert.equal(body.schema_version, 1);
    assert.equal(body.count, 3);
    assert.equal(body.entries.length, 3);
    assert.deepEqual(Object.keys(body.entries[0]).sort(), [
      'action', 'candidate', 'final_text', 'generation_run_id', 'genre',
      'move', 'original_text', 'panel_values', 'section_type', 'timestamp',
    ]);
    assert.deepEqual(body.entries[0], e1);
  } finally {
    await run.close();
    await rm(dir, { recursive: true, force: true });
  }
});

test('POST /api/edit-log returns 400 on invalid JSON, schema violations, or I8 aggregate keys without echoing raw document text', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'ew-edit-log-val-'));
  const editLogFile = join(dir, 'edit-log.jsonl');
  const run = await startDemoServer({ port: 0, editLogFile });
  const SECRET_DOC_TEXT = 'PRIVATE_DOCUMENT_SENTENCE_NEVER_ECHO';
  try {
    // Malformed JSON containing secret text
    const badJson = await fetch(`${run.url}api/edit-log`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: `{"original_text": "${SECRET_DOC_TEXT}",`,
    });
    assert.equal(badJson.status, 400);
    assert.ok(!(await badJson.text()).includes(SECRET_DOC_TEXT));

    const badPayloads = [
      [],
      'string',
      null,
      // Missing required field
      (() => { const e = makeValidEntry({ original_text: SECRET_DOC_TEXT }); delete e.generation_run_id; return e; })(),
      // Invalid action
      makeValidEntry({ original_text: SECRET_DOC_TEXT, action: 'insert' }),
      // Non-string text field
      makeValidEntry({ original_text: SECRET_DOC_TEXT, final_text: 123 }),
      // Non-object panel_values
      makeValidEntry({ original_text: SECRET_DOC_TEXT, panel_values: ['bad'] }),
      makeValidEntry({ original_text: SECRET_DOC_TEXT, panel_values: null }),
      // Forbidden I8 aggregate/score keys (top-level and nested, case-insensitive)
      makeValidEntry({ original_text: SECRET_DOC_TEXT, panel_values: { overall_score: 0.9 } }),
      makeValidEntry({ original_text: SECRET_DOC_TEXT, panel_values: { nested: { Quality_Score: 0.8 } } }),
      makeValidEntry({ original_text: SECRET_DOC_TEXT, panel_values: { list: [{ COMBINED_SCORE: 1 }] } }),
      makeValidEntry({ original_text: SECRET_DOC_TEXT, panel_values: { nested: { weighted_sum: 0.5 } } }),
      makeValidEntry({ original_text: SECRET_DOC_TEXT, panel_values: { nested: { score_mean: 0.5 } } }),
      // Invalid timestamps
      makeValidEntry({ original_text: SECRET_DOC_TEXT, timestamp: '2026-12-27T10:00:00+02:00' }),
      makeValidEntry({ original_text: SECRET_DOC_TEXT, timestamp: '2026-12-27T10:00:00' }),
      makeValidEntry({ original_text: SECRET_DOC_TEXT, timestamp: '2026-02-30T00:00:00Z' }),
      makeValidEntry({ original_text: SECRET_DOC_TEXT, timestamp: 'not-a-timestamp' }),
    ];

    for (const payload of badPayloads) {
      const res = await fetch(`${run.url}api/edit-log`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(payload),
      });
      assert.equal(res.status, 400, `expected 400 for payload: ${JSON.stringify(payload)}`);
      const text = await res.text();
      assert.ok(!text.includes(SECRET_DOC_TEXT), 'error response must never echo raw document text');
    }

    // Store was never created on failed validations
    assert.equal(existsSync(editLogFile), false);
  } finally {
    await run.close();
    await rm(dir, { recursive: true, force: true });
  }
});

test('GET and POST /api/edit-log fail closed with 500 on symlink or corrupt store without leaking raw file contents', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'ew-edit-log-corrupt-'));
  const secretTarget = join(dir, 'secret.txt');
  const linkStore = join(dir, 'edit-log-link.jsonl');
  const corruptJsonStore = join(dir, 'edit-log-corrupt.jsonl');
  const truncatedStore = join(dir, 'edit-log-truncated.jsonl');
  const badSchemaStore = join(dir, 'edit-log-badschema.jsonl');

  await writeFile(secretTarget, 'EDIT_LOG_SYMLINK_SECRET_DO_NOT_LEAK\n', 'utf8');
  await symlink(secretTarget, linkStore);
  await writeFile(corruptJsonStore, 'EDIT_LOG_CORRUPT_SECRET_DO_NOT_LEAK {{{\n', 'utf8');
  await writeFile(truncatedStore, JSON.stringify(makeValidEntry({ original_text: 'TRUNCATED_SECRET_DO_NOT_LEAK' })), 'utf8');
  await writeFile(badSchemaStore, JSON.stringify(makeValidEntry({ original_text: 'BADSCHEMA_SECRET_DO_NOT_LEAK', action: 'bogus' })) + '\n', 'utf8');

  const cases = [
    { path: linkStore, secret: 'EDIT_LOG_SYMLINK_SECRET_DO_NOT_LEAK' },
    { path: corruptJsonStore, secret: 'EDIT_LOG_CORRUPT_SECRET_DO_NOT_LEAK' },
    { path: truncatedStore, secret: 'TRUNCATED_SECRET_DO_NOT_LEAK' },
    { path: badSchemaStore, secret: 'BADSCHEMA_SECRET_DO_NOT_LEAK' },
  ];

  try {
    for (const c of cases) {
      const run = await startDemoServer({ port: 0, editLogFile: c.path });
      try {
        const getRes = await fetch(`${run.url}api/edit-log`);
        assert.equal(getRes.status, 500, `expected GET 500 for ${c.path}`);
        assert.ok(!(await getRes.text()).includes(c.secret));

        const postRes = await fetch(`${run.url}api/edit-log`, {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify(makeValidEntry()),
        });
        assert.equal(postRes.status, 500, `expected POST 500 for ${c.path}`);
        assert.ok(!(await postRes.text()).includes(c.secret));
      } finally {
        await run.close();
      }
    }
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('Python<->Node contract round-trip: editLogHookPlugin -> POST/GET /api/edit-log -> editlog.schema + EditLogStore', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'ew-edit-log-py-'));
  const editLogFile = join(dir, 'edit-log.jsonl');
  const run = await startDemoServer({ port: 0, editLogFile });
  try {
    // Drive editLogHookPlugin to produce accept, edit, and reject entries
    const hookedEntries = [];
    const doc = assignIds(parseMarkdown('# Title\n\nFirst para.\n\nSecond para.\n'));
    let state = EditorState.create({
      doc,
      plugins: [
        idPlugin(),
        provenancePlugin(),
        editLogHookPlugin({
          onEntry: (entry) => hookedEntries.push(entry),
          now: () => '2026-12-27T10:15:00.000Z',
          getContext: () => ({
            genre: 'article',
            section_type: 'methods',
            move: 'describe-sample',
            original_text: 'Original synthetic text.',
            panel_values: { grounding: 'supported', count: 2, flags: [true, false] },
          }),
        }),
      ],
    });
    const findBlock = (text) => {
      let found = null;
      state.doc.descendants((node, pos) => {
        if (!found && node.isTextblock && node.textContent === text) found = { id: node.attrs.id, pos, node };
      });
      return found;
    };
    const first = findBlock('First para.');
    const second = findBlock('Second para.');
    state = state.apply(state.tr.setMeta(provenanceKey, { machine: { run: 'run-rt-1', ids: [first.id, second.id] } }));
    state = state.apply(state.tr.setMeta(provenanceKey, { accept: [first.id] }));
    state = state.apply(state.tr.insertText(' refined', first.pos + 1 + first.node.content.size));
    state = state.apply(state.tr.setMeta(provenanceKey, { reject: [second.id] }));

    assert.equal(hookedEntries.length, 3);

    // POST each hooked entry to /api/edit-log
    for (let i = 0; i < hookedEntries.length; i += 1) {
      const res = await fetch(`${run.url}api/edit-log`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(hookedEntries[i]),
      });
      assert.equal(res.status, 201);
      assert.deepEqual(await res.json(), { id: i + 1, count: i + 1 });
    }

    // Read back via GET /api/edit-log and raw JSONL file
    const getRes = await fetch(`${run.url}api/edit-log`);
    assert.equal(getRes.status, 200);
    const getBody = await getRes.json();
    assert.equal(getBody.schema_version, 1);
    assert.equal(getBody.count, 3);
    assert.equal(getBody.entries.length, 3);

    const rawLines = (await readFile(editLogFile, 'utf8')).trimEnd().split('\n');
    assert.equal(rawLines.length, 3);
    assert.deepEqual(rawLines.map((l) => JSON.parse(l)), getBody.entries);

    // Validate both GET payload and JSONL file with Python editlog.schema + editlog.store.EditLogStore(':memory:')
    const pyCode = [
      'import json, sys',
      'from pathlib import Path',
      'from editlog.schema import EditLogEntry, validate_entry',
      'from editlog.store import EditLogStore',
      'jsonl_path = Path(sys.argv[1])',
      'api_entries = json.loads(sys.stdin.read())',
      'file_entries = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]',
      'assert file_entries == api_entries, "JSONL file and GET /api/edit-log diverged"',
      'field_names = set(EditLogEntry.field_names())',
      'with EditLogStore(":memory:") as store:',
      '    for raw in file_entries:',
      '        assert set(raw.keys()) == field_names, f"unexpected keys: {set(raw.keys())}"',
      '        entry = EditLogEntry(**raw)',
      '        validate_entry(entry)',
      '        store.append(entry)',
      '    assert store.count() == 3',
      '    stored = [',
      '        {k: getattr(e, k) for k in EditLogEntry.field_names()}',
      '        for _, e in store.iter_entries()',
      '    ]',
      'print(json.dumps(stored), end="")',
    ].join('\n');

    const pyRes = spawnSync(PYTHON_BIN, ['-c', pyCode, editLogFile], {
      cwd: REPO_DIR,
      input: JSON.stringify(getBody.entries),
      encoding: 'utf8',
      timeout: 20_000,
    });
    assert.equal(pyRes.status, 0, `Python EditLogStore round-trip failed (${PYTHON_BIN}): ${pyRes.stderr}`);
    assert.deepEqual(JSON.parse(pyRes.stdout), getBody.entries);
  } finally {
    await run.close();
    await rm(dir, { recursive: true, force: true });
  }
});
