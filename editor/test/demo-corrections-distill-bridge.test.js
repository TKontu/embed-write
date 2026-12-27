// IN-05 -> DS-01/DS-02/DS-03: opt-in --candidate-labels distillation bridge tests (I6, I7, I8, I9).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { mkdtemp, readFile, rm, stat, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { startDemoServer, startServer } from '../demo/server.js';

const REPO_DIR = resolve(fileURLToPath(new URL('../..', import.meta.url)));
const SHARED_VENV_PYTHON = '/work/embed-write/.venv/bin/python';

/**
 * Resolve a Python executable portably across local worktrees and CI runners.
 * Mirrors editor/test/demo-edit-log.test.js so `env -u PYTHON_BIN` works cleanly.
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

test('default mode (--candidate-labels omitted): PUT /api/corrections works identically and writes no candidate-labels file (I6)', async () => {
  const tmp = await mkdtemp(join(tmpdir(), 'ew-in05-default-'));
  const samplesDir = join(tmp, 'samples');
  const correctionsDir = join(tmp, 'corrections');
  const unusedLabelsFile = join(tmp, 'candidate-labels.jsonl');
  await rm(samplesDir, { recursive: true, force: true });
  const { mkdir } = await import('node:fs/promises');
  await mkdir(samplesDir, { recursive: true });
  await writeFile(join(samplesDir, 'a.md'), '# Synthetic\n\nParagraph.\n', 'utf8');

  const run = await startServer({ dir: samplesDir, port: 0, correctionsDir });
  try {
    assert.equal(run.candidateLabelsFile, null);
    const list = [{ block: 0, label: 'finding', previous: 'context', source: 'expert', timestamp: 100 }];
    const res = await fetch(`${run.url}api/corrections/a.md`, {
      method: 'PUT',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(list),
    });
    assert.equal(res.status, 200);
    assert.deepEqual(await res.json(), { saved: 'a.md', corrections: 1 });
    assert.equal(existsSync(join(correctionsDir, 'a.corrections.json')), true);
    assert.equal(existsSync(unusedLabelsFile), false);
  } finally {
    await run.close();
    await rm(tmp, { recursive: true, force: true });
  }
});

test('enabled mode (candidateLabelsFile set): writes canonical DS-01 expert JSONL with 0o600, deduplicates, and appends new corrections', async () => {
  const tmp = await mkdtemp(join(tmpdir(), 'ew-in05-enabled-'));
  const correctionsDir = join(tmp, 'corrections');
  const candidateLabelsFile = join(tmp, 'nested', 'candidate-labels.jsonl');
  const run = await startDemoServer({ port: 0, correctionsDir, candidateLabelsFile });
  try {
    assert.equal(run.candidateLabelsFile, candidateLabelsFile);

    const firstList = [
      { block: 0, label: 'finding', previous: 'context', source: 'expert', timestamp: 1700000001 },
    ];
    const res1 = await fetch(`${run.url}api/corrections/synthetic-sample-1.md`, {
      method: 'PUT',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(firstList),
    });
    assert.equal(res1.status, 200);
    const body1 = await res1.json();
    assert.equal(body1.saved, 'synthetic-sample-1.md');
    assert.equal(body1.corrections, 1);
    assert.equal(body1.candidate_labels_appended, 1);

    // Permissions are 0o600
    const st = await stat(candidateLabelsFile);
    assert.equal(st.mode & 0o777, 0o600);

    // Repeating the same PUT appends zero duplicate lines
    const res2 = await fetch(`${run.url}api/corrections/synthetic-sample-1.md`, {
      method: 'PUT',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(firstList),
    });
    assert.equal(res2.status, 200);
    const body2 = await res2.json();
    assert.equal(body2.saved, 'synthetic-sample-1.md');
    assert.equal(body2.corrections, 1);
    assert.equal(body2.candidate_labels_appended, 0);

    // Adding a second correction appends only the new one
    const secondList = [
      ...firstList,
      { block: 2, label: 'method', previous: 'gap', source: 'expert', timestamp: 1700000002 },
    ];
    const res3 = await fetch(`${run.url}api/corrections/synthetic-sample-1.md`, {
      method: 'PUT',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(secondList),
    });
    assert.equal(res3.status, 200);
    const body3 = await res3.json();
    assert.equal(body3.saved, 'synthetic-sample-1.md');
    assert.equal(body3.corrections, 2);
    assert.equal(body3.candidate_labels_appended, 1);

    const rawLines = (await readFile(candidateLabelsFile, 'utf8')).trimEnd().split('\n');
    assert.equal(rawLines.length, 2);
    assert.deepEqual(rawLines.map((l) => JSON.parse(l)), [
      { node_id: 'synthetic-sample-1#block-0', label: 'finding', source: 'expert', timestamp: 1700000001 },
      { node_id: 'synthetic-sample-1#block-2', label: 'method', source: 'expert', timestamp: 1700000002 },
    ]);

    // Concurrent PUTs across samples serialize cleanly without corrupting JSONL lines
    const [c1, c2] = await Promise.all([
      fetch(`${run.url}api/corrections/synthetic-sample-2.md`, {
        method: 'PUT',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify([{ block: 1, label: 'gap', previous: 'context', source: 'expert', timestamp: 1700000003 }]),
      }),
      fetch(`${run.url}api/corrections/synthetic-sample-3.md`, {
        method: 'PUT',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify([{ block: 3, label: 'context', previous: 'finding', source: 'expert', timestamp: 1700000004 }]),
      }),
    ]);
    assert.equal(c1.status, 200);
    assert.equal(c2.status, 200);
    const allLines = (await readFile(candidateLabelsFile, 'utf8')).trimEnd().split('\n');
    assert.equal(allLines.length, 4);
    for (const line of allLines) {
      const rec = JSON.parse(line);
      assert.equal(rec.source, 'expert');
    }
  } finally {
    await run.close();
    await rm(tmp, { recursive: true, force: true });
  }
});

test('PUT /api/corrections fails closed with 500 on symlink or corrupt candidateLabelsFile without leaking raw file contents', async () => {
  const tmp = await mkdtemp(join(tmpdir(), 'ew-in05-failclosed-'));
  const correctionsDir = join(tmp, 'corrections');
  const secretTarget = join(tmp, 'secret.txt');
  const linkStore = join(tmp, 'labels-link.jsonl');
  const corruptStore = join(tmp, 'labels-corrupt.jsonl');
  const truncatedStore = join(tmp, 'labels-truncated.jsonl');

  await writeFile(secretTarget, 'CANDIDATE_SYMLINK_SECRET_DO_NOT_LEAK\n', 'utf8');
  await symlink(secretTarget, linkStore);
  await writeFile(corruptStore, 'CANDIDATE_CORRUPT_SECRET_DO_NOT_LEAK {{{\n', 'utf8');
  await writeFile(
    truncatedStore,
    JSON.stringify({ node_id: 'TRUNCATED_SECRET_DO_NOT_LEAK', label: 'finding', source: 'expert', timestamp: 1 }),
    'utf8',
  );

  const cases = [
    { path: linkStore, secret: 'CANDIDATE_SYMLINK_SECRET_DO_NOT_LEAK' },
    { path: corruptStore, secret: 'CANDIDATE_CORRUPT_SECRET_DO_NOT_LEAK' },
    { path: truncatedStore, secret: 'TRUNCATED_SECRET_DO_NOT_LEAK' },
  ];

  const payload = JSON.stringify([
    { block: 0, label: 'finding', previous: 'context', source: 'expert', timestamp: 10 },
  ]);

  try {
    for (const c of cases) {
      const run = await startDemoServer({ port: 0, correctionsDir, candidateLabelsFile: c.path });
      try {
        const res = await fetch(`${run.url}api/corrections/synthetic-sample-1.md`, {
          method: 'PUT',
          headers: { 'content-type': 'application/json' },
          body: payload,
        });
        assert.equal(res.status, 500, `expected 500 for ${c.path}`);
        const text = await res.text();
        assert.ok(!text.includes(c.secret), `response leaked secret for ${c.path}`);
      } finally {
        await run.close();
      }
    }
    // Symlink target was never modified
    assert.equal(await readFile(secretTarget, 'utf8'), 'CANDIDATE_SYMLINK_SECRET_DO_NOT_LEAK\n');
  } finally {
    await rm(tmp, { recursive: true, force: true });
  }
});

test('Python<->Node round-trip: PUT /api/corrections -> CandidateLabelStore + resolve_labels outranks slow_layer and ingest_demo_corrections deduplicates', async () => {
  const tmp = await mkdtemp(join(tmpdir(), 'ew-in05-py-rt-'));
  const correctionsDir = join(tmp, 'corrections');
  const candidateLabelsFile = join(tmp, 'candidate-labels.jsonl');
  const run = await startDemoServer({ port: 0, correctionsDir, candidateLabelsFile });
  try {
    const res = await fetch(`${run.url}api/corrections/synthetic-sample-1.md`, {
      method: 'PUT',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify([
        { block: 0, label: 'finding', previous: 'context', source: 'expert', timestamp: 100 },
      ]),
    });
    assert.equal(res.status, 200);
    const body = await res.json();
    assert.equal(body.candidate_labels_appended, 1);

    const pyCode = [
      'import json, sys',
      'from analysis.label_store import CandidateLabelStore, ingest_demo_corrections',
      'from analysis.label_precedence import resolve_labels',
      'corrections_dir, labels_path = sys.argv[1], sys.argv[2]',
      'store = CandidateLabelStore(labels_path)',
      'records = list(store.iter_candidates())',
      'assert len(records) == 1, f"expected 1 record, got {records}"',
      'assert records[0] == {"node_id": "synthetic-sample-1#block-0", "label": "finding", "source": "expert", "timestamp": 100}',
      '# Append a conflicting slow_layer label with a newer timestamp; expert must still win',
      'store.append("synthetic-sample-1#block-0", "context", "slow-v1", 9999)',
      'winners = resolve_labels(store.iter_candidates())',
      'winner = winners["synthetic-sample-1#block-0"]',
      'assert winner["source"] == "expert" and winner["label"] == "finding", f"unexpected winner: {winner}"',
      '# ingest_demo_corrections must see the correction as already present (idempotent)',
      'stats = ingest_demo_corrections(corrections_dir, store)',
      'assert stats == {"files_read": 1, "ingested": 0, "skipped_existing": 1}, f"unexpected stats: {stats}"',
      'print(json.dumps({"winner": winner, "stats": stats}), end="")',
    ].join('\n');

    const pyRes = spawnSync(PYTHON_BIN, ['-c', pyCode, correctionsDir, candidateLabelsFile], {
      cwd: REPO_DIR,
      encoding: 'utf8',
      timeout: 20_000,
    });
    assert.equal(pyRes.status, 0, `Python round-trip failed (${PYTHON_BIN}): ${pyRes.stderr}`);
    const out = JSON.parse(pyRes.stdout);
    assert.equal(out.winner.source, 'expert');
    assert.equal(out.winner.label, 'finding');
    assert.deepEqual(out.stats, { files_read: 1, ingested: 0, skipped_existing: 1 });
  } finally {
    await run.close();
    await rm(tmp, { recursive: true, force: true });
  }
});
