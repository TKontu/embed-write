// RD-03: Per-document redundancy pair suppression (SuppressionStore JSONL wiring)
// Covers pure helpers, GET/POST /api/suppressions, fail-closed malformed JSONL,
// real Python analysis.redundancy_suppression.SuppressionStore round-trip,
// jsdom UI click flow with 0 ProseMirror doc steps, reload persistence,
// per-document isolation, and D-197/I8 non-directive vocabulary checks.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { createServer as createHttpServer } from 'node:http';
import { mkdir, mkdtemp, readFile, rm, stat, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { join, resolve } from 'node:path';
import { JSDOM } from 'jsdom';
import { sidecarPath } from 'docmodel';
import { setupDom } from './dom.js';
import { createDemoServer, startServer } from '../demo/server.js';
import {
  buildPairedObservations,
  filterSuppressedRedundancy,
  makePairKey,
  normalizeSuppressedEntries,
  renderPairedPanel,
} from '../demo/live-analysis.js';

const REPO_DIR = resolve(fileURLToPath(new URL('../..', import.meta.url)));
const SHARED_VENV_PYTHON = '/work/embed-write/.venv/bin/python';

const FORBIDDEN_I8_RE = /quality|score|coherence|correct/i;
const FORBIDDEN_D197_RE = /(?<![A-Za-z])(?:qualities|coherent|fillers?|fluffy?|cuttable|trims?|trimmed|trimming|keeps?|keeping|cuts?|cutting|deletes?|deleted|deleting|removes?|removed|removing|rewrites?|rewritten|rewriting|throat[_ -]clearing|empty[_ -]metadiscourse|bloat(?:ed)?|verbose|verbosity|wordy|shortens?|shortened|shortening|condenses?|condensed|condensing|eliminates?|eliminated|eliminating|must[_ -]fix|should[_ -](?:cut|trim|delete|remove|rewrite|shorten))(?![A-Za-z])/i;

/**
 * Resolve a Python executable portably across local worktrees and CI runners.
 * Checks PYTHON_BIN env, repo .venv, shared worktree venv, then python3.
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

test('makePairKey produces canonical unordered keys and rejects invalid/self pairs', () => {
  const ab = makePairKey('b-1', 'b-2');
  const ba = makePairKey('b-2', 'b-1');
  assert.ok(ab.length > 0, 'valid pair key must be non-empty');
  assert.equal(ab, ba, 'makePairKey must be order-independent');
  assert.equal(makePairKey('  b-1 ', 'b-2  '), ab, 'makePairKey must trim whitespace');
  assert.notEqual(makePairKey('b-1', 'b-2'), makePairKey('b-1', 'b-3'));
  assert.equal(makePairKey('b-1', 'b-1'), '', 'self-pair must return empty key');
  assert.equal(makePairKey('', 'b-2'), '', 'empty node id must return empty key');
  assert.equal(makePairKey('b-1', '   '), '', 'whitespace-only node id must return empty key');
  assert.equal(makePairKey(null, 'b-2'), '', 'non-string must return empty key');
});

test('filterSuppressedRedundancy drops only suppressed redundancy pairs regardless of order and preserves other signals', () => {
  const redPair1Forward = {
    node_id: 'p-1',
    level: 'paragraph',
    kind: 'redundancy',
    value: {
      other_node_id: 'p-3',
      observation: 'repeated_passage',
      similarity: 0.91,
      self_text: 'Synthetic alpha.',
      other_text: 'Synthetic alpha restated.',
    },
    confidence: 0.91,
    method_ref: 'redundancy/cosine',
    layer: 'provisional',
  };
  const redPair1ReverseV2 = {
    node_id: 'p-3',
    level: 'paragraph',
    kind: 'redundancy',
    value: {
      pair: {
        anchor_a: { node_id: 'p-3', context_text: 'Synthetic alpha restated.' },
        anchor_b: { node_id: 'p-1', context_text: 'Synthetic alpha.' },
      },
      observation: 'repeated_passage',
    },
    confidence: 0.91,
    method_ref: 'redundancy/cosine',
    layer: 'provisional',
  };
  const redPair2 = {
    node_id: 'p-2',
    level: 'paragraph',
    kind: 'redundancy',
    value: {
      paired_node_id: 'p-4',
      observation: 'repeated_passage',
    },
    confidence: 0.87,
    method_ref: 'redundancy/cosine',
    layer: 'provisional',
  };
  const redPair3Meta = {
    node_id: 'p-5',
    level: 'paragraph',
    kind: 'redundancy',
    meta: { peer_node_id: 'p-6' },
    value: { observation: 'repeated_passage' },
    confidence: 0.85,
    method_ref: 'redundancy/cosine',
    layer: 'provisional',
  };
  const nonRedundancyPaired = {
    node_id: 'p-1',
    level: 'paragraph',
    kind: 'cross_section_consistency',
    value: { other_node_id: 'p-3', observation: 'numeric_difference' },
    confidence: 0.8,
    method_ref: 'nli/check',
    layer: 'provisional',
  };
  const moveSignal = {
    node_id: 'p-1',
    level: 'paragraph',
    kind: 'move',
    value: 'finding',
    confidence: 0.88,
    method_ref: 'moves/clf',
    layer: 'provisional',
  };

  const all = [
    redPair1Forward,
    redPair1ReverseV2,
    redPair2,
    redPair3Meta,
    nonRedundancyPaired,
    moveSignal,
  ];

  const suppressedSet = new Set([makePairKey('p-3', 'p-1'), makePairKey('p-6', 'p-5')]);
  const kept = filterSuppressedRedundancy(all, suppressedSet);
  assert.deepEqual(kept, [redPair2, nonRedundancyPaired, moveSignal]);

  // Also works when given raw [[first, second]] pair tuples
  const keptFromTuples = filterSuppressedRedundancy(all, [['p-1', 'p-3'], ['p-5', 'p-6']]);
  assert.deepEqual(keptFromTuples, [redPair2, nonRedundancyPaired, moveSignal]);

  // Empty suppression set keeps everything
  assert.deepEqual(filterSuppressedRedundancy(all, new Set()), all);
});

test('D-219: filterSuppressedRedundancy suppresses sentence-suffixed <blockId>::s<idx> signals matching parent-block suppressions', () => {
  const redSentenceV2 = {
    node_id: 'p-1::s0',
    level: 'sentence',
    kind: 'redundancy',
    value: {
      pair: {
        anchor_a: { node_id: 'p-1::s0', sentence_text: 'Synthetic alpha.' },
        anchor_b: { node_id: 'p-3::s2', sentence_text: 'Synthetic alpha restated.' },
      },
      observation: 'repeated_passage',
    },
    confidence: 0.92,
    method_ref: 'redundancy/cosine',
    layer: 'provisional',
  };
  const redSentenceLegacy = {
    node_id: 'p-3::s1',
    level: 'sentence',
    kind: 'redundancy',
    value: {
      other_node_id: 'p-1::s0',
      observation: 'repeated_passage',
    },
    confidence: 0.9,
    method_ref: 'redundancy/cosine',
    layer: 'provisional',
  };
  const redSentenceMeta = {
    node_id: 'p-5::s0',
    level: 'sentence',
    kind: 'redundancy',
    meta: { peer_node_id: 'p-6::s1' },
    value: { observation: 'repeated_passage' },
    confidence: 0.88,
    method_ref: 'redundancy/cosine',
    layer: 'provisional',
  };
  const redSentenceUnsuppressed = {
    node_id: 'p-2::s0',
    level: 'sentence',
    kind: 'redundancy',
    value: {
      pair: {
        anchor_a: { node_id: 'p-2::s0', sentence_text: 'Other sentence.' },
        anchor_b: { node_id: 'p-4::s1', sentence_text: 'Other sentence repeated.' },
      },
      observation: 'repeated_passage',
    },
    confidence: 0.86,
    method_ref: 'redundancy/cosine',
    layer: 'provisional',
  };
  const moveSentence = {
    node_id: 'p-1::s0',
    level: 'sentence',
    kind: 'move',
    value: 'finding',
    confidence: 0.85,
    method_ref: 'moves/clf',
    layer: 'provisional',
  };

  const all = [
    redSentenceV2,
    redSentenceLegacy,
    redSentenceMeta,
    redSentenceUnsuppressed,
    moveSentence,
  ];
  const suppressedParentPairs = new Set([makePairKey('p-1', 'p-3'), makePairKey('p-5', 'p-6')]);
  const kept = filterSuppressedRedundancy(all, suppressedParentPairs);
  assert.deepEqual(kept, [redSentenceUnsuppressed, moveSentence]);
});

test('renderPairedPanel renders "Mark intentional" button only for redundancy pairs when onSuppressPair is provided, D-197/I8 clean', () => {
  const dom = new JSDOM('<!doctype html><html><body><div id="mount" hidden></div></body></html>');
  const { document } = dom.window;
  const mount = document.getElementById('mount');

  const pairs = buildPairedObservations([
    {
      node_id: 'p-1',
      level: 'paragraph',
      kind: 'redundancy',
      value: {
        other_node_id: 'p-2',
        observation: 'repeated_passage',
        similarity: 0.92,
        self_text: 'Synthetic statement A.',
        other_text: 'Synthetic statement B.',
      },
      confidence: 0.92,
      method_ref: 'redundancy/cosine',
      layer: 'provisional',
    },
    {
      node_id: 'p-1',
      level: 'paragraph',
      kind: 'cross_section_consistency',
      value: {
        other_node_id: 'p-3',
        observation: 'numeric_difference',
        self_text: 'Count was 12.',
        other_text: 'Count was 15.',
      },
      confidence: 0.81,
      method_ref: 'nli/check',
      layer: 'provisional',
    },
  ]);

  /** @type {Array<{ first: string, second: string }>} */
  const suppressedCalls = [];
  renderPairedPanel(mount, pairs, {
    document,
    onSuppressPair: (pair) => suppressedCalls.push(pair),
  });

  assert.equal(mount.hidden, false);
  const buttons = [...mount.querySelectorAll('button[data-suppress-pair]')];
  assert.equal(buttons.length, 1, 'only redundancy pair should render a suppress button');
  assert.equal(buttons[0].getAttribute('type'), 'button');
  assert.equal(buttons[0].textContent.trim(), 'Mark intentional');
  assert.ok(!FORBIDDEN_I8_RE.test(buttons[0].textContent), 'button text must be I8 clean');
  assert.ok(!FORBIDDEN_D197_RE.test(buttons[0].textContent), 'button text must be D-197 clean');

  buttons[0].click();
  assert.deepEqual(suppressedCalls, [{ first: 'p-1', second: 'p-2' }]);

  // Without onSuppressPair callback, no button is rendered
  renderPairedPanel(mount, pairs, { document });
  assert.equal(mount.querySelectorAll('button[data-suppress-pair]').length, 0);
});

test('/api/suppressions returns 404 when disabled (default demo mode unchanged) and supports resultsDir default vs explicit disable', async () => {
  const defaultRun = await startServer({ port: 0 });
  try {
    const getRes = await fetch(`${defaultRun.url}api/suppressions?doc=sample.md`);
    assert.equal(getRes.status, 404);
    const postRes = await fetch(`${defaultRun.url}api/suppressions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ document: 'sample.md', first: 'p-1', second: 'p-2' }),
    });
    assert.equal(postRes.status, 404);
    const delRes = await fetch(`${defaultRun.url}api/suppressions`, {
      method: 'DELETE',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ document: 'sample.md', first: 'p-1', second: 'p-2' }),
    });
    assert.equal(delRes.status, 404);
  } finally {
    await defaultRun.close();
  }

  const dir = await mkdtemp(join(tmpdir(), 'ew-sup-default-'));
  try {
    // resultsDir provided -> defaults to <resultsDir>/suppressions.jsonl
    const resDirRun = await createDemoServer({ port: 0, resultsDir: dir });
    try {
      const getRes = await fetch(`${resDirRun.url}api/suppressions?doc=sample.md`);
      assert.equal(getRes.status, 200);
      assert.deepEqual(await getRes.json(), { document: 'sample.md', pairs: [] });
    } finally {
      await resDirRun.close();
    }

    // resultsDir provided but suppressionStorePath explicitly disabled -> 404
    const disabledRun = await createDemoServer({ port: 0, resultsDir: dir, suppressionStorePath: null });
    try {
      const getRes = await fetch(`${disabledRun.url}api/suppressions?doc=sample.md`);
      assert.equal(getRes.status, 404);
    } finally {
      await disabledRun.close();
    }
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('GET/POST /api/suppressions validates input, isolates documents, fails closed on malformed JSONL, and round-trips with Python SuppressionStore', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'ew-sup-api-'));
  const storePath = join(dir, 'nested', 'suppressions.jsonl');

  const run = await createDemoServer({ port: 0, suppressionStorePath: storePath });
  try {
    // Method validation
    const putRes = await fetch(`${run.url}api/suppressions?doc=doc-a.md`, { method: 'PUT' });
    assert.equal(putRes.status, 405);

    // Invalid doc keys on GET
    for (const badDoc of ['', '  ', '../evil.md', 'a/b.md', 'a\\b.md', 'bad\x00.md']) {
      const res = await fetch(`${run.url}api/suppressions?doc=${encodeURIComponent(badDoc)}`);
      assert.equal(res.status, 400, `expected 400 for GET doc=${JSON.stringify(badDoc)}`);
    }
    assert.equal((await fetch(`${run.url}api/suppressions`)).status, 400);

    // Missing file returns empty pairs
    const emptyRes = await fetch(`${run.url}api/suppressions?doc=doc-a.md`);
    assert.equal(emptyRes.status, 200);
    assert.deepEqual(await emptyRes.json(), { document: 'doc-a.md', pairs: [] });

    // POST validation errors
    const invalidBodies = [
      '{not json',
      JSON.stringify([]),
      JSON.stringify({ document: '../bad.md', first: 'p-1', second: 'p-2' }),
      JSON.stringify({ document: 'doc-a.md', first: '', second: 'p-2' }),
      JSON.stringify({ document: 'doc-a.md', first: 'p-1', second: '' }),
      JSON.stringify({ document: 'doc-a.md', first: 'p-1', second: 'p-1' }),
      JSON.stringify({ document: 'doc-a.md', first: 123, second: 'p-2' }),
    ];
    for (const body of invalidBodies) {
      const res = await fetch(`${run.url}api/suppressions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body,
      });
      assert.equal(res.status, 400, `expected 400 for body=${body}`);
    }

    // Valid POSTs for doc-a and doc-b (including reverse-order duplicate)
    const post1 = await fetch(`${run.url}api/suppressions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ document: 'doc-a.md', first: 'p-3', second: 'p-1' }),
    });
    assert.equal(post1.status, 201);
    assert.deepEqual(await post1.json(), {
      ok: true,
      document: 'doc-a.md',
      first: 'p-3',
      second: 'p-1',
      count: 1,
    });

    // File permissions 0o600
    const st = await stat(storePath);
    assert.equal(st.mode & 0o777, 0o600, 'suppressions.jsonl must be 0o600');

    // Duplicate in reversed order stays deduplicated (count: 1)
    const postDup = await fetch(`${run.url}api/suppressions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ document: 'doc-a.md', first: 'p-1', second: 'p-3' }),
    });
    assert.equal(postDup.status, 201);
    assert.equal((await postDup.json()).count, 1);

    // Second distinct pair for doc-a
    const post2 = await fetch(`${run.url}api/suppressions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ document: 'doc-a.md', first: 'p-2', second: 'p-4' }),
    });
    assert.equal(post2.status, 201);
    assert.equal((await post2.json()).count, 2);

    // Separate pair for doc-b (per-document isolation)
    const postB = await fetch(`${run.url}api/suppressions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ document: 'doc-b.md', first: 'p-9', second: 'p-8' }),
    });
    assert.equal(postB.status, 201);
    assert.equal((await postB.json()).count, 1);

    // GET doc-a: deduplicated & deterministically sorted
    const getA = await fetch(`${run.url}api/suppressions?doc=doc-a.md`);
    assert.equal(getA.status, 200);
    assert.deepEqual(await getA.json(), {
      document: 'doc-a.md',
      pairs: [
        ['p-1', 'p-3'],
        ['p-2', 'p-4'],
      ],
    });

    // GET doc-b: isolated from doc-a
    const getB = await fetch(`${run.url}api/suppressions?doc=doc-b.md`);
    assert.equal(getB.status, 200);
    assert.deepEqual(await getB.json(), {
      document: 'doc-b.md',
      pairs: [['p-8', 'p-9']],
    });

    // GET doc-c: empty
    const getC = await fetch(`${run.url}api/suppressions?doc=doc-c.md`);
    assert.equal(getC.status, 200);
    assert.deepEqual(await getC.json(), { document: 'doc-c.md', pairs: [] });

    // Real Python analysis.redundancy_suppression.SuppressionStore.suppressed() round-trip
    const pyCode = [
      'import json, sys',
      'from analysis.redundancy_suppression import SuppressionStore',
      'store = SuppressionStore(sys.argv[1])',
      'out = {}',
      'for doc in ("doc-a.md", "doc-b.md", "doc-c.md"):',
      '    pairs = sorted(sorted(list(p)) for p in store.suppressed(doc))',
      '    out[doc] = pairs',
      'print(json.dumps(out), end="")',
    ].join('\n');
    const pyRes = spawnSync(PYTHON_BIN, ['-c', pyCode, storePath], {
      cwd: REPO_DIR,
      encoding: 'utf8',
      timeout: 20_000,
    });
    assert.equal(
      pyRes.status,
      0,
      `Python SuppressionStore.suppressed() failed (${PYTHON_BIN}): ${pyRes.stderr}`,
    );
    assert.deepEqual(JSON.parse(pyRes.stdout), {
      'doc-a.md': [
        ['p-1', 'p-3'],
        ['p-2', 'p-4'],
      ],
      'doc-b.md': [['p-8', 'p-9']],
      'doc-c.md': [],
    });

    // Fail-closed on truncated JSONL line (no trailing newline) -> 500 naming line number
    const rawValid = await readFile(storePath, 'utf8');
    await writeFile(storePath, rawValid + '{"document":"doc-a.md","first":"p-7","second":"p-8"}', 'utf8');
    const truncRes = await fetch(`${run.url}api/suppressions?doc=doc-a.md`);
    assert.equal(truncRes.status, 500);
    const truncText = await truncRes.text();
    assert.match(truncText, /line 5/i, `expected line 5 in error, got: ${truncText}`);

    // Fail-closed on malformed JSON line -> 500 naming line number without leaking secrets
    await writeFile(storePath, rawValid + 'MALFORMED_SECRET_LINE_CONTENT\n', 'utf8');
    const badRes = await fetch(`${run.url}api/suppressions?doc=doc-a.md`);
    assert.equal(badRes.status, 500);
    const badText = await badRes.text();
    assert.match(badText, /line 5/i, `expected line 5 in error, got: ${badText}`);
    assert.ok(!badText.includes('MALFORMED_SECRET_LINE_CONTENT'));

    // Fail-closed on invalid action value -> 500 naming line number without leaking secrets
    await writeFile(
      storePath,
      rawValid + JSON.stringify({ document: 'doc-a.md', first: 'p-1', second: 'p-3', action: 'SECRET_BAD_ACTION' }) + '\n',
      'utf8',
    );
    const badActionRes = await fetch(`${run.url}api/suppressions?doc=doc-a.md`);
    assert.equal(badActionRes.status, 500);
    const badActionText = await badActionRes.text();
    assert.match(badActionText, /line 5/i, `expected line 5 in error, got: ${badActionText}`);
    assert.ok(!badActionText.includes('SECRET_BAD_ACTION'));
  } finally {
    await run.close();
  }

  // Symlink store refusal (GET, POST, DELETE)
  const secretTarget = join(dir, 'secret.txt');
  const linkStore = join(dir, 'suppressions-link.jsonl');
  await writeFile(secretTarget, 'SYMLINK_SECRET_MARKER\n', 'utf8');
  await symlink(secretTarget, linkStore);
  const linkRun = await createDemoServer({ port: 0, suppressionStorePath: linkStore });
  try {
    const res = await fetch(`${linkRun.url}api/suppressions?doc=doc-a.md`);
    assert.equal(res.status, 500);
    assert.ok(!(await res.text()).includes('SYMLINK_SECRET_MARKER'));
    const delLinkRes = await fetch(`${linkRun.url}api/suppressions`, {
      method: 'DELETE',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ document: 'doc-a.md', first: 'p-1', second: 'p-2' }),
    });
    assert.equal(delLinkRes.status, 500);
    assert.ok(!(await delLinkRes.text()).includes('SYMLINK_SECRET_MARKER'));
    assert.equal(await readFile(secretTarget, 'utf8'), 'SYMLINK_SECRET_MARKER\n');
  } finally {
    await linkRun.close();
    await rm(dir, { recursive: true, force: true });
  }
});

test('DELETE /api/suppressions unmarks pairs, validates input, isolates documents, and round-trips bidirectionally with Python SuppressionStore', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'ew-sup-unmark-'));
  const storePath = join(dir, 'suppressions.jsonl');
  const run = await createDemoServer({ port: 0, suppressionStorePath: storePath });
  try {
    // Invalid DELETE payloads -> 400 and no file created
    const invalidBodies = [
      '{not json',
      JSON.stringify([]),
      JSON.stringify({ document: '../bad.md', first: 'p-1', second: 'p-2' }),
      JSON.stringify({ document: 'doc-a.md', first: '', second: 'p-2' }),
      JSON.stringify({ document: 'doc-a.md', first: 'p-1', second: '' }),
      JSON.stringify({ document: 'doc-a.md', first: 'p-1', second: 'p-1' }),
      JSON.stringify({ document: 'doc-a.md', first: 123, second: 'p-2' }),
    ];
    for (const body of invalidBodies) {
      const res = await fetch(`${run.url}api/suppressions`, {
        method: 'DELETE',
        headers: { 'content-type': 'application/json' },
        body,
      });
      assert.equal(res.status, 400, `expected 400 for DELETE body=${body}`);
    }
    assert.equal(existsSync(storePath), false, 'invalid DELETE must not create store file');

    // POST -> GET -> DELETE (reversed order) -> GET -> POST round-trip
    await fetch(`${run.url}api/suppressions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ document: 'doc-a.md', first: 'p-1', second: 'p-3' }),
    });
    await fetch(`${run.url}api/suppressions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ document: 'doc-a.md', first: 'p-2', second: 'p-4' }),
    });
    await fetch(`${run.url}api/suppressions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ document: 'doc-b.md', first: 'p-1', second: 'p-3' }),
    });

    const del1 = await fetch(`${run.url}api/suppressions`, {
      method: 'DELETE',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ document: 'doc-a.md', first: 'p-3', second: 'p-1' }),
    });
    assert.equal(del1.status, 200);
    const del1Json = await del1.json();
    assert.deepEqual(del1Json, {
      ok: true,
      document: 'doc-a.md',
      first: 'p-3',
      second: 'p-1',
      action: 'unmark',
    });
    assert.ok(!FORBIDDEN_I8_RE.test(JSON.stringify(del1Json)));
    assert.ok(!FORBIDDEN_D197_RE.test(JSON.stringify(del1Json)));

    const st = await stat(storePath);
    assert.equal(st.mode & 0o777, 0o600, 'suppressions.jsonl must remain 0o600 after DELETE');

    // doc-a has only [p-2, p-4]; doc-b is unaffected
    assert.deepEqual(await (await fetch(`${run.url}api/suppressions?doc=doc-a.md`)).json(), {
      document: 'doc-a.md',
      pairs: [['p-2', 'p-4']],
    });
    assert.deepEqual(await (await fetch(`${run.url}api/suppressions?doc=doc-b.md`)).json(), {
      document: 'doc-b.md',
      pairs: [['p-1', 'p-3']],
    });

    // Re-POST restores [p-1, p-3] in doc-a, then DELETE [p-2, p-4]
    const repost = await fetch(`${run.url}api/suppressions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ document: 'doc-a.md', first: 'p-1', second: 'p-3' }),
    });
    assert.equal(repost.status, 201);
    assert.deepEqual(await (await fetch(`${run.url}api/suppressions?doc=doc-a.md`)).json(), {
      document: 'doc-a.md',
      pairs: [
        ['p-1', 'p-3'],
        ['p-2', 'p-4'],
      ],
    });

    const del2 = await fetch(`${run.url}api/suppressions`, {
      method: 'DELETE',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ document: 'doc-a.md', first: 'p-4', second: 'p-2' }),
    });
    assert.equal(del2.status, 200);

    // Direction 1: Node POST + DELETE read by Python SuppressionStore.suppressed()
    const pyReadCode = [
      'import json, sys',
      'from analysis.redundancy_suppression import SuppressionStore',
      'store = SuppressionStore(sys.argv[1])',
      'out = {d: sorted(sorted(list(p)) for p in store.suppressed(d)) for d in ("doc-a.md", "doc-b.md")}',
      'print(json.dumps(out), end="")',
    ].join('\n');
    const pyReadRes = spawnSync(PYTHON_BIN, ['-c', pyReadCode, storePath], {
      cwd: REPO_DIR,
      encoding: 'utf8',
      timeout: 20_000,
    });
    assert.equal(pyReadRes.status, 0, `Python SuppressionStore.suppressed() failed: ${pyReadRes.stderr}`);
    assert.deepEqual(JSON.parse(pyReadRes.stdout), {
      'doc-a.md': [['p-1', 'p-3']],
      'doc-b.md': [['p-1', 'p-3']],
    });

    // Direction 2: Python SuppressionStore.mark() + unmark() read by Node GET /api/suppressions
    const pyWriteCode = [
      'import sys',
      'from analysis.redundancy_suppression import SuppressionStore',
      'store = SuppressionStore(sys.argv[1])',
      'store.mark("doc-a.md", "p-5", "p-6")',
      'store.unmark("doc-a.md", "p-3", "p-1")',
      'store.unmark("doc-b.md", "p-1", "p-3")',
      'store.mark("doc-b.md", "p-7", "p-8")',
    ].join('\n');
    const pyWriteRes = spawnSync(PYTHON_BIN, ['-c', pyWriteCode, storePath], {
      cwd: REPO_DIR,
      encoding: 'utf8',
      timeout: 20_000,
    });
    assert.equal(pyWriteRes.status, 0, `Python SuppressionStore.mark/unmark() failed: ${pyWriteRes.stderr}`);

    assert.deepEqual(await (await fetch(`${run.url}api/suppressions?doc=doc-a.md`)).json(), {
      document: 'doc-a.md',
      pairs: [['p-5', 'p-6']],
    });
    assert.deepEqual(await (await fetch(`${run.url}api/suppressions?doc=doc-b.md`)).json(), {
      document: 'doc-b.md',
      pairs: [['p-7', 'p-8']],
    });
  } finally {
    await run.close();
    await rm(dir, { recursive: true, force: true });
  }
});

test('jsdom UI click flow: Mark intentional hides pair with 0 ProseMirror doc steps, persists on reload, and isolates documents', async () => {
  const html = await readFile(join(REPO_DIR, 'editor', 'demo', 'index.html'), 'utf8');
  const bodyHtml = /<body>([\s\S]*)<\/body>/.exec(html)[1].replace(/<script[\s\S]*?<\/script>/g, '');
  const genreJson = JSON.parse(await readFile(join(REPO_DIR, 'examples', 'demo', 'genre.json'), 'utf8'));

  /** @type {Map<string, Array<[string, string]>>} */
  const persistedByDoc = new Map();
  /** @type {Map<string, string>} */
  const sidecarByDoc = new Map();

  const docs = {
    'doc-a.md': '# Section One\n\nSynthetic paragraph alpha one.\n\n# Section Two\n\nSynthetic paragraph alpha two.\n',
    'doc-b.md': '# Section One\n\nSynthetic paragraph beta one.\n\n# Section Two\n\nSynthetic paragraph beta two.\n',
  };

  async function mountApp(caseTag) {
    setupDom();
    document.head.innerHTML = '<style id="legend-css"></style>';
    document.body.innerHTML = bodyHtml;
    const prevFetch = globalThis.fetch;

    /** @type {Array<{ url: string, method: string, body?: any }>} */
    const calls = [];
    globalThis.fetch = async (url, init = {}) => {
      const u = String(url);
      const method = (init.method ?? 'GET').toUpperCase();
      const parsedBody = typeof init.body === 'string' ? JSON.parse(init.body) : undefined;
      calls.push({ url: u, method, body: parsedBody });

      const jsonRes = (body, status = 200) =>
        new Response(JSON.stringify(body), {
          status,
          headers: { 'content-type': 'application/json' },
        });

      if (u === '/api/legend') return jsonRes({ provisional: true });
      if (u === '/api/genre') return jsonRes(genreJson);
      if (u === '/api/samples') return jsonRes({ samples: ['doc-a.md', 'doc-b.md'] });
      if (u === '/api/analysis/status') return jsonRes({ enabled: true, url: 'http://127.0.0.1:9999' });
      if (u === '/api/analysis/debug') return jsonRes({ caches: [], latency: [], disagreement: [], gates: {} });
      if (u === '/api/settings') return jsonRes({ enabled: false }, 503);
      if (u.startsWith('/api/genre-selection')) return jsonRes({ enabled: false }, 503);
      if (u.startsWith('/api/sample/')) {
        const name = decodeURIComponent(u.slice('/api/sample/'.length));
        return new Response(docs[name] ?? '', { status: docs[name] ? 200 : 404 });
      }
      if (u.startsWith('/api/sidecar/')) {
        const name = decodeURIComponent(u.slice('/api/sidecar/'.length));
        const sc = sidecarByDoc.get(name);
        return sc ? new Response(sc, { status: 200, headers: { 'content-type': 'application/json' } }) : new Response('', { status: 204 });
      }
      if (u.startsWith('/api/moves/')) return jsonRes([]);
      if (u.startsWith('/api/support/')) return new Response('', { status: 404 });
      if (u.startsWith('/api/register/')) return new Response('', { status: 404 });
      if (u.startsWith('/api/corrections/')) return jsonRes([]);
      if (u.startsWith('/api/sections/')) return new Response('', { status: 404 });
      if (u.startsWith('/api/placement/')) return new Response('', { status: 404 });
      if (u.startsWith('/api/suppressions')) {
        const parsedUrl = new URL(u, 'http://127.0.0.1');
        if (method === 'GET') {
          const docKey = parsedUrl.searchParams.get('doc') ?? '';
          return jsonRes({ document: docKey, pairs: persistedByDoc.get(docKey) ?? [] });
        }
        if (method === 'POST') {
          const { document: docKey, first, second } = parsedBody;
          const list = persistedByDoc.get(docKey) ?? [];
          const canon = first < second ? [first, second] : [second, first];
          if (!list.some(([a, b]) => a === canon[0] && b === canon[1])) list.push(canon);
          persistedByDoc.set(docKey, list);
          return jsonRes({ ok: true, document: docKey, first, second, count: list.length }, 201);
        }
        if (method === 'DELETE') {
          const docKey = parsedBody?.document ?? parsedUrl.searchParams.get('doc') ?? '';
          const { first, second } = parsedBody ?? {};
          const canon = first < second ? [first, second] : [second, first];
          const list = (persistedByDoc.get(docKey) ?? []).filter(([a, b]) => !(a === canon[0] && b === canon[1]));
          persistedByDoc.set(docKey, list);
          return jsonRes({ ok: true, document: docKey, first, second, action: 'unmark' }, 200);
        }
      }
      if (u === '/api/analysis/batch' && method === 'POST') {
        const items = parsedBody;
        const paras = items.filter((it) => it.text.startsWith('Synthetic paragraph'));
        if (paras.length >= 2) {
          const [p1, p2] = paras;
          return jsonRes({
            results: [
              {
                id: p1.node_id,
                signals: [
                  {
                    node_id: p1.node_id,
                    level: 'paragraph',
                    kind: 'redundancy',
                    value: {
                      other_node_id: p2.node_id,
                      observation: 'repeated_passage',
                      similarity: 0.93,
                      self_text: p1.text,
                      other_text: p2.text,
                    },
                    confidence: 0.93,
                    method_ref: 'redundancy/cosine',
                    layer: 'provisional',
                  },
                ],
              },
            ],
          });
        }
        return jsonRes({ results: [] });
      }
      return new Response('not found', { status: 404 });
    };

    const { demoState } = await import(`../demo/app.js?case=${caseTag}`);
    for (let i = 0; i < 300 && !demoState.editor; i += 1) {
      await new Promise((r) => setTimeout(r, 10));
    }
    assert.ok(demoState.editor, 'demoState.editor must initialize');
    // Allow live analysis + suppression fetch promises to settle
    for (let i = 0; i < 50; i += 1) {
      await new Promise((r) => setTimeout(r, 10));
      if (calls.some((c) => c.url === '/api/analysis/batch')) break;
    }
    await new Promise((r) => setTimeout(r, 80));

    return {
      doc: document,
      demoState,
      calls,
      async cleanup() {
        await demoState.editor?.destroy();
        globalThis.fetch = prevFetch;
      },
    };
  }

  // Pass 1: Initial load of doc-a.md shows 1 redundancy pair; click "Mark intentional"
  const run1 = await mountApp('rd03-pass1');
  try {
    const doc = run1.doc;
    const pairedPanel = doc.getElementById('paired-signals-panel');
    const statusEl = doc.getElementById('suppressed-pairs-status');
    assert.ok(pairedPanel && !pairedPanel.hidden, 'paired panel must be visible initially');
    assert.ok(statusEl && statusEl.hidden, 'suppressed status counter must be hidden when 0');

    const suppressBtn = pairedPanel.querySelector('button[data-suppress-pair]');
    assert.ok(suppressBtn, 'Mark intentional button must be rendered');
    assert.equal(suppressBtn.textContent.trim(), 'Mark intentional');

    // Track ProseMirror document steps during suppression click
    let docSteps = 0;
    const origDispatch = run1.demoState.editor.view.dispatch.bind(run1.demoState.editor.view);
    const beforeMd = run1.demoState.editor.getMarkdown();
    run1.demoState.editor.view.dispatch = (tr) => {
      docSteps += tr.steps.length;
      return origDispatch(tr);
    };

    suppressBtn.click();
    await new Promise((r) => setTimeout(r, 60));

    assert.equal(docSteps, 0, 'marking intentional must produce 0 ProseMirror doc steps');
    assert.equal(run1.demoState.editor.getMarkdown(), beforeMd, 'document text must not change');
    assert.equal(pairedPanel.hidden, false, 'paired panel must stay visible for collapsed Marked intentional details');
    assert.equal(pairedPanel.querySelectorAll('.paired-signal-card').length, 0, 'active redundancy card must hide immediately');
    const supDetails = pairedPanel.querySelector('details.paired-suppressed-details');
    assert.ok(supDetails, 'collapsed Marked intentional <details> must appear even when 0 active pairs remain');
    assert.equal(supDetails.open, false, 'Marked intentional <details> must start collapsed');
    assert.equal(supDetails.querySelector('summary')?.textContent, 'Marked intentional (1)');
    assert.equal(run1.demoState.suppressedPairs.length, 1, 'demoState.suppressedPairs must expose 1 suppressed pair');
    assert.equal(statusEl.hidden, false, 'suppressed counter must appear after suppression');
    assert.match(statusEl.textContent, /1 intentional pair hidden for this document/i);
    assert.ok(!FORBIDDEN_I8_RE.test(statusEl.textContent));
    assert.ok(!FORBIDDEN_D197_RE.test(statusEl.textContent));

    const postCall = run1.calls.find((c) => c.url === '/api/suppressions' && c.method === 'POST');
    assert.ok(postCall, 'POST /api/suppressions must have been called');
    assert.equal(postCall.body.document, 'doc-a.md');

    // Persist doc-a's block-id sidecar so reload restores stable block IDs (AP-07).
    const docASnap = run1.demoState.editor.snapshot();
    if (docASnap.sidecar) sidecarByDoc.set('doc-a.md', docASnap.sidecar);

    // Switch to doc-b.md: doc-a suppression must NOT hide doc-b's pair!
    const samplesSelect = doc.getElementById('samples');
    samplesSelect.value = 'doc-b.md';
    samplesSelect.dispatchEvent(new window.Event('change'));
    for (let i = 0; i < 100 && run1.demoState.sample !== 'doc-b.md'; i += 1) {
      await new Promise((r) => setTimeout(r, 10));
    }
    await new Promise((r) => setTimeout(r, 80));

    assert.equal(run1.demoState.sample, 'doc-b.md');
    assert.equal(pairedPanel.hidden, false, 'doc-b must still show its redundancy pair');
    assert.equal(pairedPanel.querySelectorAll('.paired-signal-card').length, 1);
    assert.equal(statusEl.hidden, true, 'doc-b suppressed counter must be hidden (0)');
  } finally {
    await run1.cleanup();
  }

  // Pass 2: Simulate reload of doc-a.md -> suppressed pair stays hidden!
  const run2 = await mountApp('rd03-pass2');
  try {
    const doc = run2.doc;
    if (run2.demoState.sample !== 'doc-a.md') {
      const samplesSelect = doc.getElementById('samples');
      samplesSelect.value = 'doc-a.md';
      samplesSelect.dispatchEvent(new window.Event('change'));
      for (let i = 0; i < 100 && run2.demoState.sample !== 'doc-a.md'; i += 1) {
        await new Promise((r) => setTimeout(r, 10));
      }
      await new Promise((r) => setTimeout(r, 80));
    }
    const pairedPanel = doc.getElementById('paired-signals-panel');
    const statusEl = doc.getElementById('suppressed-pairs-status');
    assert.equal(pairedPanel.hidden, false, 'paired panel must remain visible after reload with suppressed details');
    assert.equal(pairedPanel.querySelectorAll('.paired-signal-card').length, 0, 'doc-a active pair must remain hidden after reload');
    const supDetails = pairedPanel.querySelector('details.paired-suppressed-details');
    assert.ok(supDetails, 'Marked intentional <details> must persist after reload');
    assert.equal(supDetails.open, false);
    assert.equal(supDetails.querySelector('summary')?.textContent, 'Marked intentional (1)');
    assert.equal(statusEl.hidden, false, 'suppressed counter must show after reload');
    assert.match(statusEl.textContent, /1 intentional pair hidden for this document/i);

    // Expand details and click "Show again" -> restores active card with 0 ProseMirror doc steps
    let unmarkSteps = 0;
    const origDispatch2 = run2.demoState.editor.view.dispatch.bind(run2.demoState.editor.view);
    const beforeMd2 = run2.demoState.editor.getMarkdown();
    run2.demoState.editor.view.dispatch = (tr) => {
      unmarkSteps += tr.steps.length;
      return origDispatch2(tr);
    };
    supDetails.open = true;
    const showAgainBtn = supDetails.querySelector('button.paired-signal-unsuppress');
    assert.ok(showAgainBtn, 'Show again button must be rendered inside Marked intentional details');
    showAgainBtn.click();
    await new Promise((r) => setTimeout(r, 80));

    assert.equal(unmarkSteps, 0, 'un-marking intentional must produce 0 ProseMirror doc steps');
    assert.equal(run2.demoState.editor.getMarkdown(), beforeMd2, 'document text must not change on un-mark');
    assert.equal(pairedPanel.querySelectorAll('.paired-signal-card').length, 1, 'active pair card must be restored');
    assert.equal(pairedPanel.querySelector('details.paired-suppressed-details'), null, 'Marked intentional details must disappear when 0');
    assert.equal(statusEl.hidden, true, 'suppressed counter must hide when 0');
    assert.deepEqual(run2.demoState.suppressedPairs, [], 'demoState.suppressedPairs must be empty after un-mark');
    const delCall = run2.calls.find((c) => c.url.startsWith('/api/suppressions') && c.method === 'DELETE');
    assert.ok(delCall, 'DELETE /api/suppressions must have been called');
    assert.match(delCall.url, /\/api\/suppressions\?doc=doc-a\.md$/);
    assert.equal(delCall.body.document, 'doc-a.md');
  } finally {
    await run2.cleanup();
  }
});

test('readSuppressionStore uses O_NOFOLLOW handle open and refuses symlinks and directories with HTTP 500 without leaking contents', async () => {
  const serverSrc = await readFile(join(REPO_DIR, 'editor', 'demo', 'server.js'), 'utf8');
  const fnMatch = /async function readSuppressionStore\([\s\S]*?\n\}/.exec(serverSrc);
  assert.ok(fnMatch, 'readSuppressionStore function must exist in editor/demo/server.js');
  const fnBody = fnMatch[0];
  assert.match(fnBody, /O_NOFOLLOW/, 'readSuppressionStore must open with O_NOFOLLOW to eliminate TOCTOU');
  assert.match(fnBody, /openFile\(/, 'readSuppressionStore must open via fs.promises.open');
  assert.match(fnBody, /\.stat\(\)/, 'readSuppressionStore must verify handle.stat().isFile()');
  assert.match(fnBody, /\.createReadStream\(/, 'readSuppressionStore must stream from the opened file handle');
  assert.doesNotMatch(fnBody, /\blstat\(/, 'readSuppressionStore must not rely on racy lstat before open');

  const dir = await mkdtemp(join(tmpdir(), 'ew-sup-nofollow-'));
  try {
    // Symlink refusal
    const secretTarget = join(dir, 'secret-target.txt');
    const linkStore = join(dir, 'suppressions-symlink.jsonl');
    await writeFile(secretTarget, 'PRIVATE_SYMLINK_PAYLOAD_12345\n', 'utf8');
    await symlink(secretTarget, linkStore);
    const linkRun = await createDemoServer({ port: 0, suppressionStorePath: linkStore });
    try {
      const res = await fetch(`${linkRun.url}api/suppressions?doc=doc-a.md`);
      assert.equal(res.status, 500);
      const body = await res.text();
      assert.ok(!body.includes('PRIVATE_SYMLINK_PAYLOAD_12345'), 'must not leak symlink target contents');
    } finally {
      await linkRun.close();
    }

    // Non-regular path (directory) refusal
    const dirStore = join(dir, 'suppressions-as-dir');
    await mkdir(dirStore);
    const dirRun = await createDemoServer({ port: 0, suppressionStorePath: dirStore });
    try {
      const res = await fetch(`${dirRun.url}api/suppressions?doc=doc-a.md`);
      assert.equal(res.status, 500);
      const body = await res.text();
      assert.ok(!body.includes('suppressions-as-dir'), 'must not leak raw path details');
    } finally {
      await dirRun.close();
    }
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('normalizeSuppressedEntries accepts objects, tuples, and canonical keys, deduplicates reversed pairs, and sorts deterministically', () => {
  assert.deepEqual(normalizeSuppressedEntries(null), []);
  assert.deepEqual(normalizeSuppressedEntries(undefined), []);
  assert.deepEqual(normalizeSuppressedEntries('p-1\0p-2'), []);

  const normalized = normalizeSuppressedEntries([
    ['p-3', 'p-1'],
    { first: 'p-1', second: 'p-3', label: 'Section 1 ↔ Section 3' },
    makePairKey('p-4', 'p-2'),
    { first: 'p-2', second: 'p-4', label: 'bad quality score label' }, // I8 banned -> falls back
    ['p-5', 'p-5'], // self-pair -> rejected
    ['', 'p-6'], // empty -> rejected
    'not-a-valid-key',
    null,
  ]);

  assert.deepEqual(normalized, [
    {
      key: makePairKey('p-1', 'p-3'),
      first: 'p-1',
      second: 'p-3',
      label: 'Section 1 ↔ Section 3',
    },
    {
      key: makePairKey('p-2', 'p-4'),
      first: 'p-2',
      second: 'p-4',
      label: 'p-2 ↔ p-4',
    },
  ]);
});

test('renderPairedPanel renders collapsible suppressed pairs section, stays visible when pairs is empty, invokes onUnsuppressPair, is XSS-safe and I3/I6/I8/D-197 clean', async () => {
  const dom = new JSDOM('<!doctype html><html><body><div id="mount" hidden></div></body></html>');
  const { document } = dom.window;
  const mount = document.getElementById('mount');

  const activePairs = buildPairedObservations([
    {
      node_id: 'p-1',
      level: 'paragraph',
      kind: 'redundancy',
      value: {
        other_node_id: 'p-2',
        observation: 'repeated_passage',
        similarity: 0.91,
        self_text: 'Synthetic passage one.',
        other_text: 'Synthetic passage two.',
      },
      confidence: 0.91,
      method_ref: 'redundancy/cosine',
      layer: 'provisional',
    },
  ]);

  // 1. Backward compatibility (I6): when suppressedPairs or onUnsuppressPair is omitted
  renderPairedPanel(mount, [], { document, suppressedPairs: [['p-3', 'p-4']] });
  assert.equal(mount.hidden, true, 'must stay hidden when onUnsuppressPair is omitted');
  assert.equal(mount.children.length, 0);

  renderPairedPanel(mount, [], { document, suppressedPairs: [], onUnsuppressPair: () => {} });
  assert.equal(mount.hidden, true, 'must stay hidden when suppressedPairs is empty and pairs is empty');

  renderPairedPanel(mount, activePairs, { document });
  const baselineHtml = mount.innerHTML;
  renderPairedPanel(mount, activePairs, { document, suppressedPairs: [] });
  assert.equal(mount.innerHTML, baselineHtml, 'empty suppressedPairs must produce byte-for-byte identical DOM');
  renderPairedPanel(mount, activePairs, { document, suppressedPairs: [['p-3', 'p-4']] });
  assert.equal(mount.innerHTML, baselineHtml, 'omitting onUnsuppressPair must produce byte-for-byte identical DOM');

  // 2. Empty active pairs + non-empty suppressedPairs + onUnsuppressPair: mount stays visible, omits "Paired passages (0)"
  /** @type {Array<{ first: string, second: string }>} */
  const unsuppressCalls = [];
  const xssLabel = '<img src=x onerror=alert(1)>';
  renderPairedPanel(mount, [], {
    document,
    suppressedPairs: [
      ['p-9', 'p-7'],
      { first: 'p-7', second: 'p-9', label: xssLabel }, // reversed duplicate with XSS label
      ['p-4', 'p-3'],
    ],
    onUnsuppressPair: (pair) => unsuppressCalls.push(pair),
  });

  assert.equal(mount.hidden, false, 'mount must remain visible so writer can restore last marked pair');
  assert.equal(mount.querySelector('.paired-signals-heading'), null, 'must omit Paired passages (0) heading');
  assert.equal(mount.querySelectorAll('.paired-signal-card').length, 0);

  const details = mount.querySelector('details.paired-suppressed-details');
  assert.ok(details, 'must render <details class="paired-suppressed-details">');
  assert.equal(details.open, false, 'suppressed details must be collapsed by default');

  const summary = details.querySelector('summary.paired-suppressed-summary');
  assert.ok(summary);
  assert.equal(summary.textContent, 'Marked intentional (2)');

  const items = [...details.querySelectorAll('ul.paired-suppressed-list > li.paired-suppressed-item')];
  assert.equal(items.length, 2, 'must deduplicate reversed pairs');

  // Deterministic order: p-3\0p-4 before p-7\0p-9
  const labels = items.map((li) => li.querySelector('span.paired-suppressed-label')?.textContent);
  assert.deepEqual(labels, ['p-3 ↔ p-4', xssLabel]);
  assert.equal(mount.querySelector('img'), null, 'XSS payload must never be parsed as HTML');

  const buttons = items.map((li) => li.querySelector('button.paired-signal-unsuppress'));
  assert.equal(buttons.length, 2);
  for (const btn of buttons) {
    assert.ok(btn);
    assert.equal(btn.getAttribute('type'), 'button');
    assert.equal(btn.textContent, 'Show again');
  }
  assert.equal(buttons[0].dataset.unsuppressPair, makePairKey('p-3', 'p-4'));
  assert.equal(buttons[1].dataset.unsuppressPair, makePairKey('p-7', 'p-9'));

  // Clicking "Show again" calls onUnsuppressPair({ first, second }) and stops propagation
  let parentClicked = false;
  mount.addEventListener('click', () => { parentClicked = true; });
  buttons[1].click();
  assert.deepEqual(unsuppressCalls, [{ first: 'p-7', second: 'p-9' }]);
  assert.equal(parentClicked, false, 'unsuppress click must stop propagation');

  // I3 (zero inline styles) and I8/D-197 (non-directive wording)
  for (const el of mount.querySelectorAll('*')) {
    assert.equal(el.getAttribute('style'), null, `I3: element <${el.tagName.toLowerCase()}> must have no inline style`);
  }
  const cleanText = mount.textContent.replace(xssLabel, '');
  assert.ok(!FORBIDDEN_I8_RE.test(cleanText), `I8 violation in panel text: ${cleanText}`);
  assert.ok(!FORBIDDEN_D197_RE.test(cleanText), `D-197 violation in panel text: ${cleanText}`);

  // 3. Active pairs + suppressed pairs rendered together
  renderPairedPanel(mount, activePairs, {
    document,
    suppressedPairs: [makePairKey('p-3', 'p-4')],
    onUnsuppressPair: (pair) => unsuppressCalls.push(pair),
  });
  assert.equal(mount.hidden, false);
  assert.equal(mount.querySelector('.paired-signals-heading')?.textContent, 'Paired passages (1)');
  assert.equal(mount.querySelectorAll('.paired-signal-card').length, 1);
  assert.equal(mount.querySelector('details.paired-suppressed-details > summary')?.textContent, 'Marked intentional (1)');

  // 4. CSS rules present in editor/demo/demo.css with zero hardcoded colours (I3)
  const css = await readFile(join(REPO_DIR, 'editor', 'demo', 'demo.css'), 'utf8');
  for (const cls of [
    '.paired-suppressed-details',
    '.paired-suppressed-summary',
    '.paired-suppressed-list',
    '.paired-suppressed-item',
    '.paired-suppressed-label',
    '.paired-signal-unsuppress',
  ]) {
    assert.ok(css.includes(cls), `editor/demo/demo.css must style ${cls}`);
  }
});

test('jsdom UI full mark -> reload -> unmark -> reload flow against real demo server + Python SuppressionStore with per-doc isolation', async () => {
  const html = await readFile(join(REPO_DIR, 'editor', 'demo', 'index.html'), 'utf8');
  const bodyHtml = /<body>([\s\S]*)<\/body>/.exec(html)[1].replace(/<script[\s\S]*?<\/script>/g, '');
  const genreText = await readFile(join(REPO_DIR, 'examples', 'demo', 'genre.json'), 'utf8');
  const legendText = await readFile(join(REPO_DIR, 'examples', 'demo', 'legend.json'), 'utf8');

  const dir = await mkdtemp(join(tmpdir(), 'ew-sup-e2e-jsdom-'));
  const samplesDir = join(dir, 'samples');
  const storePath = join(dir, 'suppressions.jsonl');
  await mkdir(samplesDir, { recursive: true });
  await writeFile(join(samplesDir, 'genre.json'), genreText, 'utf8');
  await writeFile(join(samplesDir, 'legend.json'), legendText, 'utf8');
  await writeFile(
    join(samplesDir, 'doc-a.md'),
    '# Section One\n\nSynthetic paragraph alpha one.\n\n# Section Two\n\nSynthetic paragraph alpha two.\n',
    'utf8',
  );
  await writeFile(
    join(samplesDir, 'doc-b.md'),
    '# Section One\n\nSynthetic paragraph beta one.\n\n# Section Two\n\nSynthetic paragraph beta two.\n',
    'utf8',
  );

  // Local loopback mock analysis service emitting one redundancy pair per document
  const analysisServer = createHttpServer((req, res) => {
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      if (req.url === '/v1/debug') {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ caches: [], latency: [], disagreement: [], gates: {} }));
        return;
      }
      if (req.url === '/v1/batch' && req.method === 'POST') {
        const payload = JSON.parse(Buffer.concat(chunks).toString('utf8'));
        const items = Array.isArray(payload) ? payload : (Array.isArray(payload?.items) ? payload.items : []);
        const paras = items.filter((it) => typeof it.text === 'string' && it.text.startsWith('Synthetic paragraph'));
        const results = paras.length >= 2
          ? [{
              id: paras[0].node_id,
              signals: [{
                node_id: paras[0].node_id,
                level: 'paragraph',
                kind: 'redundancy',
                value: {
                  other_node_id: paras[1].node_id,
                  observation: 'repeated_passage',
                  similarity: 0.94,
                  self_text: paras[0].text,
                  other_text: paras[1].text,
                },
                confidence: 0.94,
                method_ref: 'redundancy/cosine',
                layer: 'provisional',
              }],
            }]
          : [];
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ results }));
        return;
      }
      res.writeHead(404);
      res.end('not found');
    });
  });
  await new Promise((r) => analysisServer.listen(0, '127.0.0.1', r));
  const analysisPort = /** @type {import('node:net').AddressInfo} */ (analysisServer.address()).port;

  const demoRun = await createDemoServer({
    port: 0,
    dir: samplesDir,
    suppressionStorePath: storePath,
    analysisUrl: `http://127.0.0.1:${analysisPort}`,
    correctionsDir: join(dir, 'corr'),
    sectionCorrectionsDir: join(dir, 'sec'),
  });

  /** @param {string} docKey */
  function readPythonSuppressed(docKey) {
    const pyCode = [
      'import json, sys',
      'from analysis.redundancy_suppression import SuppressionStore',
      'store = SuppressionStore(sys.argv[1])',
      'pairs = sorted(sorted(list(p)) for p in store.suppressed(sys.argv[2]))',
      'print(json.dumps(pairs), end="")',
    ].join('\n');
    const pyRes = spawnSync(PYTHON_BIN, ['-c', pyCode, storePath, docKey], {
      cwd: REPO_DIR,
      encoding: 'utf8',
      timeout: 20_000,
    });
    assert.equal(pyRes.status, 0, `Python SuppressionStore failed: ${pyRes.stderr}`);
    return JSON.parse(pyRes.stdout);
  }

  /** @param {string} caseTag */
  async function mountAgainstRealServer(caseTag) {
    setupDom();
    document.head.innerHTML = '<style id="legend-css"></style>';
    document.body.innerHTML = bodyHtml;
    const prevFetch = globalThis.fetch;
    /** @type {Array<{ url: string, method: string }>} */
    const seenReqs = [];
    globalThis.fetch = (url, init = {}) => {
      const u = String(url);
      const method = (init.method ?? 'GET').toUpperCase();
      seenReqs.push({ url: u, method });
      const resolved = u.startsWith('http://') || u.startsWith('https://')
        ? u
        : new URL(u, demoRun.url).toString();
      return prevFetch(resolved, init);
    };

    const { demoState } = await import(`../demo/app.js?case=${caseTag}`);
    for (let i = 0; i < 300 && !demoState.editor; i += 1) {
      await new Promise((r) => setTimeout(r, 10));
    }
    assert.ok(demoState.editor, 'demoState.editor must initialize');
    for (let i = 0; i < 100; i += 1) {
      await new Promise((r) => setTimeout(r, 15));
      if (seenReqs.some((r) => r.url === '/api/analysis/batch')) break;
    }
    await new Promise((r) => setTimeout(r, 120));

    return {
      doc: document,
      demoState,
      seenReqs,
      async cleanup() {
        await demoState.editor?.destroy();
        globalThis.fetch = prevFetch;
      },
    };
  }

  try {
    // 1. Mark doc-a pair intentional, save sidecar so reload keeps block IDs, also mark doc-b pair
    const pass1 = await mountAgainstRealServer('rd03-real-1');
    try {
      const panel = pass1.doc.getElementById('paired-signals-panel');
      assert.equal(panel.hidden, false);
      assert.equal(panel.querySelectorAll('.paired-signal-card').length, 1);

      // Persist doc-a sidecar so block IDs stay stable across reloads (AP-07)
      const snapA = pass1.demoState.editor.snapshot();
      if (snapA.sidecar) {
        await writeFile(sidecarPath(join(samplesDir, 'doc-a.md')), snapA.sidecar, 'utf8');
      }

      let steps = 0;
      const origDispatch = pass1.demoState.editor.view.dispatch.bind(pass1.demoState.editor.view);
      pass1.demoState.editor.view.dispatch = (tr) => {
        steps += tr.steps.length;
        return origDispatch(tr);
      };

      panel.querySelector('button[data-suppress-pair]').click();
      await new Promise((r) => setTimeout(r, 120));

      assert.equal(steps, 0, 'Mark intentional must make 0 ProseMirror doc steps');
      assert.equal(panel.hidden, false, 'panel must stay visible with collapsed Marked intentional');
      assert.equal(panel.querySelectorAll('.paired-signal-card').length, 0);
      assert.equal(panel.querySelector('details.paired-suppressed-details > summary')?.textContent, 'Marked intentional (1)');
      assert.equal(readPythonSuppressed('doc-a.md').length, 1, 'Python SuppressionStore must see doc-a suppression');
      assert.equal(readPythonSuppressed('doc-b.md').length, 0, 'doc-b must remain unaffected');

      // Switch to doc-b.md and mark doc-b pair intentional too (verify per-doc isolation)
      const samplesSelect = pass1.doc.getElementById('samples');
      samplesSelect.value = 'doc-b.md';
      samplesSelect.dispatchEvent(new window.Event('change'));
      for (let i = 0; i < 100 && pass1.demoState.sample !== 'doc-b.md'; i += 1) {
        await new Promise((r) => setTimeout(r, 15));
      }
      await new Promise((r) => setTimeout(r, 120));

      const snapB = pass1.demoState.editor.snapshot();
      if (snapB.sidecar) {
        await writeFile(sidecarPath(join(samplesDir, 'doc-b.md')), snapB.sidecar, 'utf8');
      }
      assert.equal(panel.querySelectorAll('.paired-signal-card').length, 1, 'doc-b must show its active pair');
      assert.equal(panel.querySelector('details.paired-suppressed-details'), null, 'doc-b must have 0 suppressed pairs');
      panel.querySelector('button[data-suppress-pair]').click();
      await new Promise((r) => setTimeout(r, 120));
      assert.equal(readPythonSuppressed('doc-b.md').length, 1);
    } finally {
      await pass1.cleanup();
    }

    // 2. Reload doc-a.md -> verify persisted suppression -> expand & click "Show again" -> verify restoration
    const pass2 = await mountAgainstRealServer('rd03-real-2');
    try {
      const panel = pass2.doc.getElementById('paired-signals-panel');
      assert.equal(pass2.demoState.sample, 'doc-a.md');
      assert.equal(panel.hidden, false);
      assert.equal(panel.querySelectorAll('.paired-signal-card').length, 0, 'doc-a suppression must persist across reload');
      const details = panel.querySelector('details.paired-suppressed-details');
      assert.ok(details);
      assert.equal(details.open, false);
      assert.equal(details.querySelector('summary')?.textContent, 'Marked intentional (1)');

      let unmarkSteps = 0;
      const origDispatch = pass2.demoState.editor.view.dispatch.bind(pass2.demoState.editor.view);
      pass2.demoState.editor.view.dispatch = (tr) => {
        unmarkSteps += tr.steps.length;
        return origDispatch(tr);
      };

      details.open = true;
      details.querySelector('button.paired-signal-unsuppress').click();
      await new Promise((r) => setTimeout(r, 150));

      assert.equal(unmarkSteps, 0, 'Show again must make 0 ProseMirror doc steps');
      assert.equal(panel.querySelectorAll('.paired-signal-card').length, 1, 'active pair card must be restored');
      assert.equal(panel.querySelector('details.paired-suppressed-details'), null, 'Marked intentional must disappear');
      assert.deepEqual(pass2.demoState.suppressedPairs, []);
      assert.deepEqual(readPythonSuppressed('doc-a.md'), [], 'Python SuppressionStore must reflect unmark for doc-a');
      assert.equal(readPythonSuppressed('doc-b.md').length, 1, 'un-marking doc-a must not affect doc-b');
    } finally {
      await pass2.cleanup();
    }

    // 3. Reload doc-a.md again -> restoration persists; doc-b still suppressed
    const pass3 = await mountAgainstRealServer('rd03-real-3');
    try {
      const panel = pass3.doc.getElementById('paired-signals-panel');
      assert.equal(pass3.demoState.sample, 'doc-a.md');
      assert.equal(panel.hidden, false);
      assert.equal(panel.querySelectorAll('.paired-signal-card').length, 1, 'restoration must persist across reload');
      assert.equal(panel.querySelector('details.paired-suppressed-details'), null);
      assert.deepEqual(pass3.demoState.suppressedPairs, []);
    } finally {
      await pass3.cleanup();
    }
  } finally {
    await demoRun.close();
    await new Promise((r) => analysisServer.close(r));
    await rm(dir, { recursive: true, force: true });
  }
});

test('graceful degradation on DELETE /api/suppressions failure (500 & network error) and stale doc-switch guard', async () => {
  const html = await readFile(join(REPO_DIR, 'editor', 'demo', 'index.html'), 'utf8');
  const bodyHtml = /<body>([\s\S]*)<\/body>/.exec(html)[1].replace(/<script[\s\S]*?<\/script>/g, '');
  const genreJson = JSON.parse(await readFile(join(REPO_DIR, 'examples', 'demo', 'genre.json'), 'utf8'));

  const docs = {
    'doc-a.md': '# Section One\n\nSynthetic paragraph alpha one.\n\n# Section Two\n\nSynthetic paragraph alpha two.\n',
    'doc-b.md': '# Section One\n\nSynthetic paragraph beta one.\n\n# Section Two\n\nSynthetic paragraph beta two.\n',
  };

  /** @type {'500' | 'network' | 'delayed-ok'} */
  let deleteMode = '500';
  /** @type {(() => void) | null} */
  let releaseDelayedDelete = null;
  let docAPair = null;
  let docASidecar = null;

  setupDom();
  document.head.innerHTML = '<style id="legend-css"></style>';
  document.body.innerHTML = bodyHtml;
  const prevFetch = globalThis.fetch;

  const unhandled = [];
  const onUnhandled = (err) => unhandled.push(err);
  process.on('unhandledRejection', onUnhandled);

  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    const method = (init.method ?? 'GET').toUpperCase();
    const jsonRes = (body, status = 200) =>
      new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });

    if (u === '/api/legend') return jsonRes({ provisional: true });
    if (u === '/api/genre') return jsonRes(genreJson);
    if (u === '/api/samples') return jsonRes({ samples: ['doc-a.md', 'doc-b.md'] });
    if (u === '/api/analysis/status') return jsonRes({ enabled: true, url: 'http://127.0.0.1:9999' });
    if (u === '/api/analysis/debug') return jsonRes({ caches: [], latency: [], disagreement: [], gates: {} });
    if (u === '/api/settings') return jsonRes({ enabled: false }, 503);
    if (u.startsWith('/api/genre-selection')) return jsonRes({ enabled: false }, 503);
    if (u.startsWith('/api/sample/')) {
      const name = decodeURIComponent(u.slice('/api/sample/'.length));
      return new Response(docs[name] ?? '', { status: docs[name] ? 200 : 404 });
    }
    if (u.startsWith('/api/sidecar/')) {
      const name = decodeURIComponent(u.slice('/api/sidecar/'.length));
      if (name === 'doc-a.md' && docASidecar) {
        return new Response(docASidecar, { status: 200, headers: { 'content-type': 'application/json' } });
      }
      return new Response('', { status: 204 });
    }
    if (u.startsWith('/api/moves/')) return jsonRes([]);
    if (u.startsWith('/api/corrections/')) return jsonRes([]);
    if (u.startsWith('/api/suppressions')) {
      const parsedUrl = new URL(u, 'http://127.0.0.1');
      if (method === 'GET') {
        const docKey = parsedUrl.searchParams.get('doc') ?? '';
        return jsonRes({ document: docKey, pairs: docKey === 'doc-a.md' && docAPair ? [docAPair] : [] });
      }
      if (method === 'DELETE') {
        if (deleteMode === '500') {
          return jsonRes({ error: 'simulated store write failure' }, 500);
        }
        if (deleteMode === 'network') {
          throw new TypeError('simulated network error');
        }
        await new Promise((resolve) => { releaseDelayedDelete = resolve; });
        return jsonRes({ ok: true, document: 'doc-a.md', first: docAPair[0], second: docAPair[1], action: 'unmark' }, 200);
      }
    }
    if (u === '/api/analysis/batch' && method === 'POST') {
      const items = JSON.parse(String(init.body));
      const paras = items.filter((it) => it.text.startsWith('Synthetic paragraph'));
      if (paras.length >= 2) {
        if (!docAPair && paras[0].text.includes('alpha')) {
          docAPair = [paras[0].node_id, paras[1].node_id];
        }
        return jsonRes({
          results: [{
            id: paras[0].node_id,
            signals: [{
              node_id: paras[0].node_id,
              level: 'paragraph',
              kind: 'redundancy',
              value: {
                other_node_id: paras[1].node_id,
                observation: 'repeated_passage',
                similarity: 0.92,
                self_text: paras[0].text,
                other_text: paras[1].text,
              },
              confidence: 0.92,
              method_ref: 'redundancy/cosine',
              layer: 'provisional',
            }],
          }],
        });
      }
      return jsonRes({ results: [] });
    }
    return new Response('not found', { status: 404 });
  };

  let demoState;
  try {
    ({ demoState } = await import('../demo/app.js?case=rd03-err-handling'));
    for (let i = 0; i < 300 && !demoState.editor; i += 1) {
      await new Promise((r) => setTimeout(r, 10));
    }
    await new Promise((r) => setTimeout(r, 100));

    // Save doc-a's sidecar so switching to doc-b and back to doc-a preserves identical block IDs
    docASidecar = demoState.editor.snapshot().sidecar;
    const samplesSelect = document.getElementById('samples');
    samplesSelect.value = 'doc-b.md';
    samplesSelect.dispatchEvent(new window.Event('change'));
    for (let i = 0; i < 100 && demoState.sample !== 'doc-b.md'; i += 1) await new Promise((r) => setTimeout(r, 10));
    samplesSelect.value = 'doc-a.md';
    samplesSelect.dispatchEvent(new window.Event('change'));
    for (let i = 0; i < 100 && demoState.sample !== 'doc-a.md'; i += 1) await new Promise((r) => setTimeout(r, 10));
    await new Promise((r) => setTimeout(r, 100));

    const panel = document.getElementById('paired-signals-panel');
    assert.equal(demoState.suppressedPairs.length, 1);
    let steps = 0;
    const origDispatch = demoState.editor.view.dispatch.bind(demoState.editor.view);
    demoState.editor.view.dispatch = (tr) => {
      steps += tr.steps.length;
      return origDispatch(tr);
    };

    // Case 1: HTTP 500 on DELETE -> state preserved, 0 doc steps, no unhandled rejection
    deleteMode = '500';
    panel.querySelector('details.paired-suppressed-details').open = true;
    panel.querySelector('button.paired-signal-unsuppress').click();
    await new Promise((r) => setTimeout(r, 80));

    assert.equal(steps, 0, '500 error must make 0 doc steps');
    assert.equal(demoState.suppressedPairs.length, 1, '500 error must not clear persisted suppression state');
    assert.equal(panel.querySelectorAll('.paired-signal-card').length, 0);
    assert.equal(document.getElementById('status').dataset.bad, '1');

    // Case 2: Network error on DELETE -> state preserved, 0 doc steps, no unhandled rejection
    deleteMode = 'network';
    panel.querySelector('button.paired-signal-unsuppress').click();
    await new Promise((r) => setTimeout(r, 80));

    assert.equal(steps, 0, 'network error must make 0 doc steps');
    assert.equal(demoState.suppressedPairs.length, 1, 'network error must not clear persisted suppression state');
    assert.equal(panel.querySelectorAll('.paired-signal-card').length, 0);
    assert.equal(document.getElementById('status').dataset.bad, '1');

    // Case 3: Stale DELETE resolving after switching to doc-b.md must not touch doc-b state
    deleteMode = 'delayed-ok';
    panel.querySelector('button.paired-signal-unsuppress').click();
    await new Promise((r) => setTimeout(r, 30));
    samplesSelect.value = 'doc-b.md';
    samplesSelect.dispatchEvent(new window.Event('change'));
    for (let i = 0; i < 100 && demoState.sample !== 'doc-b.md'; i += 1) await new Promise((r) => setTimeout(r, 10));
    await new Promise((r) => setTimeout(r, 80));
    releaseDelayedDelete?.();
    await new Promise((r) => setTimeout(r, 80));

    assert.equal(demoState.sample, 'doc-b.md');
    assert.equal(panel.querySelectorAll('.paired-signal-card').length, 1);
    assert.equal(unhandled.length, 0, 'no unhandled promise rejections allowed');
  } finally {
    process.off('unhandledRejection', onUnhandled);
    await demoState?.editor?.destroy();
    globalThis.fetch = prevFetch;
  }
});

test('I6 opt-in isolation: static, placement, and live-disabled modes make 0 /api/suppressions requests', async () => {
  const html = await readFile(join(REPO_DIR, 'editor', 'demo', 'index.html'), 'utf8');
  const bodyHtml = /<body>([\s\S]*)<\/body>/.exec(html)[1].replace(/<script[\s\S]*?<\/script>/g, '');
  const genreJson = JSON.parse(await readFile(join(REPO_DIR, 'examples', 'demo', 'genre.json'), 'utf8'));

  const modes = ['static', 'placement', 'live-disabled'];
  for (const mode of modes) {
    setupDom();
    document.head.innerHTML = '<style id="legend-css"></style>';
    document.body.innerHTML = bodyHtml;
    if (mode === 'static') {
      const staticScript = document.createElement('script');
      staticScript.id = 'demo-static';
      staticScript.type = 'application/json';
      staticScript.textContent = JSON.stringify({
        name: 'doc-a.md',
        report: '# Section One\n\nSynthetic paragraph.\n',
        placement: null,
        legend: { provisional: true },
        genre: genreJson,
      });
      document.body.append(staticScript);
    }

    const prevFetch = globalThis.fetch;
    /** @type {string[]} */
    const suppressionCalls = [];
    globalThis.fetch = async (url) => {
      const u = String(url);
      if (u.includes('/api/suppressions')) suppressionCalls.push(u);
      const jsonRes = (body, status = 200) =>
        new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });

      if (u === '/api/legend') return jsonRes({ provisional: true });
      if (u === '/api/genre') return jsonRes(genreJson);
      if (u === '/api/samples') return jsonRes({ samples: ['doc-a.md'] });
      if (u === '/api/analysis/status') return jsonRes({ enabled: mode === 'placement' });
      if (u === '/api/analysis/debug') return jsonRes({ caches: [], latency: [], disagreement: [], gates: {} });
      if (u === '/api/settings') return jsonRes({ enabled: false }, 503);
      if (u.startsWith('/api/genre-selection')) return jsonRes({ enabled: false }, 503);
      if (u.startsWith('/api/sample/')) return new Response('# Section One\n\nSynthetic paragraph.\n', { status: 200 });
      if (u.startsWith('/api/sidecar/')) {
      const name = decodeURIComponent(u.slice('/api/sidecar/'.length));
      if (name === 'doc-a.md' && docASidecar) {
        return new Response(docASidecar, { status: 200, headers: { 'content-type': 'application/json' } });
      }
      return new Response('', { status: 204 });
    }
      if (u.startsWith('/api/moves/')) return jsonRes([]);
      if (u.startsWith('/api/corrections/')) return jsonRes([]);
      if (u.startsWith('/api/placement/') && mode === 'placement') {
        return jsonRes({
          report_sha256: 'a'.repeat(64),
          wording: { label: 'machine suggestion', limits: 'Synthetic placement limit note.' },
          items: [],
        });
      }
      return new Response('not found', { status: 404 });
    };

    let demoState;
    try {
      ({ demoState } = await import(`../demo/app.js?case=rd03-i6-${mode}`));
      for (let i = 0; i < 300 && !demoState.editor; i += 1) {
        await new Promise((r) => setTimeout(r, 10));
      }
      await new Promise((r) => setTimeout(r, 80));

      assert.equal(suppressionCalls.length, 0, `mode=${mode} must make 0 /api/suppressions requests (I6)`);
      assert.deepEqual(demoState.suppressedPairs, [], `mode=${mode} demoState.suppressedPairs must be empty`);
    } finally {
      await demoState?.editor?.destroy();
      globalThis.fetch = prevFetch;
    }
  }
});
