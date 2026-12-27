// LY-09 (D-210, D-050, D-194, I4, I5, I6, I8, I9):
// Frontend deleted_sections tracking in createLiveAnalysisClient, Node /api/analysis/batch proxy
// validation/deduplication/forwarding, and real Python TwoLayerAnalysisHandler <-> Node server.js
// integration tests.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer as createHttpServer } from 'node:http';
import { spawn, spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { copyFile, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { join, resolve } from 'node:path';
import { startServer } from '../demo/server.js';
import { createLiveAnalysisClient } from '../demo/live-analysis.js';

const REPO_DIR = resolve(fileURLToPath(new URL('../..', import.meta.url)));
const DEMO_DIR = resolve(REPO_DIR, 'examples', 'demo');
const SHARED_VENV_PYTHON = '/work/embed-write/.venv/bin/python';
const FORBIDDEN_I8_KEY_RE = /quality|score|coherence|correct/i;

function resolvePythonBin() {
  const fromEnv = typeof process.env.PYTHON_BIN === 'string' ? process.env.PYTHON_BIN.trim() : '';
  if (fromEnv) return fromEnv;
  const localVenv = resolve(REPO_DIR, '.venv', 'bin', 'python');
  if (existsSync(localVenv)) return localVenv;
  if (existsSync(SHARED_VENV_PYTHON)) return SHARED_VENV_PYTHON;
  return 'python3';
}

const PYTHON_BIN = resolvePythonBin();

function isPythonAnalysisAvailable(pythonBin) {
  try {
    const res = spawnSync(pythonBin, ['-c', 'import service.analysis_handler'], {
      cwd: REPO_DIR,
      stdio: 'ignore',
      timeout: 5000,
    });
    return res.status === 0;
  } catch {
    return false;
  }
}

/**
 * Minimal ProseMirror-like doc fixture matching node.descendants / isTextblock / attrs.id / textContent.
 * @param {Array<{ type: string, id?: string, text?: string }>} blocks
 */
function fakeDoc(blocks) {
  const nodes = blocks.map((b) => ({
    type: { name: b.type },
    attrs: b.id !== undefined ? { id: b.id } : {},
    isTextblock: b.type === 'paragraph' || b.type === 'heading',
    textContent: b.text ?? '',
  }));
  return {
    /** @param {(node: any, pos: number) => boolean | void} fn */
    descendants(fn) {
      let pos = 0;
      for (const n of nodes) {
        fn(n, pos);
        pos += 1;
      }
    },
  };
}

/** @param {any} body @param {number} [status] */
function jsonResponse(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json' },
  });
}

/** @param {number} ms */
function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

/** @param {unknown} val @param {string} [path] */
function assertNoI8Keys(val, path = 'root') {
  if (val === null || typeof val !== 'object') return;
  if (Array.isArray(val)) {
    val.forEach((entry, idx) => assertNoI8Keys(entry, `${path}[${idx}]`));
    return;
  }
  for (const [key, child] of Object.entries(val)) {
    assert.equal(FORBIDDEN_I8_KEY_RE.test(key), false, `I8 forbidden key at ${path}.${key}`);
    assertNoI8Keys(child, `${path}.${key}`);
  }
}

/**
 * Start a mock upstream /v1/batch HTTP server on loopback that records received payloads.
 */
async function startMockUpstream() {
  /** @type {any[]} */
  const received = [];
  const server = createHttpServer((req, res) => {
    if (req.method === 'POST' && req.url === '/v1/batch') {
      const chunks = [];
      req.on('data', (c) => chunks.push(c));
      req.on('end', () => {
        const parsed = JSON.parse(Buffer.concat(chunks).toString('utf8'));
        received.push(parsed);
        const results = (parsed.items ?? []).map((item) => ({
          id: item.id,
          result: { node_id: item.id, signals: [] },
        }));
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ results }));
      });
      return;
    }
    res.writeHead(404, { 'content-type': 'application/json' });
    res.end(JSON.stringify({ error: 'not found' }));
  });
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const addr = server.address();
  const port = typeof addr === 'object' && addr ? addr.port : 0;
  return {
    url: `http://127.0.0.1:${port}`,
    received,
    close: () => new Promise((r) => server.close(() => r(undefined))),
  };
}

/**
 * Start real offline Python `create_analysis_service` + `TwoLayerAnalysisHandler` with
 * deterministic mock slow review returning confirmed signals for sections.
 */
async function startTwoLayerPythonService({ slowDelaySec = 0.05 } = {}) {
  const script = `
import json, sys, threading, time
from dataclasses import replace
from pathlib import Path
from analysis.signal_gates import default_flags
from analysis.signals import Signal, registered_kinds
from service.analysis_handler import create_analysis_service

lock = threading.Lock()
section_nodes = {}

def embed_fn(nodes):
    return {n.node_id: (float(len(n.text)), 1.0) for n in nodes}

def classify_fn(nodes, _embeddings):
    with lock:
        by_sec = {}
        for n in nodes:
            if n.section_id:
                by_sec.setdefault(n.section_id, []).append(n.node_id)
        for sec_id, nids in by_sec.items():
            section_nodes[sec_id] = list(nids)
    return [
        Signal(
            node_id=n.node_id,
            level=n.level,
            kind="move",
            value="context",
            confidence=0.60,
            method_ref="fast/ly09-synth",
            layer="provisional",
            computed_at="2026-12-27T18:00:00Z",
        )
        for n in nodes
    ]

def slow_review_fn(section_text, context):
    time.sleep(${Number(slowDelaySec)})
    heading = context.get("section_heading", "")
    with lock:
        # Match section by heading or fallback to all known nodes in section_text
        target_ids = []
        if "Section One" in heading or "Section One" in section_text:
            target_ids = list(section_nodes.get("sec-1", []))
        elif "Section Two" in heading or "Section Two" in section_text:
            target_ids = list(section_nodes.get("sec-2", []))
        else:
            for nids in section_nodes.values():
                target_ids.extend(nids)
    return [
        Signal(
            node_id=nid,
            level="paragraph",
            kind="move",
            value="method",
            confidence=0.94,
            method_ref="slow/ly09-synth",
            layer="confirmed",
            computed_at="2026-12-27T18:00:01Z",
        )
        for nid in target_ids
    ]

flags = default_flags(registered_kinds())
flags["move"] = replace(flags["move"], enabled=True)

svc, handler = create_analysis_service(
    embed_fn=embed_fn,
    classify_fn=classify_fn,
    slow_review_fn=slow_review_fn,
    signal_flags=flags,
    enforce_gates=False,
    results_dir=Path("experiments/results"),
    show_cautious=True,
    triage_cutoff=0.95,
    host="127.0.0.1",
    port=0,
)
svc._debug_handler = handler.debug_payload
svc.start()
host, port = svc.address
print(json.dumps({"url": f"http://{host}:{port}"}), flush=True)
try:
    sys.stdin.read()
finally:
    svc.stop()
    handler.shutdown(wait=True)
`;
  const proc = spawn(PYTHON_BIN, ['-u', '-c', script], {
    cwd: REPO_DIR,
    stdio: ['pipe', 'pipe', 'pipe'],
  });
  let stderr = '';
  proc.stderr.on('data', (c) => { stderr += c.toString('utf8'); });
  const url = await new Promise((resolveUrl, rejectUrl) => {
    let buf = '';
    const timer = setTimeout(() => {
      proc.kill('SIGTERM');
      rejectUrl(new Error(`timed out starting Python two-layer service: ${stderr}`));
    }, 15_000);
    proc.stdout.on('data', (c) => {
      buf += c.toString('utf8');
      const nl = buf.indexOf('\n');
      if (nl >= 0) {
        clearTimeout(timer);
        try {
          resolveUrl(JSON.parse(buf.slice(0, nl)).url);
        } catch (err) {
          rejectUrl(err);
        }
      }
    });
    proc.once('exit', (code) => {
      clearTimeout(timer);
      rejectUrl(new Error(`Python two-layer service exited early (${code}): ${stderr}`));
    });
  });
  return {
    url,
    close: () => new Promise((done) => {
      proc.once('exit', () => done(undefined));
      proc.stdin.end();
      setTimeout(() => { if (proc.exitCode === null) proc.kill('SIGTERM'); }, 2000);
    }),
  };
}

// --- Unit tests for createLiveAnalysisClient (LY-09) ---

test('createLiveAnalysisClient first analysis sends plain array items (backward compatibility)', async () => {
  /** @type {any[]} */
  const bodies = [];
  const client = createLiveAnalysisClient({
    fetchImpl: async (_url, init) => {
      bodies.push(JSON.parse(String(init?.body ?? '')));
      return jsonResponse({ signals: [] });
    },
  });

  const doc = fakeDoc([
    { type: 'heading', id: 'sec-1', text: 'Section One' },
    { type: 'paragraph', id: 'p-1', text: 'First paragraph.' },
  ]);
  await client.analyzeNow(doc);

  assert.equal(bodies.length, 1);
  assert.equal(Array.isArray(bodies[0]), true, 'initial POST with no deleted_sections must remain a plain JSON array');
  assert.equal(bodies[0].length, 2);
});

test('createLiveAnalysisClient sends deleted_sections once on section removal and omits it on confirmation poll ticks', async () => {
  /** @type {any[]} */
  const bodies = [];
  let callIdx = 0;
  const client = createLiveAnalysisClient({
    confirmPollIntervalMs: 20,
    confirmPollMaxAttempts: 5,
    fetchImpl: async (_url, init) => {
      callIdx += 1;
      const parsed = JSON.parse(String(init?.body ?? ''));
      bodies.push(parsed);
      if (callIdx === 1) {
        return jsonResponse({
          signals: [
            { node_id: 'p-1', level: 'paragraph', kind: 'move', value: 'context', confidence: 0.9, method_ref: 'slow@1', layer: 'confirmed' },
            { node_id: 'p-2', level: 'paragraph', kind: 'move', value: 'context', confidence: 0.9, method_ref: 'slow@1', layer: 'confirmed' },
          ],
        });
      }
      const layer = callIdx >= 3 ? 'confirmed' : 'provisional';
      return jsonResponse({
        signals: [
          { node_id: 'p-1', level: 'paragraph', kind: 'move', value: 'method', confidence: layer === 'confirmed' ? 0.95 : 0.6, method_ref: `${layer}@1`, layer },
        ],
      });
    },
  });

  // Initial 2-section doc
  await client.analyzeNow(fakeDoc([
    { type: 'heading', id: 'sec-1', text: 'Section One' },
    { type: 'paragraph', id: 'p-1', text: 'Alpha paragraph.' },
    { type: 'heading', id: 'sec-removed', text: 'Section Removed' },
    { type: 'paragraph', id: 'p-2', text: 'Beta paragraph.' },
  ]));
  assert.equal(Array.isArray(bodies[0]), true);

  // Remove sec-removed
  await client.analyzeNow(fakeDoc([
    { type: 'heading', id: 'sec-1', text: 'Section One' },
    { type: 'paragraph', id: 'p-1', text: 'Alpha paragraph.' },
  ]));
  await sleep(120);

  assert.equal(bodies.length, 3, '1 initial + 1 post-delete + 1 confirmation poll');
  assert.equal(Array.isArray(bodies[1]), false, 'POST with deleted_sections must be an object payload');
  assert.deepEqual(bodies[1].deleted_sections, ['sec-removed']);
  assert.equal(Array.isArray(bodies[1].items), true);
  assert.equal(bodies[1].items.length, 2);

  // Follow-up confirmation poll tick must send plain array items WITHOUT deleted_sections
  assert.equal(Array.isArray(bodies[2]), true, 'confirmation poll must send plain array without deleted_sections');
  assert.equal(bodies[2].length, 2);
});

test('createLiveAnalysisClient deleting all sections sends { items: [], deleted_sections } and clears signals; subsequent empty doc sends 0 requests', async () => {
  /** @type {any[]} */
  const bodies = [];
  /** @type {Array<{ signals: any[], meta: any }>} */
  const delivered = [];
  const client = createLiveAnalysisClient({
    fetchImpl: async (_url, init) => {
      bodies.push(JSON.parse(String(init?.body ?? '')));
      return jsonResponse({ results: [] });
    },
    onSignals: (signals, meta) => delivered.push({ signals, meta }),
  });

  await client.analyzeNow(fakeDoc([
    { type: 'heading', id: 'sec-1', text: 'Section One' },
    { type: 'paragraph', id: 'p-1', text: 'Only paragraph.' },
  ]));
  assert.equal(bodies.length, 1);

  // Clear entire document
  const res1 = await client.analyzeNow(fakeDoc([]));
  assert.deepEqual(res1, []);
  assert.equal(bodies.length, 2);
  assert.deepEqual(bodies[1], { items: [], deleted_sections: ['sec-1'] });
  assert.deepEqual(delivered[delivered.length - 1], { signals: [], meta: { items: 0 } });

  // Subsequent empty document must fast-return with 0 HTTP requests
  const res2 = await client.analyzeNow(fakeDoc([]));
  assert.deepEqual(res2, []);
  assert.equal(bodies.length, 2, 'subsequent empty doc must not send another HTTP request');
});

test('createLiveAnalysisClient preserves deleted_sections across failed or superseded POSTs until a POST succeeds', async () => {
  /** @type {any[]} */
  const bodies = [];
  /** @type {Error[]} */
  const errors = [];
  /** @type {Array<(res: Response) => void>} */
  const resolvers = [];
  let mode = 'ok';

  const client = createLiveAnalysisClient({
    fetchImpl: async (_url, init) => {
      bodies.push(JSON.parse(String(init?.body ?? '')));
      if (mode === 'fail') {
        return jsonResponse({ error: 'temporary 503' }, 503);
      }
      if (mode === 'hang') {
        return new Promise((resolveRes) => resolvers.push(resolveRes));
      }
      return jsonResponse({ signals: [] });
    },
    onError: (err) => errors.push(err),
  });

  // 1. Seed known sections: sec-1, sec-2
  await client.analyzeNow(fakeDoc([
    { type: 'heading', id: 'sec-1', text: 'One' },
    { type: 'paragraph', id: 'p-1', text: 'Alpha' },
    { type: 'heading', id: 'sec-2', text: 'Two' },
    { type: 'paragraph', id: 'p-2', text: 'Beta' },
  ]));
  assert.equal(bodies.length, 1);

  // 2. Delete sec-2, but the POST fails with 503
  mode = 'fail';
  const docWithoutSec2 = fakeDoc([
    { type: 'heading', id: 'sec-1', text: 'One' },
    { type: 'paragraph', id: 'p-1', text: 'Alpha' },
  ]);
  await client.analyzeNow(docWithoutSec2);
  assert.equal(errors.length, 1);
  assert.deepEqual(bodies[1].deleted_sections, ['sec-2']);

  // 3. Retry deleting sec-2, but supersede it before it resolves
  mode = 'hang';
  const supersededPromise = client.analyzeNow(docWithoutSec2);
  for (let i = 0; i < 40 && resolvers.length < 1; i += 1) await sleep(5);
  assert.equal(resolvers.length, 1);
  assert.deepEqual(bodies[2].deleted_sections, ['sec-2']);

  // 4. Supersede with a successful POST -> must STILL carry deleted_sections: ['sec-2']
  mode = 'ok';
  await client.analyzeNow(docWithoutSec2);
  resolvers[0](jsonResponse({ signals: [] }));
  await supersededPromise;

  assert.deepEqual(bodies[3].deleted_sections, ['sec-2'], 'deleted_sections must be retried until a POST succeeds');

  // 5. Next POST on the same doc must NOT resend sec-2 (now forgotten)
  await client.analyzeNow(docWithoutSec2);
  assert.equal(Array.isArray(bodies[4]), true, 'once acknowledged, sec-2 must not be resent');
});

// --- Unit tests for editor/demo/server.js /api/analysis/batch (LY-09) ---

test('server.js /api/analysis/batch preserves legacy array, forwards deduped deleted_sections, allows empty items with deleted_sections, and rejects invalid payloads fail-closed', async () => {
  const upstream = await startMockUpstream();
  const demoSrv = await startServer({ dir: DEMO_DIR, port: 0, analysisUrl: upstream.url });
  try {
    const postBatch = (payload) => fetch(new URL('/api/analysis/batch', demoSrv.url), {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(payload),
    });

    // 1. Legacy non-empty array body works unchanged
    const r1 = await postBatch([
      { node_id: 'p1', text: 'Hello', content_hash: 'h1', section_id: 'sec-1' },
    ]);
    assert.equal(r1.status, 200);
    assert.deepEqual(upstream.received[0], {
      items: [{ node_id: 'p1', text: 'Hello', content_hash: 'h1', section_id: 'sec-1', id: 'p1', hash: 'h1' }],
    });

    // 2. Object body { items, deleted_sections } forwards deduplicated deleted_sections preserving order
    const r2 = await postBatch({
      items: [{ node_id: 'p1', text: 'Hello', content_hash: 'h1', section_id: 'sec-1' }],
      deleted_sections: ['sec-b', 'sec-a', 'sec-b', 'sec-c', 'sec-a'],
    });
    assert.equal(r2.status, 200);
    assert.deepEqual(upstream.received[1].deleted_sections, ['sec-b', 'sec-a', 'sec-c']);
    assert.equal(upstream.received[1].items.length, 1);

    // 3. Empty items: [] with non-empty deleted_sections forwards { items: [], deleted_sections } and returns 200
    const r3 = await postBatch({
      items: [],
      deleted_sections: ['sec-1', 'sec-1'],
    });
    assert.equal(r3.status, 200);
    assert.deepEqual(upstream.received[2], {
      items: [],
      deleted_sections: ['sec-1'],
    });

    // 4. Fail-closed 400 checks
    const invalidPayloads = [
      [],
      { items: [] },
      { items: [], deleted_sections: [] },
      { items: [{ node_id: 'p1', text: 'Hi' }], deleted_sections: 'sec-1' },
      { items: [{ node_id: 'p1', text: 'Hi' }], deleted_sections: ['sec-1', ''] },
      { items: [{ node_id: 'p1', text: 'Hi' }], deleted_sections: ['   '] },
      { items: [{ node_id: 'p1', text: 'Hi' }], deleted_sections: [123] },
      { items: [{ node_id: 'p1', text: 'Hi' }], deleted_sections: [null] },
      { items: 'not-an-array', deleted_sections: ['sec-1'] },
      { items: [null], deleted_sections: ['sec-1'] },
    ];
    for (const bad of invalidPayloads) {
      const res = await postBatch(bad);
      assert.equal(res.status, 400, `expected 400 for invalid payload: ${JSON.stringify(bad)}`);
    }
    assert.equal(upstream.received.length, 3, 'invalid payloads must never reach upstream /v1/batch');
  } finally {
    await demoSrv.close();
    await upstream.close();
  }
});

// --- Real Python <-> Node integration test (LY-09) ---

test('real Python TwoLayerAnalysisHandler <-> Node server.js <-> createLiveAnalysisClient: deleting sec-2 and clearing doc increments forgotten_sections_total with zero I8 keys', async (t) => {
  if (!isPythonAnalysisAvailable(PYTHON_BIN)) {
    t.skip(`PYTHON_BIN unavailable (${PYTHON_BIN})`);
    return;
  }

  const pySvc = await startTwoLayerPythonService({ slowDelaySec: 0.05 });
  const tmpDir = await mkdtemp(join(tmpdir(), 'ly09-int-'));
  try {
    await writeFile(join(tmpDir, 'sample-a.md'), '# Section One\n\nAlpha.\n', 'utf8');
    await copyFile(join(DEMO_DIR, 'genre.json'), join(tmpDir, 'genre.json'));
    await copyFile(join(DEMO_DIR, 'legend.json'), join(tmpDir, 'legend.json'));

    const demoSrv = await startServer({ dir: tmpDir, port: 0, analysisUrl: pySvc.url });
    try {
      /** @type {any[]} */
      let latestSignals = [];
      /** @type {Error[]} */
      const errors = [];

      const client = createLiveAnalysisClient({
        endpoint: new URL('/api/analysis/batch', demoSrv.url).toString(),
        confirmPollIntervalMs: 40,
        confirmPollMaxAttempts: 10,
        onSignals: (sigs) => { latestSignals = sigs; },
        onError: (err) => errors.push(err),
      });

      const docTwoSections = fakeDoc([
        { type: 'heading', id: 'sec-1', text: 'Section One' },
        { type: 'paragraph', id: 'p-1', text: 'Paragraph in section one.' },
        { type: 'heading', id: 'sec-2', text: 'Section Two' },
        { type: 'paragraph', id: 'p-2', text: 'Paragraph in section two.' },
      ]);

      // 1. Analyze 2-section doc and wait for confirmed signals on both sections
      await client.analyzeNow(docTwoSections);
      for (let i = 0; i < 60; i += 1) {
        const p1Conf = latestSignals.some((s) => s.node_id === 'p-1' && s.layer === 'confirmed');
        const p2Conf = latestSignals.some((s) => s.node_id === 'p-2' && s.layer === 'confirmed');
        if (p1Conf && p2Conf) break;
        await sleep(30);
      }
      assert.equal(latestSignals.some((s) => s.node_id === 'p-1' && s.layer === 'confirmed'), true, 'sec-1 p-1 should reach confirmed');
      assert.equal(latestSignals.some((s) => s.node_id === 'p-2' && s.layer === 'confirmed'), true, 'sec-2 p-2 should reach confirmed');

      // 2. Delete sec-2
      const docOneSection = fakeDoc([
        { type: 'heading', id: 'sec-1', text: 'Section One' },
        { type: 'paragraph', id: 'p-1', text: 'Paragraph in section one.' },
      ]);
      await client.analyzeNow(docOneSection);
      await sleep(80);

      assert.equal(latestSignals.some((s) => s.node_id === 'p-2'), false, 'deleted sec-2 signals must disappear');
      assert.equal(latestSignals.some((s) => s.node_id === 'p-1' && s.layer === 'confirmed'), true, 'surviving sec-1 confirmed signal must remain intact');

      const debug1 = await (await fetch(new URL('/api/analysis/debug', demoSrv.url))).json();
      assert.ok(debug1.forgotten_sections_total >= 1, `expected forgotten_sections_total >= 1, got ${debug1.forgotten_sections_total}`);
      assertNoI8Keys(debug1);

      // 3. Clear entire doc (items: [], deleted_sections: ['sec-1'])
      const beforeClear = debug1.forgotten_sections_total;
      await client.analyzeNow(fakeDoc([]));
      assert.deepEqual(latestSignals, []);

      const debug2 = await (await fetch(new URL('/api/analysis/debug', demoSrv.url))).json();
      assert.ok(
        debug2.forgotten_sections_total > beforeClear,
        `expected forgotten_sections_total > ${beforeClear}, got ${debug2.forgotten_sections_total}`,
      );
      assertNoI8Keys(debug2);
      assert.equal(errors.length, 0, `unexpected errors: ${errors.map((e) => e.message).join('; ')}`);

      client.cancel();
    } finally {
      await demoSrv.close();
    }
  } finally {
    await pySvc.close();
    await rm(tmpDir, { recursive: true, force: true });
  }
});
