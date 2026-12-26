// LY-01 (D-050, D-191, D-194): opt-in loopback live analysis bridge in editor/demo.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { createServer } from 'node:http';
import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { join, resolve } from 'node:path';
import { startServer, validateAnalysisUrl } from '../demo/server.js';
import {
  buildDescriptiveObservations,
  buildPairedObservations,
  computeNodeHash,
  createLiveAnalysisClient,
  extractBatchItems,
  normalizeAnalysisSignals,
} from '../demo/live-analysis.js';
import { mountCollapsibleDebugPanel, validateDebugPanel } from '../src/debug-panel.js';
import { JSDOM } from 'jsdom';

const REPO_DIR = resolve(fileURLToPath(new URL('../..', import.meta.url)));
const DEMO_DIR = resolve(REPO_DIR, 'examples', 'demo');
const SERVER_JS = resolve(REPO_DIR, 'editor', 'demo', 'server.js');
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

test('resolvePythonBin prefers PYTHON_BIN env, then repo .venv, then shared venv, then python3', () => {
  const fakeRepo = '/tmp/fake-repo';
  const localVenv = resolve(fakeRepo, '.venv', 'bin', 'python');
  const sharedVenv = '/work/embed-write/.venv/bin/python';

  // 1. PYTHON_BIN env override wins when set (trimmed)
  assert.equal(
    resolvePythonBin({
      env: { PYTHON_BIN: '  /custom/bin/python3.12  ' },
      repoDir: fakeRepo,
      sharedPythonBin: sharedVenv,
      exists: () => true,
    }),
    '/custom/bin/python3.12',
  );

  // 2. Repo-local .venv/bin/python is preferred when present (even if PYTHON_BIN is blank)
  assert.equal(
    resolvePythonBin({
      env: { PYTHON_BIN: '   ' },
      repoDir: fakeRepo,
      sharedPythonBin: sharedVenv,
      exists: (p) => p === localVenv || p === sharedVenv,
    }),
    localVenv,
  );

  // 3. Shared worktree venv fallback is used when repo-local is absent
  assert.equal(
    resolvePythonBin({
      env: {},
      repoDir: fakeRepo,
      sharedPythonBin: sharedVenv,
      exists: (p) => p === sharedVenv,
    }),
    sharedVenv,
  );

  // 4. Falls back to 'python3' when neither local nor shared venv exists
  assert.equal(
    resolvePythonBin({
      env: {},
      repoDir: fakeRepo,
      sharedPythonBin: sharedVenv,
      exists: () => false,
    }),
    'python3',
  );
});

/**
 * Minimal ProseMirror-like doc fixture matching node.descendants / isTextblock / attrs.id / textContent.
 * @param {Array<{ type: string, id?: string, text?: string, children?: any[] }>} blocks
 */
function fakeDoc(blocks) {
  /** @param {any} b */
  const toNode = (b) => ({
    type: { name: b.type },
    attrs: b.id !== undefined ? { id: b.id } : {},
    isTextblock: b.type === 'paragraph' || b.type === 'heading' || b.type === 'code_block',
    textContent: b.text ?? '',
    children: (b.children ?? []).map(toNode),
  });
  const nodes = blocks.map(toNode);
  return {
    /** @param {(node: any, pos: number) => boolean | void} fn */
    descendants(fn) {
      let pos = 0;
      /** @param {any[]} list */
      const walk = (list) => {
        for (const n of list) {
          const descend = fn(n, pos);
          pos += 1;
          if (descend !== false && n.children.length > 0) walk(n.children);
        }
      };
      walk(nodes);
    },
  };
}

/** @param {import('node:http').RequestListener} handler */
async function startStubServer(handler) {
  const srv = createServer(handler);
  await new Promise((done, fail) => {
    srv.once('error', fail);
    srv.listen(0, '127.0.0.1', () => {
      srv.off('error', fail);
      done(undefined);
    });
  });
  const addr = srv.address();
  const port = typeof addr === 'object' && addr ? addr.port : 0;
  return {
    url: `http://127.0.0.1:${port}`,
    port,
    close: () => new Promise((done) => srv.close(() => done(undefined))),
  };
}

/** Start a real Python create_analysis_service on 127.0.0.1:0 with synthetic hooks (zero GPU/weights). */
async function startPythonAnalysisService() {
  const script = `
import json, sys
from analysis.signals import Signal
from service.analysis_handler import create_analysis_service

def embed_fn(nodes):
    return {n.node_id: (float(len(n.text)), 1.0) for n in nodes}

def classify_fn(nodes, embeddings):
    del embeddings
    return [
        Signal(
            node_id=n.node_id,
            level=n.level,
            kind="move",
            value="report_finding_or_observation",
            confidence=0.85,
            method_ref="fast/synthetic-move",
            layer="provisional",
            computed_at="2026-12-25T10:00:00Z",
        )
        for n in nodes
    ]

def redundancy_fn(nodes, embeddings):
    del embeddings
    if len(nodes) < 2:
        return []
    a, b = nodes[0], nodes[1]
    return [
        Signal(
            node_id=a.node_id,
            level=a.level,
            kind="redundancy",
            value={"paired_node_id": b.node_id, "repetition": True},
            confidence=0.92,
            method_ref="rd-fast/d194-synthetic",
            layer="provisional",
            computed_at="2026-12-25T10:00:00Z",
        ),
        Signal(
            node_id=b.node_id,
            level=b.level,
            kind="redundancy",
            value={"paired_node_id": a.node_id, "repetition": True},
            confidence=0.92,
            method_ref="rd-fast/d194-synthetic",
            layer="provisional",
            computed_at="2026-12-25T10:00:00Z",
        ),
    ]

service, handler = create_analysis_service(
    embed_fn=embed_fn,
    classify_fn=classify_fn,
    redundancy_fn=redundancy_fn,
    host="127.0.0.1",
    port=0,
)
service.start()
host, port = service.address
print(json.dumps({"url": f"http://{host}:{port}"}), flush=True)
try:
    sys.stdin.read()
finally:
    service.stop()
    handler.shutdown()
`;
  const proc = spawn(PYTHON_BIN, ['-u', '-c', script], {
    cwd: REPO_DIR,
    stdio: ['pipe', 'pipe', 'pipe'],
  });
  let stderr = '';
  proc.stderr.on('data', (chunk) => { stderr += chunk.toString('utf8'); });
  const url = await new Promise((resolveUrl, rejectUrl) => {
    let buf = '';
    const timer = setTimeout(() => {
      proc.kill('SIGTERM');
      rejectUrl(new Error(`timed out waiting for Python analysis service: ${stderr}`));
    }, 10000);
    proc.stdout.on('data', (chunk) => {
      buf += chunk.toString('utf8');
      const nl = buf.indexOf('\n');
      if (nl >= 0) {
        clearTimeout(timer);
        try {
          const parsed = JSON.parse(buf.slice(0, nl));
          resolveUrl(parsed.url);
        } catch (err) {
          rejectUrl(err);
        }
      }
    });
    proc.once('exit', (code) => {
      clearTimeout(timer);
      rejectUrl(new Error(`Python analysis service exited early (${code}): ${stderr}`));
    });
  });
  return {
    url,
    close: () => new Promise((done) => {
      proc.once('exit', () => done(undefined));
      proc.stdin.end();
      setTimeout(() => { if (proc.exitCode === null) proc.kill('SIGTERM'); }, 1500);
    }),
  };
}

test('validateAnalysisUrl accepts loopback http origins and normalizes trailing slash', () => {
  assert.equal(validateAnalysisUrl('http://127.0.0.1:8000'), 'http://127.0.0.1:8000');
  assert.equal(validateAnalysisUrl('http://127.0.0.1:8000/'), 'http://127.0.0.1:8000');
  assert.equal(validateAnalysisUrl('http://localhost:9001'), 'http://localhost:9001');
  assert.equal(validateAnalysisUrl('http://LOCALHOST:9001/'), 'http://localhost:9001');
  assert.equal(validateAnalysisUrl('http://[::1]:8080'), 'http://[::1]:8080');
  assert.equal(validateAnalysisUrl('http://[::1]:8080/'), 'http://[::1]:8080');
});

test('validateAnalysisUrl rejects non-loopback, https, ipv4-mapped ipv6, credentials, query/fragment, bad port', () => {
  const rejected = [
    '',
    'not-a-url',
    'https://127.0.0.1:8000',
    'https://localhost:8000',
    'http://example.com:8000',
    'http://192.168.1.1:8000',
    'http://0.0.0.0:8000',
    'http://127.0.0.2:8000',
    'http://[::ffff:127.0.0.1]:8000',
    'http://user:pass@127.0.0.1:8000',
    'http://user@127.0.0.1:8000',
    'http://@127.0.0.1:8000',
    'http://127.0.0.1:8000?foo=1',
    'http://127.0.0.1:8000?',
    'http://127.0.0.1:8000#frag',
    'http://127.0.0.1:8000#',
    'http://127.0.0.1:8000/v1/batch',
    'http://127.0.0.1:0',
    'http://127.0.0.1:99999',
  ];
  for (const bad of rejected) {
    assert.throws(() => validateAnalysisUrl(bad), /loopback|http|port|credential|query|fragment|path|invalid/i, `should reject ${bad}`);
  }
});

test('CLI exits with code 2 when --analysis-url is invalid', async () => {
  const result = await new Promise((done) => {
    const proc = spawn(process.execPath, [SERVER_JS, '--analysis-url', 'http://example.com:8000'], {
      cwd: REPO_DIR,
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let stderr = '';
    proc.stderr.on('data', (c) => { stderr += c.toString('utf8'); });
    proc.on('exit', (code) => done({ code, stderr }));
  });
  assert.equal(result.code, 2);
  assert.match(result.stderr, /analysis-url|loopback/i);
});

test('GET /api/analysis/status reports disabled by default and enabled when configured', async () => {
  const disabledRun = await startServer({ dir: DEMO_DIR, port: 0, analysisUrl: null });
  try {
    const res = await fetch(new URL('api/analysis/status', disabledRun.url));
    assert.equal(res.status, 200);
    assert.deepEqual(await res.json(), { enabled: false, url: null });
  } finally {
    await disabledRun.close();
  }

  const enabledRun = await startServer({ dir: DEMO_DIR, port: 0, analysisUrl: 'http://127.0.0.1:18765/' });
  try {
    const res = await fetch(new URL('api/analysis/status', enabledRun.url));
    assert.equal(res.status, 200);
    assert.deepEqual(await res.json(), { enabled: true, url: 'http://127.0.0.1:18765' });
  } finally {
    await enabledRun.close();
  }
});

test('POST /api/analysis/batch returns 503 when disabled, 400 on invalid body, 502 on unreachable upstream, and 200 on proxy round-trip', async () => {
  // 503 when disabled
  const disabledRun = await startServer({ dir: DEMO_DIR, port: 0, analysisUrl: null });
  try {
    const res = await fetch(new URL('api/analysis/batch', disabledRun.url), {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify([{ node_id: 'n1', text: 'hello' }]),
    });
    assert.equal(res.status, 503);
    assert.deepEqual(await res.json(), { error: 'live analysis service is not configured (--analysis-url)' });
  } finally {
    await disabledRun.close();
  }

  // Find a closed loopback port for 502 test
  const closedStub = await startStubServer((_req, res) => { res.end(); });
  const closedUrl = closedStub.url;
  await closedStub.close();

  const unreachableRun = await startServer({ dir: DEMO_DIR, port: 0, analysisUrl: closedUrl });
  try {
    // 400 on invalid / non-array / empty array bodies
    for (const badBody of ['not-json', '{}', '[]', '[123]', '[null]']) {
      const res = await fetch(new URL('api/analysis/batch', unreachableRun.url), {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: badBody,
      });
      assert.equal(res.status, 400, `expected 400 for body ${badBody}`);
    }

    // 502 on unreachable upstream
    const res = await fetch(new URL('api/analysis/batch', unreachableRun.url), {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify([{ node_id: 'n1', text: 'hello', content_hash: await computeNodeHash('hello') }]),
    });
    assert.equal(res.status, 502);
    const body = await res.json();
    assert.equal(typeof body.error, 'string');
  } finally {
    await unreachableRun.close();
  }

  // 200 / 400 / 413 proxy round-trip to local stub
  /** @type {any} */
  let seenUpstream = null;
  let nextStatus = 200;
  const stub = await startStubServer((req, res) => {
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      seenUpstream = {
        method: req.method,
        url: req.url,
        body: JSON.parse(Buffer.concat(chunks).toString('utf8')),
      };
      if (nextStatus === 400) {
        res.writeHead(400, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ error: 'bad batch' }));
        return;
      }
      if (nextStatus === 413) {
        res.writeHead(413, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ error: 'too big' }));
        return;
      }
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({
        results: seenUpstream.body.items.map((it) => ({
          id: it.id,
          result: {
            node_id: it.id,
            content_hash: it.hash,
            signals: [{
              node_id: it.id,
              level: 'paragraph',
              kind: 'redundancy',
              value: { paired_node_id: 'other' },
              confidence: 0.9,
              method_ref: 'stub/v1',
              layer: 'provisional',
              computed_at: '2026-12-25T10:00:00Z',
            }],
          },
        })),
      }));
    });
  });

  const proxyRun = await startServer({ dir: DEMO_DIR, port: 0, analysisUrl: stub.url });
  try {
    const hash = await computeNodeHash('Alpha paragraph.');
    const res = await fetch(new URL('api/analysis/batch', proxyRun.url), {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify([{ node_id: 'p1', text: 'Alpha paragraph.', content_hash: hash, level: 'paragraph', section_id: 'doc' }]),
    });
    assert.equal(res.status, 200);
    const data = await res.json();
    assert.equal(seenUpstream.method, 'POST');
    assert.equal(seenUpstream.url, '/v1/batch');
    assert.equal(seenUpstream.body.items[0].id, 'p1');
    assert.equal(seenUpstream.body.items[0].hash, hash);
    assert.equal(data.results[0].result.signals[0].kind, 'redundancy');

    nextStatus = 400;
    const res400 = await fetch(new URL('api/analysis/batch', proxyRun.url), {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify([{ node_id: 'p1', text: 'x', content_hash: await computeNodeHash('x') }]),
    });
    assert.equal(res400.status, 400);

    nextStatus = 413;
    const res413 = await fetch(new URL('api/analysis/batch', proxyRun.url), {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify([{ node_id: 'p1', text: 'x', content_hash: await computeNodeHash('x') }]),
    });
    assert.equal(res413.status, 413);
  } finally {
    await proxyRun.close();
    await stub.close();
  }
});

test('computeNodeHash and extractBatchItems match service.contract.node_hash and track section_id', async () => {
  const sampleText = 'Überprüfung — UTF-8 text.';
  const expectedHash = createHash('sha256').update(sampleText, 'utf8').digest('hex');
  assert.equal(await computeNodeHash(sampleText), expectedHash);

  const doc = fakeDoc([
    { type: 'paragraph', id: 'p0', text: 'Intro before heading.' },
    { type: 'paragraph', id: 'p-blank', text: '   \n\t  ' },
    { type: 'paragraph', text: 'No id attribute here.' },
    { type: 'heading', id: 'h1', text: 'Methods' },
    { type: 'paragraph', id: 'p1', text: sampleText },
    { type: 'heading', id: 'h2', text: 'Results' },
    { type: 'paragraph', id: 'p2', text: 'Finding two.' },
  ]);

  const items = await extractBatchItems(doc);
  assert.deepEqual(
    items.map(({ node_id, section_id, level, text }) => ({ node_id, section_id, level, text })),
    [
      { node_id: 'p0', section_id: 'doc', level: 'paragraph', text: 'Intro before heading.' },
      { node_id: 'h1', section_id: 'h1', level: 'paragraph', text: 'Methods' },
      { node_id: 'p1', section_id: 'h1', level: 'paragraph', text: sampleText },
      { node_id: 'h2', section_id: 'h2', level: 'paragraph', text: 'Results' },
      { node_id: 'p2', section_id: 'h2', level: 'paragraph', text: 'Finding two.' },
    ],
  );
  assert.equal(items[2].content_hash, expectedHash);
});

test('normalizeAnalysisSignals validates I4 fields and enforces I8 (strips/rejects aggregate score keys)', () => {
  const raw = {
    results: [
      {
        id: 'p1',
        result: {
          node_id: 'p1',
          signals: [
            {
              node_id: 'p1',
              level: 'paragraph',
              kind: 'redundancy',
              value: {
                paired_node_id: 'p2',
                quality_score: 0.99,
                coherence: 0.88,
              },
              confidence: 0.91,
              method_ref: 'rd-fast/d194',
              layer: 'provisional',
              computed_at: '2026-12-25T10:00:00Z',
              overall_quality: 95,
              coherence_score: 0.8,
            },
            // Invalid I4: missing method_ref
            {
              node_id: 'p1',
              level: 'paragraph',
              kind: 'redundancy',
              value: {},
              confidence: 0.5,
              method_ref: '',
              layer: 'provisional',
            },
            // Invalid I4: confidence out of bounds
            {
              node_id: 'p1',
              level: 'paragraph',
              kind: 'redundancy',
              value: {},
              confidence: 1.5,
              method_ref: 'rd-fast/d194',
              layer: 'provisional',
            },
            // Invalid I4: bad layer
            {
              node_id: 'p1',
              level: 'paragraph',
              kind: 'redundancy',
              value: {},
              confidence: 0.7,
              method_ref: 'rd-fast/d194',
              layer: 'guessed',
            },
            // Forbidden I8 kind
            {
              node_id: 'p1',
              level: 'paragraph',
              kind: 'quality_score',
              value: 0.9,
              confidence: 0.9,
              method_ref: 'bad/v1',
              layer: 'provisional',
            },
          ],
        },
      },
    ],
  };

  const signals = normalizeAnalysisSignals(raw);
  assert.equal(signals.length, 1);
  const sig = signals[0];
  assert.equal(sig.node_id, 'p1');
  assert.equal(sig.kind, 'redundancy');
  assert.equal(sig.confidence, 0.91);
  assert.equal(sig.method_ref, 'rd-fast/d194');
  assert.equal(sig.layer, 'provisional');
  assert.deepEqual(sig.value, { paired_node_id: 'p2' });
  const serialized = JSON.stringify(sig).toLowerCase();
  for (const banned of ['quality', 'score', 'coherence']) {
    assert.ok(!serialized.includes(banned), `I8 violation: found ${banned} in ${serialized}`);
  }
});

test('createLiveAnalysisClient debounces, discards stale responses, and isolates errors', async () => {
  // 1. Debounce coalesces rapid schedule() calls into one fetch
  let fetchCount = 0;
  /** @type {any[]} */
  const delivered = [];
  const client1 = createLiveAnalysisClient({
    debounceMs: 30,
    fetchImpl: async () => {
      fetchCount += 1;
      return new Response(JSON.stringify({
        results: [{
          id: 'p1',
          result: {
            node_id: 'p1',
            signals: [{
              node_id: 'p1',
              level: 'paragraph',
              kind: 'redundancy',
              value: { paired_node_id: 'p2' },
              confidence: 0.8,
              method_ref: 'rd/test',
              layer: 'provisional',
            }],
          },
        }],
      }), { status: 200, headers: { 'content-type': 'application/json' } });
    },
    onSignals: (sigs) => delivered.push(sigs),
  });
  const doc = fakeDoc([{ type: 'paragraph', id: 'p1', text: 'One.' }]);
  client1.schedule(doc);
  client1.schedule(doc);
  client1.schedule(doc);
  await new Promise((r) => setTimeout(r, 90));
  assert.equal(fetchCount, 1);
  assert.equal(delivered.length, 1);
  assert.equal(delivered[0].length, 1);

  // 2. Stale earlier response is discarded when newer request starts first
  /** @type {Array<(res: Response) => void>} */
  const resolvers = [];
  /** @type {any[]} */
  const raceDelivered = [];
  const client2 = createLiveAnalysisClient({
    debounceMs: 10,
    fetchImpl: () => new Promise((resolveFetch) => { resolvers.push(resolveFetch); }),
    onSignals: (sigs) => raceDelivered.push(sigs),
  });
  const pFirst = client2.analyzeNow(fakeDoc([{ type: 'paragraph', id: 'p1', text: 'First.' }]));
  // Wait a microtask so extractBatchItems finishes and fetchImpl is invoked
  await new Promise((r) => setTimeout(r, 15));
  const pSecond = client2.analyzeNow(fakeDoc([{ type: 'paragraph', id: 'p1', text: 'Second.' }]));
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(resolvers.length, 2);

  // Resolve second (newer) first
  resolvers[1](new Response(JSON.stringify({
    results: [{
      id: 'p1',
      result: {
        node_id: 'p1',
        signals: [{
          node_id: 'p1',
          level: 'paragraph',
          kind: 'redundancy',
          value: { tag: 'newer' },
          confidence: 0.9,
          method_ref: 'rd/newer',
          layer: 'provisional',
        }],
      },
    }],
  }), { status: 200 }));
  await pSecond;

  // Now resolve first (stale) — must be discarded
  resolvers[0](new Response(JSON.stringify({
    results: [{
      id: 'p1',
      result: {
        node_id: 'p1',
        signals: [{
          node_id: 'p1',
          level: 'paragraph',
          kind: 'redundancy',
          value: { tag: 'stale' },
          confidence: 0.5,
          method_ref: 'rd/stale',
          layer: 'provisional',
        }],
      },
    }],
  }), { status: 200 }));
  await pFirst;

  assert.equal(raceDelivered.length, 1);
  assert.equal(raceDelivered[0][0].method_ref, 'rd/newer');

  // 3. Error isolation: never throws into caller, routes to onError
  /** @type {any[]} */
  const errors = [];
  const client3 = createLiveAnalysisClient({
    fetchImpl: async () => { throw new Error('network down'); },
    onError: (err) => errors.push(err),
  });
  const out = await client3.analyzeNow(doc);
  assert.equal(out, null);
  assert.equal(errors.length, 1);
  assert.match(errors[0].message, /network down/);
});

test('real Python<->Node loopback integration: G-04 redundancy returns with I4, G-01 move gated off (I6), zero I8 score keys', async () => {
  const py = await startPythonAnalysisService();
  const demo = await startServer({ dir: DEMO_DIR, port: 0, analysisUrl: py.url });
  try {
    const statusRes = await fetch(new URL('api/analysis/status', demo.url));
    assert.equal(statusRes.status, 200);
    assert.deepEqual(await statusRes.json(), { enabled: true, url: py.url });

    const doc = fakeDoc([
      { type: 'heading', id: 'sec-1', text: 'Findings' },
      { type: 'paragraph', id: 'p-1', text: 'The sensor recorded a sharp rise in temperature.' },
      { type: 'paragraph', id: 'p-2', text: 'Temperature rose sharply according to the sensor.' },
    ]);
    const items = await extractBatchItems(doc);
    assert.equal(items.length, 3);

    const batchRes = await fetch(new URL('api/analysis/batch', demo.url), {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(items),
    });
    assert.equal(batchRes.status, 200);
    const payload = await batchRes.json();
    const signals = normalizeAnalysisSignals(payload);

    // G-04 passed: redundancy returned with intact I4
    const redundancy = signals.filter((s) => s.kind === 'redundancy');
    assert.equal(redundancy.length, 2);
    for (const sig of redundancy) {
      assert.equal(sig.layer, 'provisional');
      assert.equal(sig.method_ref, 'rd-fast/d194-synthetic');
      assert.equal(typeof sig.confidence, 'number');
      assert.ok(sig.confidence >= 0 && sig.confidence <= 1);
    }

    // G-01 pending: move gated off by default (I6)
    const moves = signals.filter((s) => s.kind === 'move');
    assert.equal(moves.length, 0);

    // Zero forbidden aggregate score keys (I8)
    const serialized = JSON.stringify({ payload, signals }).toLowerCase();
    for (const banned of ['quality', 'score', 'coherence']) {
      assert.ok(!serialized.includes(banned), `I8 violation: found ${banned}`);
    }
  } finally {
    await demo.close();
    await py.close();
  }
});

test('buildPairedObservations deduplicates symmetric pairs deterministically and preserves both full texts', () => {
  const doc = fakeDoc([
    { type: 'heading', id: 'sec1', text: 'Introduction' },
    { type: 'paragraph', id: 'sec1::s0', text: 'Calibration drift remained below two millivolts across four cycles.' },
    { type: 'heading', id: 'sec3', text: 'Discussion' },
    { type: 'paragraph', id: 'sec3::s1', text: 'Across four cycles, calibration drift stayed under two millivolts.' },
  ]);

  const sigAB = {
    node_id: 'sec1::s0',
    level: 'sentence',
    kind: 'redundancy',
    value: {
      other_node_id: 'sec3::s1',
      similarity: 0.9912,
      section_a: 'sec1',
      section_b: 'sec3',
      self_text: 'Calibration drift remained below two millivolts across four cycles.',
      other_text: 'Across four cycles, calibration drift stayed under two millivolts.',
      observation: 'repeated_passage',
    },
    confidence: 0.9912,
    method_ref: 'rd01-d194-cosine',
    layer: /** @type {const} */ ('provisional'),
  };
  const sigBA = {
    node_id: 'sec3::s1',
    level: 'sentence',
    kind: 'redundancy',
    value: {
      other_node_id: 'sec1::s0',
      similarity: 0.9912,
      section_a: 'sec3',
      section_b: 'sec1',
      self_text: 'Across four cycles, calibration drift stayed under two millivolts.',
      other_text: 'Calibration drift remained below two millivolts across four cycles.',
      observation: 'repeated_passage',
    },
    confidence: 0.9912,
    method_ref: 'rd01-d194-cosine',
    layer: /** @type {const} */ ('provisional'),
  };

  const pairsForward = buildPairedObservations([sigAB, sigBA], doc);
  const pairsReverse = buildPairedObservations([sigBA, sigAB], doc);

  assert.equal(pairsForward.length, 1);
  assert.deepEqual(pairsReverse, pairsForward);

  const pair = pairsForward[0];
  assert.equal(pair.kind, 'redundancy');
  assert.equal(pair.observation, 'repeated_passage');
  assert.equal(pair.label, 'Repeated passage');
  assert.equal(pair.meta, 'Repeated passage · cosine 0.99');
  assert.equal(pair.segmentA.nodeId, 'sec1::s0');
  assert.equal(pair.segmentA.sectionLabel, 'Introduction');
  assert.equal(pair.segmentA.text, 'Calibration drift remained below two millivolts across four cycles.');
  assert.equal(pair.segmentB.nodeId, 'sec3::s1');
  assert.equal(pair.segmentB.sectionLabel, 'Discussion');
  assert.equal(pair.segmentB.text, 'Across four cycles, calibration drift stayed under two millivolts.');
});

test('buildPairedObservations resolves segment texts and headings from ProseMirror doc fallback', () => {
  const doc = fakeDoc([
    { type: 'heading', id: 'h-methods', text: 'Methods' },
    { type: 'paragraph', id: 'p-a', text: 'Samples were annealed at six hundred kelvin for two hours.' },
    { type: 'heading', id: 'h-results', text: 'Results' },
    { type: 'paragraph', id: 'p-b', text: 'Each sample underwent two hours of annealing at six hundred kelvin.' },
  ]);

  // Backend sends only other_node_id + similarity (no self_text / other_text / section_a / section_b)
  const signals = [
    {
      node_id: 'p-a',
      level: 'paragraph',
      kind: 'redundancy',
      value: { other_node_id: 'p-b', similarity: 0.94 },
      confidence: 0.94,
      method_ref: 'rd01-d194-cosine',
      layer: /** @type {const} */ ('provisional'),
    },
  ];

  const pairs = buildPairedObservations(signals, doc);
  assert.equal(pairs.length, 1);
  assert.equal(pairs[0].segmentA.sectionLabel, 'Methods');
  assert.equal(pairs[0].segmentA.text, 'Samples were annealed at six hundred kelvin for two hours.');
  assert.equal(pairs[0].segmentB.sectionLabel, 'Results');
  assert.equal(pairs[0].segmentB.text, 'Each sample underwent two hours of annealing at six hundred kelvin.');
  assert.equal(pairs[0].meta, 'Repeated passage · cosine 0.94');
});

test('buildPairedObservations enforces I8 and D-197 strictly objective non-directive labels', () => {
  const doc = fakeDoc([
    { type: 'paragraph', id: 'p1', text: 'First technical statement.' },
    { type: 'paragraph', id: 'p2', text: 'Second technical statement.' },
  ]);
  const signals = [
    {
      node_id: 'p1',
      level: 'paragraph',
      kind: 'consistency',
      value: {
        other_node_id: 'p2',
        observation: 'cuttable_filler_trim_rewrite_quality',
        similarity: 0.88,
      },
      confidence: 0.88,
      method_ref: 'test/d197',
      layer: /** @type {const} */ ('provisional'),
    },
  ];

  const pairs = buildPairedObservations(signals, doc);
  assert.equal(pairs.length, 1);
  const metaBlob = JSON.stringify({
    observation: pairs[0].observation,
    label: pairs[0].label,
    meta: pairs[0].meta,
  }).toLowerCase();
  for (const banned of [
    'quality', 'score', 'coherence', 'correct',
    'filler', 'fluff', 'cuttable', 'trim', 'keep', 'delete', 'remove', 'rewrite',
  ]) {
    assert.ok(!metaBlob.includes(banned), `I8/D-197 violation: found ${banned} in ${metaBlob}`);
  }
});

test('real Python build_live_analysis_service <-> Node server.js loopback round-trip returns D-198 paired texts', async () => {
  const script = `
import json, sys, tempfile
from pathlib import Path
import numpy as np
from analysis.classifier_head import LogisticRegression
from analysis.onnx_export import export_onnx
from service.live_analysis_server import build_live_analysis_service

tmp = tempfile.TemporaryDirectory()
onnx_path = Path(tmp.name) / "tiny.onnx"
rng = np.random.default_rng(7)
labels = ["provide_background_or_context", "report_finding_or_observation", "state_limitation_or_caveat"]
rows, vectors = [], {}
idx_counter = 0
for idx, label in enumerate(labels):
    center = np.zeros(16, dtype=np.float64)
    center[idx] = 1.0
    for _ in range(6):
        nid = f"n{idx_counter}"
        idx_counter += 1
        vec = center + rng.normal(0.0, 0.05, size=16)
        vec = vec / np.linalg.norm(vec)
        rows.append((nid, "doc0", label, "llm_consensus"))
        vectors[nid] = vec.tolist()
model = LogisticRegression(epochs=30, learning_rate=0.5, l2=1e-3, seed=0)
model.fit(rows, vectors)
export_onnx(model, onnx_path)

service, handler = build_live_analysis_service(
    onnx_path=onnx_path,
    embedder="hash-stub",
    device="cpu",
    host="127.0.0.1",
    port=0,
)
service.start()
host, port = service.address
print(json.dumps({"url": f"http://{host}:{port}"}), flush=True)
try:
    sys.stdin.read()
finally:
    service.stop()
    handler.shutdown()
    tmp.cleanup()
`;
  const proc = spawn(PYTHON_BIN, ['-u', '-c', script], {
    cwd: REPO_DIR,
    stdio: ['pipe', 'pipe', 'pipe'],
  });
  let stderr = '';
  proc.stderr.on('data', (chunk) => { stderr += chunk.toString('utf8'); });
  const pyUrl = await new Promise((resolveUrl, rejectUrl) => {
    let buf = '';
    const timer = setTimeout(() => {
      proc.kill('SIGTERM');
      rejectUrl(new Error(`timed out waiting for build_live_analysis_service: ${stderr}`));
    }, 15000);
    proc.stdout.on('data', (chunk) => {
      buf += chunk.toString('utf8');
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
      rejectUrl(new Error(`build_live_analysis_service exited early (${code}): ${stderr}`));
    });
  });

  const demo = await startServer({ dir: DEMO_DIR, port: 0, analysisUrl: pyUrl });
  try {
    const repeated = 'Steady-state calibration drift remained below two millivolts across four cycles.';
    const doc = fakeDoc([
      { type: 'heading', id: 'sec1', text: 'Background' },
      { type: 'paragraph', id: 'sec1::p0', text: repeated },
      { type: 'heading', id: 'sec2', text: 'Apparatus' },
      { type: 'paragraph', id: 'sec2::p0', text: 'Acoustic damping pads isolated floor vibrations below forty hertz.' },
      { type: 'heading', id: 'sec3', text: 'Conclusion' },
      { type: 'paragraph', id: 'sec3::p0', text: repeated },
    ]);
    const items = await extractBatchItems(doc);
    const batchRes = await fetch(new URL('api/analysis/batch', demo.url), {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(items),
    });
    assert.equal(batchRes.status, 200);
    const payload = await batchRes.json();
    const signals = normalizeAnalysisSignals(payload);
    const pairs = buildPairedObservations(signals, doc);

    assert.equal(pairs.length, 1);
    assert.equal(pairs[0].kind, 'redundancy');
    assert.equal(pairs[0].observation, 'repeated_passage');
    assert.equal(pairs[0].label, 'Repeated passage');
    assert.equal(pairs[0].segmentA.nodeId, 'sec1::p0');
    assert.equal(pairs[0].segmentA.sectionLabel, 'Background');
    assert.equal(pairs[0].segmentA.text, repeated);
    assert.equal(pairs[0].segmentB.nodeId, 'sec3::p0');
    assert.equal(pairs[0].segmentB.sectionLabel, 'Conclusion');
    assert.equal(pairs[0].segmentB.text, repeated);

    // G-01 move stays gated off under I6
    assert.equal(signals.filter((s) => s.kind === 'move').length, 0);

    // Verify I8 and D-197 cleanliness on the entire paired output
    const blob = JSON.stringify(pairs).toLowerCase();
    for (const banned of [
      'quality', 'score', 'coherence', 'correct',
      'filler', 'fluff', 'cuttable', 'trim', 'keep', 'delete', 'remove', 'rewrite',
    ]) {
      assert.ok(!blob.includes(banned), `I8/D-197 violation: found ${banned}`);
    }
  } finally {
    await demo.close();
    await new Promise((done) => {
      proc.once('exit', () => done(undefined));
      proc.stdin.end();
      setTimeout(() => { if (proc.exitCode === null) proc.kill('SIGTERM'); }, 1500);
    });
  }
});

test('normalizeAnalysisSignals rejects banned D-197 kind values in addition to I8', () => {
  const raw = {
    results: [
      {
        id: 'p1',
        result: {
          node_id: 'p1',
          signals: [
            {
              node_id: 'p1',
              level: 'paragraph',
              kind: 'filler_flag',
              value: { observation: 'low_concrete_density' },
              confidence: 0.8,
              method_ref: 'bad/d197',
              layer: 'provisional',
            },
            {
              node_id: 'p1',
              level: 'paragraph',
              kind: 'cuttable_text',
              value: { observation: 'low_concrete_density' },
              confidence: 0.8,
              method_ref: 'bad/d197',
              layer: 'provisional',
            },
            {
              node_id: 'p1',
              level: 'paragraph',
              kind: 'contextual_density',
              value: { observation: 'low_concrete_density', word_count: 24 },
              confidence: 0.82,
              method_ref: 'fp/d192',
              layer: 'provisional',
            },
          ],
        },
      },
    ],
  };

  const signals = normalizeAnalysisSignals(raw);
  assert.equal(signals.length, 1);
  assert.equal(signals[0].kind, 'contextual_density');
});

test('buildPairedObservations enriches D-192 P2 cross_section_consistency signals with objective meta', () => {
  const doc = fakeDoc([
    { type: 'heading', id: 'h-intro', text: 'Introduction' },
    { type: 'paragraph', id: 'p-1', text: 'Reactor efficiency reached 12% in 2021 under steady load.' },
    { type: 'heading', id: 'h-res', text: 'Results' },
    { type: 'paragraph', id: 'p-2', text: 'Reactor efficiency reached 18% in 2023 under steady load.' },
    { type: 'heading', id: 'h-disc', text: 'Discussion' },
    { type: 'paragraph', id: 'p-3', text: 'The sensor module never operated above ambient pressure.' },
    { type: 'paragraph', id: 'p-4', text: 'The sensor module operated continuously at 4 bar pressure.' },
  ]);

  const signals = [
    // Reverse order (p-2 -> p-1) to verify deterministic swap of segments & mentions
    {
      node_id: 'p-2',
      level: 'paragraph',
      kind: 'cross_section_consistency',
      value: {
        other_node_id: 'p-1',
        observation: 'quantity_conflict',
        mention_a: '18%',
        mention_b: '12%',
        shared_anchors: ['reactor', 'efficiency', 'load'],
      },
      confidence: 0.91,
      method_ref: 'csc/d192-qty',
      layer: /** @type {const} */ ('provisional'),
    },
    {
      node_id: 'p-1',
      level: 'paragraph',
      kind: 'cross_section_consistency',
      value: {
        other_node_id: 'p-2',
        observation: 'date_conflict',
        mention_a: '2021',
        mention_b: '2023',
        shared_anchors: ['reactor'],
      },
      confidence: 0.89,
      method_ref: 'csc/d192-date',
      layer: /** @type {const} */ ('provisional'),
    },
    {
      node_id: 'p-3',
      level: 'paragraph',
      kind: 'cross_section_consistency',
      value: {
        other_node_id: 'p-4',
        observation: 'factual_contradiction',
        contradiction_prob: 0.934,
        shared_anchors: ['sensor module', 'pressure'],
      },
      confidence: 0.934,
      method_ref: 'csc/d192-nli',
      layer: /** @type {const} */ ('confirmed'),
    },
  ];

  const pairs = buildPairedObservations(signals, doc);
  assert.equal(pairs.length, 3);

  const qty = pairs.find((p) => p.observation === 'quantity_conflict');
  assert.ok(qty);
  assert.equal(qty.segmentA.nodeId, 'p-1');
  assert.equal(qty.segmentA.sectionLabel, 'Introduction');
  assert.equal(qty.segmentB.nodeId, 'p-2');
  assert.equal(qty.segmentB.sectionLabel, 'Results');
  assert.match(qty.meta, /Quantity conflict/);
  assert.match(qty.meta, /12% vs 18%/);
  assert.match(qty.meta, /reactor, efficiency/);

  const date = pairs.find((p) => p.observation === 'date_conflict');
  assert.ok(date);
  assert.equal(date.segmentA.nodeId, 'p-1');
  assert.equal(date.segmentB.nodeId, 'p-2');
  assert.match(date.meta, /Date conflict/);
  assert.match(date.meta, /2021 vs 2023/);

  const fact = pairs.find((p) => p.observation === 'factual_contradiction');
  assert.ok(fact);
  assert.equal(fact.segmentA.nodeId, 'p-3');
  assert.equal(fact.segmentB.nodeId, 'p-4');
  assert.match(fact.meta, /Factual contradiction/);
  assert.match(fact.meta, /p=0\.93/);

  const blob = JSON.stringify(pairs).toLowerCase();
  for (const banned of [
    'quality', 'score', 'coherence', 'correct',
    'filler', 'fluff', 'cuttable', 'trim', 'keep', 'delete', 'remove', 'rewrite',
  ]) {
    assert.ok(!blob.includes(banned), `I8/D-197 violation: found ${banned} in ${blob}`);
  }
});

test('buildDescriptiveObservations extracts D-192 P1 signals in document order and filters I8/D-197 terms', () => {
  const doc = fakeDoc([
    { type: 'heading', id: 'h-1', text: 'Background' },
    { type: 'paragraph', id: 'p-a', text: 'General contextual overview without concrete entities or measurements.' },
    { type: 'heading', id: 'h-2', text: 'Summary' },
    { type: 'paragraph', id: 'p-b', text: 'As noted earlier, the apparatus operated under standard conditions.' },
  ]);

  const signals = [
    // Out of doc order to verify deterministic sorting by doc block order
    {
      node_id: 'p-b',
      level: 'paragraph',
      kind: 'contextual_restatement',
      value: {
        observation: 'contextual_restatement',
        reasons: ['entailed by preceding paragraph', 'cuttable filler sentence', 'rewrite for quality'],
      },
      confidence: 0.87,
      method_ref: 'fp/d192-nli',
      layer: /** @type {const} */ ('confirmed'),
    },
    {
      node_id: 'p-a',
      level: 'paragraph',
      kind: 'contextual_density',
      value: {
        observation: 'low_concrete_density',
        word_count: 24,
        reasons: ['no concrete quantities or named entities', 'fluff paragraph', 'coherence score low'],
      },
      confidence: 0.78,
      method_ref: 'fp/d192-density',
      layer: /** @type {const} */ ('provisional'),
    },
    // Paired signal must NOT appear in descriptive observations
    {
      node_id: 'p-a',
      level: 'paragraph',
      kind: 'redundancy',
      value: { other_node_id: 'p-b', similarity: 0.95, observation: 'repeated_passage' },
      confidence: 0.95,
      method_ref: 'rd/d194',
      layer: /** @type {const} */ ('provisional'),
    },
    // Banned kind must be skipped
    {
      node_id: 'p-a',
      level: 'paragraph',
      kind: 'fluff_detector',
      value: { observation: 'low_concrete_density' },
      confidence: 0.9,
      method_ref: 'bad/d197',
      layer: /** @type {const} */ ('provisional'),
    },
  ];

  const items = buildDescriptiveObservations(signals, doc);
  assert.equal(items.length, 2);

  assert.equal(items[0].nodeId, 'p-a');
  assert.equal(items[0].kind, 'contextual_density');
  assert.equal(items[0].sectionId, 'h-1');
  assert.equal(items[0].sectionLabel, 'Background');
  assert.equal(items[0].text, 'General contextual overview without concrete entities or measurements.');
  assert.equal(items[0].label, 'Low concrete density');
  assert.equal(items[0].meta, 'Low concrete density · 24 words');
  assert.deepEqual(items[0].reasons, ['no concrete quantities or named entities']);
  assert.equal(items[0].confidence, 0.78);
  assert.equal(items[0].methodRef, 'fp/d192-density');
  assert.equal(items[0].layer, 'provisional');

  assert.equal(items[1].nodeId, 'p-b');
  assert.equal(items[1].kind, 'contextual_restatement');
  assert.equal(items[1].sectionId, 'h-2');
  assert.equal(items[1].sectionLabel, 'Summary');
  assert.equal(items[1].label, 'Contextual restatement');
  assert.equal(items[1].meta, 'Contextual restatement');
  assert.deepEqual(items[1].reasons, ['entailed by preceding paragraph']);

  const blob = JSON.stringify(items).toLowerCase();
  for (const banned of [
    'quality', 'score', 'coherence', 'correct',
    'filler', 'fluff', 'cuttable', 'trim', 'keep', 'delete', 'remove', 'rewrite',
  ]) {
    assert.ok(!blob.includes(banned), `I8/D-197 violation: found ${banned} in ${blob}`);
  }
});

test('demo DOM: #descriptive-signals-panel stays hidden by default (I6) and renders XSS-safely when live analysis is enabled', async () => {
  // Run in isolated child process with jsdom so global document/fetch stay clean for other tests.
  const script = `
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { setupDom } from './test/dom.js';

const demoDir = join(process.cwd(), 'demo');
const dataDir = join(process.cwd(), '..', 'examples', 'demo');
const html = readFileSync(join(demoDir, 'index.html'), 'utf8');
const bodyHtml = /<body>([\\s\\S]*)<\\/body>/.exec(html)[1].replace(/<script[\\s\\S]*?<\\/script>/g, '');

const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });

async function bootApp(caseTag, { enabled, batchPayload }) {
  setupDom();
  document.head.innerHTML = '<style id="legend-css"></style>';
  document.body.innerHTML = bodyHtml;
  globalThis.fetch = async (url) => {
    const u = String(url);
    if (u === '/api/analysis/status') return json({ enabled, url: enabled ? 'http://127.0.0.1:9999' : null });
    if (u === '/api/analysis/batch') return json(batchPayload ?? { results: [] });
    if (u === '/api/legend') return json(JSON.parse(readFileSync(join(dataDir, 'legend.json'), 'utf8')));
    if (u === '/api/genre') return json(JSON.parse(readFileSync(join(dataDir, 'genre.json'), 'utf8')));
    if (u === '/api/samples') return json({ samples: ['synthetic-sample-1.md'] });
    if (u === '/api/sample/synthetic-sample-1.md') return new Response(readFileSync(join(dataDir, 'synthetic-sample-1.md'), 'utf8'));
    if (u === '/api/corrections/synthetic-sample-1.md') return json([]);
    return json({ error: 'not found' }, 404);
  };
  const { demoState } = await import('./demo/app.js?' + caseTag);
  for (let i = 0; i < 300 && !demoState.editor; i += 1) await new Promise((r) => setTimeout(r, 10));
  await new Promise((r) => setTimeout(r, 60));
  return demoState;
}

// 1. Default-OFF (I6): panel exists and remains hidden and empty
await bootApp('case=off', { enabled: false });
const descOff = document.getElementById('descriptive-signals-panel');
assert.ok(descOff, '#descriptive-signals-panel must exist in index.html');
assert.equal(descOff.hidden, true, '#descriptive-signals-panel must stay hidden when live analysis is off');
assert.equal(descOff.children.length, 0);

// 2. Enabled with XSS payloads in self_text, other_text, mention_a, reasons, observation
const xssScript = '<script>window.__xss=1</script>';
const xssImg = '<img src=x onerror="window.__xss=2">';
const demoOn = await bootApp('case=on', {
  enabled: true,
  batchPayload: {
    results: [
      {
        id: 'p1',
        result: {
          node_id: 'p1',
          signals: [
            {
              node_id: 'p1',
              level: 'paragraph',
              kind: 'contextual_density',
              value: {
                observation: 'low_concrete_density',
                word_count: 19,
                text: xssScript + ' plain text',
                reasons: [xssImg + ' abstract framing'],
              },
              confidence: 0.81,
              method_ref: 'fp/d192',
              layer: 'provisional',
            },
            {
              node_id: 'p2',
              level: 'paragraph',
              kind: 'contextual_density',
              value: {
                observation: xssScript + ' ' + xssImg,
                word_count: 14,
                text: 'Second descriptive passage.',
              },
              confidence: 0.77,
              method_ref: 'fp/d192',
              layer: 'provisional',
            },
            {
              node_id: 'p1',
              level: 'paragraph',
              kind: 'cross_section_consistency',
              value: {
                other_node_id: 'p2',
                observation: 'quantity_conflict',
                mention_a: xssScript,
                mention_b: '18%',
                self_text: xssImg + ' first passage',
                other_text: xssScript + ' second passage',
                shared_anchors: [xssImg],
              },
              confidence: 0.9,
              method_ref: 'csc/d192',
              layer: 'provisional',
            },
            {
              node_id: 'p2',
              level: 'paragraph',
              kind: 'cross_section_consistency',
              value: {
                other_node_id: 'p3',
                observation: xssImg + ' ' + xssScript,
                mention_a: '2021',
                mention_b: '2023',
                self_text: 'Third passage.',
                other_text: 'Fourth passage.',
              },
              confidence: 0.88,
              method_ref: 'csc/d192',
              layer: 'provisional',
            },
          ],
        },
      },
    ],
  },
});
assert.ok(demoOn.editor);
const descOn = document.getElementById('descriptive-signals-panel');
const pairedOn = document.getElementById('paired-signals-panel');
assert.equal(descOn.hidden, false, '#descriptive-signals-panel must show when descriptive signals arrive');
assert.equal(pairedOn.hidden, false, '#paired-signals-panel must show when paired signals arrive');
assert.equal(descOn.querySelectorAll('script, img').length, 0, 'XSS elements must never be injected into descriptive panel');
assert.equal(pairedOn.querySelectorAll('script, img').length, 0, 'XSS elements must never be injected into paired panel');
assert.ok(descOn.textContent.includes(xssScript), 'XSS payload must render as inert text in descriptive panel');
assert.ok(descOn.textContent.includes(xssImg), 'XSS reason payload must render as inert text in descriptive panel');
assert.ok(descOn.textContent.includes('<script>window. xss=1</script>'), 'XSS observation script payload must render as inert text in descriptive panel');
assert.ok(descOn.textContent.includes('<img src=x onerror="window. xss=2">'), 'XSS observation img payload must render as inert text in descriptive panel');
assert.ok(pairedOn.textContent.includes(xssScript), 'XSS mention/text must render as inert text in paired panel');
assert.ok(pairedOn.textContent.includes(xssImg), 'XSS anchor/text must render as inert text in paired panel');
assert.ok(pairedOn.textContent.includes('<img src=x onerror="window. xss=2"> <script>window. xss=1</script>'), 'XSS observation payload must render as inert text in paired panel');
const card = descOn.querySelector('.descriptive-signal-card');
assert.ok(card, 'descriptive signal card must be rendered');
card.click();
`;
  const result = await new Promise((done) => {
    const proc = spawn(process.execPath, ['--input-type=module', '-e', script], {
      cwd: resolve(REPO_DIR, 'editor'),
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let stderr = '';
    proc.stderr.on('data', (c) => { stderr += c.toString('utf8'); });
    proc.on('exit', (code) => done({ code, stderr }));
  });
  assert.equal(result.code, 0, `jsdom demo test failed:\n${result.stderr}`);
});

/**
 * Export a tiny 16-dim synthetic ONNX classifier in a temp dir for offline hash-stub E2E tests.
 * @returns {Promise<{ tmpDir: string, onnxPath: string, cleanup: () => Promise<void> }>}
 */
async function createTinyOnnxFixture() {
  const script = `
import json, tempfile
from pathlib import Path
import numpy as np
from analysis.classifier_head import LogisticRegression
from analysis.onnx_export import export_onnx

tmp_dir = Path(tempfile.mkdtemp(prefix="ly01-d192-e2e-"))
onnx_path = tmp_dir / "tiny.onnx"
rng = np.random.default_rng(7)
labels = ["provide_background_or_context", "report_finding_or_observation", "state_limitation_or_caveat"]
rows, vectors = [], {}
idx_counter = 0
for idx, label in enumerate(labels):
    center = np.zeros(16, dtype=np.float64)
    center[idx] = 1.0
    for _ in range(6):
        nid = f"n{idx_counter}"
        idx_counter += 1
        vec = center + rng.normal(0.0, 0.05, size=16)
        vec = vec / np.linalg.norm(vec)
        rows.append((nid, "doc0", label, "llm_consensus"))
        vectors[nid] = vec.tolist()
model = LogisticRegression(epochs=30, learning_rate=0.5, l2=1e-3, seed=0)
model.fit(rows, vectors)
export_onnx(model, onnx_path)
print(json.dumps({"tmpDir": str(tmp_dir), "onnxPath": str(onnx_path)}), flush=True)
`;
  const out = await new Promise((resolveOut, rejectOut) => {
    const proc = spawn(PYTHON_BIN, ['-u', '-c', script], {
      cwd: REPO_DIR,
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let stdout = '';
    let stderr = '';
    proc.stdout.on('data', (c) => { stdout += c.toString('utf8'); });
    proc.stderr.on('data', (c) => { stderr += c.toString('utf8'); });
    proc.once('exit', (code) => {
      if (code !== 0) {
        rejectOut(new Error(`failed to create tiny ONNX fixture (${code}): ${stderr}`));
        return;
      }
      try {
        resolveOut(JSON.parse(stdout.trim()));
      } catch (err) {
        rejectOut(err);
      }
    });
  });
  return {
    tmpDir: out.tmpDir,
    onnxPath: out.onnxPath,
    cleanup: () => rm(out.tmpDir, { recursive: true, force: true }),
  };
}

/**
 * Terminate a spawned child process cleanly (SIGTERM then SIGKILL fallback).
 * @param {import('node:child_process').ChildProcess} proc
 */
function stopChildProcess(proc) {
  if (proc.exitCode !== null || proc.signalCode !== null) return Promise.resolve();
  return new Promise((done) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      clearTimeout(killTimer);
      done(undefined);
    };
    proc.once('exit', finish);
    proc.kill('SIGTERM');
    const killTimer = setTimeout(() => {
      if (proc.exitCode === null && proc.signalCode === null) proc.kill('SIGKILL');
      finish();
    }, 3000);
  });
}

/**
 * Spawn real `python -m service.live_analysis_server serve` on 127.0.0.1:0 with `--embedder hash-stub`.
 * @param {string} onnxPath
 * @param {string[]} [extraArgs]
 */
async function startLiveAnalysisCli(onnxPath, extraArgs = []) {
  const args = [
    '-u', '-m', 'service.live_analysis_server', 'serve',
    '--onnx-model', onnxPath,
    '--embedder', 'hash-stub',
    '--device', 'cpu',
    '--host', '127.0.0.1',
    '--port', '0',
    ...extraArgs,
  ];
  const proc = spawn(PYTHON_BIN, args, {
    cwd: REPO_DIR,
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  let stderr = '';
  proc.stderr.on('data', (c) => { stderr += c.toString('utf8'); });
  try {
    const ready = await new Promise((resolveReady, rejectReady) => {
      let buf = '';
      const timer = setTimeout(() => {
        rejectReady(new Error(`timed out waiting for service.live_analysis_server serve: ${stderr}`));
      }, 15000);
      proc.stdout.on('data', (chunk) => {
        buf += chunk.toString('utf8');
        const nl = buf.indexOf('\n');
        if (nl >= 0) {
          clearTimeout(timer);
          try {
            resolveReady(JSON.parse(buf.slice(0, nl)));
          } catch (err) {
            rejectReady(err);
          }
        }
      });
      proc.once('exit', (code) => {
        clearTimeout(timer);
        rejectReady(new Error(`service.live_analysis_server serve exited early (${code}): ${stderr}`));
      });
    });
    return { url: ready.url, ready, close: () => stopChildProcess(proc) };
  } catch (err) {
    await stopChildProcess(proc);
    throw err;
  }
}

/**
 * Spawn real `node editor/demo/server.js --analysis-url <url>` on 127.0.0.1:0.
 * @param {string} analysisUrl
 */
async function startDemoServerCli(analysisUrl) {
  const proc = spawn(
    process.execPath,
    [SERVER_JS, '--dir', DEMO_DIR, '--port', '0', '--analysis-url', analysisUrl],
    { cwd: REPO_DIR, stdio: ['ignore', 'pipe', 'pipe'] },
  );
  let stderr = '';
  proc.stderr.on('data', (c) => { stderr += c.toString('utf8'); });
  try {
    const url = await new Promise((resolveUrl, rejectUrl) => {
      let buf = '';
      const timer = setTimeout(() => {
        rejectUrl(new Error(`timed out waiting for editor/demo/server.js: ${stderr}`));
      }, 15000);
      proc.stdout.on('data', (chunk) => {
        buf += chunk.toString('utf8');
        const match = /^Demo URL:\s*(http:\/\/\S+)\s*$/m.exec(buf);
        if (match) {
          clearTimeout(timer);
          resolveUrl(match[1]);
        }
      });
      proc.once('exit', (code) => {
        clearTimeout(timer);
        rejectUrl(new Error(`editor/demo/server.js exited early (${code}): ${stderr}`));
      });
    });
    return { url, close: () => stopChildProcess(proc) };
  } catch (err) {
    await stopChildProcess(proc);
    throw err;
  }
}

test('real Python live_analysis_server <-> Node server.js E2E loopback for D-192 P1/P2 (I6, D-197, D-198, I8)', async () => {
  const BANNED_I8 = ['quality', 'score', 'coherence', 'correct'];
  const BANNED_D197 = ['filler', 'fluff', 'cuttable', 'trim', 'keep', 'delete', 'remove', 'rewrite'];

  const lowDensityText =
    'It is important to note that this overview provides general context for the discussion that follows in this document.';
  const conflictTextA =
    'Reactor thermal efficiency reached 12% during the 2021 baseline campaign under steady load.';
  const conflictTextB =
    'Reactor thermal efficiency reached 18% during the 2023 baseline campaign under steady load.';
  const repeatedText =
    'Steady-state calibration drift remained below two millivolts across all four thermal cycles.';

  const doc = fakeDoc([
    { type: 'heading', id: 'sec1', text: 'Methods' },
    { type: 'paragraph', id: 'sec1::p0', text: lowDensityText },
    { type: 'paragraph', id: 'sec1::p1', text: conflictTextA },
    { type: 'paragraph', id: 'sec1::p2', text: repeatedText },
    { type: 'heading', id: 'sec2', text: 'Results' },
    { type: 'paragraph', id: 'sec2::p0', text: conflictTextB },
    { type: 'paragraph', id: 'sec2::p1', text: repeatedText },
  ]);
  const items = await extractBatchItems(doc);

  const fixture = await createTinyOnnxFixture();
  try {
    // (a) Default flags (I6): only G-04 redundancy; zero P1/P2/move; zero I8 aggregate score keys.
    const pyDefault = await startLiveAnalysisCli(fixture.onnxPath);
    let nodeDefault = null;
    try {
      nodeDefault = await startDemoServerCli(pyDefault.url);
      const statusRes = await fetch(new URL('api/analysis/status', nodeDefault.url));
      assert.equal(statusRes.status, 200);
      assert.deepEqual(await statusRes.json(), { enabled: true, url: pyDefault.url });

      const batchRes = await fetch(new URL('api/analysis/batch', nodeDefault.url), {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(items),
      });
      assert.equal(batchRes.status, 200);
      const defaultPayload = await batchRes.json();
      const defaultSignals = normalizeAnalysisSignals(defaultPayload);

      assert.equal(defaultSignals.length, 2, 'default flags must emit only symmetric G-04 redundancy pair');
      assert.ok(defaultSignals.every((s) => s.kind === 'redundancy'));
      assert.equal(defaultSignals.filter((s) => s.kind === 'contextual_density').length, 0);
      assert.equal(defaultSignals.filter((s) => s.kind === 'contextual_restatement').length, 0);
      assert.equal(defaultSignals.filter((s) => s.kind === 'cross_section_consistency').length, 0);
      assert.equal(defaultSignals.filter((s) => s.kind === 'move').length, 0);

      const defaultBlob = JSON.stringify({ defaultPayload, defaultSignals }).toLowerCase();
      for (const banned of BANNED_I8) {
        assert.ok(!defaultBlob.includes(banned), `I8 violation in default response: found ${banned}`);
      }
    } finally {
      if (nodeDefault) await nodeDefault.close();
      await pyDefault.close();
    }

    // (b) Opt-in D-192 P1 + P2 (--enable-contextual-density --enable-cross-section-consistency)
    const pyOptIn = await startLiveAnalysisCli(fixture.onnxPath, [
      '--enable-contextual-density',
      '--enable-cross-section-consistency',
    ]);
    let nodeOptIn = null;
    /** @type {any} */
    let optInPayload = null;
    try {
      nodeOptIn = await startDemoServerCli(pyOptIn.url);
      const batchRes = await fetch(new URL('api/analysis/batch', nodeOptIn.url), {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(items),
      });
      assert.equal(batchRes.status, 200);
      optInPayload = await batchRes.json();
    } finally {
      if (nodeOptIn) await nodeOptIn.close();
      await pyOptIn.close();
    }

    // (c) Full pipeline through editor/demo/live-analysis.js & jsdom DOM rendering
    const optInSignals = normalizeAnalysisSignals(optInPayload);
    const kinds = new Set(optInSignals.map((s) => s.kind));
    assert.ok(kinds.has('redundancy'), 'expected G-04 redundancy signals');
    assert.ok(kinds.has('contextual_density'), 'expected D-192 P1 contextual_density signals');
    assert.ok(kinds.has('cross_section_consistency'), 'expected D-192 P2 cross_section_consistency signals');
    assert.equal(optInSignals.filter((s) => s.kind === 'move').length, 0, 'G-01 move must stay gated off under I6');

    const rawBlob = JSON.stringify({ optInPayload, optInSignals }).toLowerCase();
    for (const banned of BANNED_I8) {
      assert.ok(!rawBlob.includes(banned), `I8 violation in opt-in response: found ${banned}`);
    }

    const pairs = buildPairedObservations(optInSignals, doc);
    assert.equal(pairs.length, 3, 'expected redundancy + quantity_conflict + date_conflict pairs');

    const redPair = pairs.find((p) => p.kind === 'redundancy');
    assert.ok(redPair, 'expected redundancy pair');
    assert.equal(redPair.segmentA.nodeId, 'sec1::p2');
    assert.equal(redPair.segmentA.sectionLabel, 'Methods');
    assert.equal(redPair.segmentA.text, repeatedText);
    assert.equal(redPair.segmentB.nodeId, 'sec2::p1');
    assert.equal(redPair.segmentB.sectionLabel, 'Results');
    assert.equal(redPair.segmentB.text, repeatedText);

    const qtyPair = pairs.find((p) => p.kind === 'cross_section_consistency' && p.observation === 'quantity_conflict');
    assert.ok(qtyPair, 'expected quantity_conflict pair');
    assert.equal(qtyPair.segmentA.nodeId, 'sec1::p1');
    assert.equal(qtyPair.segmentA.sectionLabel, 'Methods');
    assert.equal(qtyPair.segmentA.text, conflictTextA);
    assert.equal(qtyPair.segmentB.nodeId, 'sec2::p0');
    assert.equal(qtyPair.segmentB.sectionLabel, 'Results');
    assert.equal(qtyPair.segmentB.text, conflictTextB);
    assert.match(qtyPair.meta, /Quantity conflict/);
    assert.match(qtyPair.meta, /12% vs 18%/);

    const datePair = pairs.find((p) => p.kind === 'cross_section_consistency' && p.observation === 'date_conflict');
    assert.ok(datePair, 'expected date_conflict pair');
    assert.equal(datePair.segmentA.nodeId, 'sec1::p1');
    assert.equal(datePair.segmentA.sectionLabel, 'Methods');
    assert.equal(datePair.segmentA.text, conflictTextA);
    assert.equal(datePair.segmentB.nodeId, 'sec2::p0');
    assert.equal(datePair.segmentB.sectionLabel, 'Results');
    assert.equal(datePair.segmentB.text, conflictTextB);
    assert.match(datePair.meta, /Date conflict/);
    assert.match(datePair.meta, /2021 vs 2023/);

    const descriptives = buildDescriptiveObservations(optInSignals, doc);
    assert.equal(descriptives.length, 1, 'expected one P1 contextual_density observation');
    assert.equal(descriptives[0].nodeId, 'sec1::p0');
    assert.equal(descriptives[0].kind, 'contextual_density');
    assert.equal(descriptives[0].sectionLabel, 'Methods');
    assert.equal(descriptives[0].text, lowDensityText);
    assert.equal(descriptives[0].label, 'Low concrete density');
    assert.match(descriptives[0].meta, /Low concrete density/);

    const uiBlob = JSON.stringify({ pairs, descriptives }).toLowerCase();
    for (const banned of [...BANNED_I8, ...BANNED_D197]) {
      assert.ok(!uiBlob.includes(banned), `I8/D-197 violation in UI observations: found ${banned}`);
    }

    // Render both panels in jsdom via editor/demo/app.js using the real /api/analysis/batch payload
    const domScript = `
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { setupDom } from './test/dom.js';

const batchPayload = JSON.parse(process.env.E2E_BATCH_PAYLOAD);
const demoDir = join(process.cwd(), 'demo');
const dataDir = join(process.cwd(), '..', 'examples', 'demo');
const html = readFileSync(join(demoDir, 'index.html'), 'utf8');
const bodyHtml = /<body>([\\s\\S]*)<\\/body>/.exec(html)[1].replace(/<script[\\s\\S]*?<\\/script>/g, '');
const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });

setupDom();
document.head.innerHTML = '<style id="legend-css"></style>';
document.body.innerHTML = bodyHtml;
globalThis.fetch = async (url) => {
  const u = String(url);
  if (u === '/api/analysis/status') return json({ enabled: true, url: 'http://127.0.0.1:9999' });
  if (u === '/api/analysis/batch') return json(batchPayload);
  if (u === '/api/legend') return json(JSON.parse(readFileSync(join(dataDir, 'legend.json'), 'utf8')));
  if (u === '/api/genre') return json(JSON.parse(readFileSync(join(dataDir, 'genre.json'), 'utf8')));
  if (u === '/api/samples') return json({ samples: ['synthetic-sample-1.md'] });
  if (u === '/api/sample/synthetic-sample-1.md') return new Response(readFileSync(join(dataDir, 'synthetic-sample-1.md'), 'utf8'));
  if (u === '/api/corrections/synthetic-sample-1.md') return json([]);
  return json({ error: 'not found' }, 404);
};

const { demoState } = await import('./demo/app.js?case=d192-e2e');
for (let i = 0; i < 300 && !demoState.editor; i += 1) await new Promise((r) => setTimeout(r, 10));
await new Promise((r) => setTimeout(r, 80));

const paired = document.getElementById('paired-signals-panel');
const desc = document.getElementById('descriptive-signals-panel');
assert.ok(paired && desc, 'both signal panels must exist');
assert.equal(paired.hidden, false, '#paired-signals-panel must be visible');
assert.equal(desc.hidden, false, '#descriptive-signals-panel must be visible');
assert.equal(paired.querySelectorAll('script, img').length, 0);
assert.equal(desc.querySelectorAll('script, img').length, 0);
assert.equal(paired.querySelectorAll('.paired-signal-card').length, 3);
assert.equal(desc.querySelectorAll('.descriptive-signal-card').length, 1);

const pairedText = paired.textContent ?? '';
assert.match(pairedText, /Repeated passage/);
assert.match(pairedText, /Quantity conflict/);
assert.match(pairedText, /12% vs 18%/);
assert.match(pairedText, /Date conflict/);
assert.match(pairedText, /2021 vs 2023/);

const descText = desc.textContent ?? '';
assert.match(descText, /Low concrete density/);

const combined = (pairedText + ' ' + descText).toLowerCase();
for (const banned of ['quality', 'score', 'coherence', 'correct', 'filler', 'fluff', 'cuttable', 'trim', 'keep', 'delete', 'remove', 'rewrite']) {
  assert.ok(!combined.includes(banned), 'I8/D-197 violation in rendered DOM: ' + banned);
}
`;
    const domResult = await new Promise((done) => {
      const proc = spawn(process.execPath, ['--input-type=module', '-e', domScript], {
        cwd: resolve(REPO_DIR, 'editor'),
        env: { ...process.env, E2E_BATCH_PAYLOAD: JSON.stringify(optInPayload) },
        stdio: ['ignore', 'pipe', 'pipe'],
      });
      let stderr = '';
      proc.stderr.on('data', (c) => { stderr += c.toString('utf8'); });
      proc.on('exit', (code) => done({ code, stderr }));
    });
    assert.equal(domResult.code, 0, `jsdom E2E rendering failed:\n${domResult.stderr}`);
  } finally {
    await fixture.cleanup();
  }
});

test('buildDescriptiveObservations handles D-192 P1 section_pacing multi-metric signals without collision', () => {
  const doc = fakeDoc([
    { type: 'heading', id: 'h-methods', text: 'Methods' },
    { type: 'paragraph', id: 'p-m1', text: 'Calibration fixtures were mounted on isolated optical benches.' },
  ]);

  const wordSig = {
    node_id: 'p-m1',
    level: 'section',
    kind: 'section_pacing',
    value: {
      observation: 'section_pacing_envelope',
      section_id: 'h-methods',
      section_type: 'methods',
      metric: 'word_count',
      direction: 'above_envelope',
      observed: 120,
      low_bound: 20,
      high_bound: 80,
      low_quantile: 0.1,
      high_quantile: 0.9,
      n_docs: 12,
      n_sections: 12,
      message: "Section word_count (120) is above corpus p90 (80) for 'methods' (n_docs=12, n_sections=12).",
    },
    confidence: 1.0,
    method_ref: 'fp-pacing/empirical-v1',
    layer: /** @type {const} */ ('provisional'),
  };

  const sentSig = {
    node_id: 'p-m1',
    level: 'section',
    kind: 'section_pacing',
    value: {
      observation: 'section_pacing_envelope',
      section_id: 'h-methods',
      section_type: 'methods',
      metric: 'sentence_count',
      direction: 'below_envelope',
      observed: 1,
      low_bound: 3,
      high_bound: 10,
      low_quantile: 0.1,
      high_quantile: 0.9,
      n_docs: 12,
      n_sections: 12,
      reasons: ["Section sentence_count (1) is below corpus p10 (3) for 'methods' (n_docs=12, n_sections=12)."],
      message: "Section sentence_count (1) is below corpus p10 (3) for 'methods' (n_docs=12, n_sections=12).",
    },
    confidence: 0.95,
    method_ref: 'fp-pacing/empirical-v1',
    layer: /** @type {const} */ ('provisional'),
  };

  const forward = buildDescriptiveObservations([wordSig, sentSig], doc);
  const reverse = buildDescriptiveObservations([sentSig, wordSig], doc);

  assert.equal(forward.length, 2, 'both section_pacing metrics on the same node_id must survive without collision');
  assert.deepEqual(reverse, forward, 'multi-metric section_pacing ordering must be deterministic');

  const [sentObs, wordObs] = forward;
  assert.equal(sentObs.id, 'p-m1:section_pacing:section_pacing_envelope:sentence_count:below_envelope');
  assert.equal(wordObs.id, 'p-m1:section_pacing:section_pacing_envelope:word_count:above_envelope');

  assert.equal(sentObs.kind, 'section_pacing');
  assert.equal(sentObs.label, 'Section pacing');
  assert.equal(sentObs.meta, 'Section pacing · sentence_count below envelope (observed 1 vs 3–10, n=12 docs)');
  assert.deepEqual(sentObs.reasons, [
    "Section sentence_count (1) is below corpus p10 (3) for 'methods' (n_docs=12, n_sections=12).",
  ]);
  assert.equal(sentObs.sectionLabel, 'Methods');
  assert.equal(sentObs.confidence, 0.95);
  assert.equal(sentObs.methodRef, 'fp-pacing/empirical-v1');
  assert.equal(sentObs.layer, 'provisional');

  assert.equal(wordObs.kind, 'section_pacing');
  assert.equal(wordObs.label, 'Section pacing');
  assert.equal(wordObs.meta, 'Section pacing · word_count above envelope (observed 120 vs 20–80, n=12 docs)');
  assert.deepEqual(wordObs.reasons, [
    "Section word_count (120) is above corpus p90 (80) for 'methods' (n_docs=12, n_sections=12).",
  ]);
  assert.equal(wordObs.confidence, 1.0);
  assert.equal(wordObs.methodRef, 'fp-pacing/empirical-v1');
  assert.equal(wordObs.layer, 'provisional');

  const blob = JSON.stringify(forward).toLowerCase();
  for (const banned of [
    'quality', 'score', 'coherence', 'correct',
    'filler', 'fluff', 'cuttable', 'trim', 'keep', 'delete', 'remove', 'rewrite',
  ]) {
    assert.ok(!blob.includes(banned), `I8/D-197 violation: found ${banned} in ${blob}`);
  }
});

test('buildDescriptiveObservations enforces I8 and D-197 fail-closed sanitization on section_pacing fields', () => {
  const doc = fakeDoc([
    { type: 'paragraph', id: 'p-1', text: 'Apparatus operated within nominal thermal limits.' },
  ]);

  const signals = [
    {
      node_id: 'p-1',
      level: 'section',
      kind: 'section_pacing',
      value: {
        observation: 'cuttable_quality_pacing',
        section_type: 'fluff_methods',
        metric: 'coherence_score',
        direction: 'trim_above',
        observed: 95,
        low_bound: 20,
        high_bound: 60,
        n_docs: 8,
        message: 'Rewrite this filler section to improve quality score.',
      },
      confidence: 0.9,
      method_ref: 'fp-pacing/test',
      layer: /** @type {const} */ ('provisional'),
    },
  ];

  const items = buildDescriptiveObservations(signals, doc);
  assert.equal(items.length, 1);
  assert.equal(items[0].observation, 'section_pacing_envelope');
  assert.equal(items[0].label, 'Section pacing');
  assert.deepEqual(items[0].reasons, []);
  assert.equal(items[0].sectionLabel, 'Document');

  const blob = JSON.stringify(items).toLowerCase();
  for (const banned of [
    'quality', 'score', 'coherence', 'correct',
    'filler', 'fluff', 'cuttable', 'trim', 'keep', 'delete', 'remove', 'rewrite',
  ]) {
    assert.ok(!blob.includes(banned), `I8/D-197 violation: found ${banned} in ${blob}`);
  }
});

test('demo DOM: #descriptive-signals-panel renders section_pacing XSS payloads safely via textContent', async () => {
  const script = `
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { setupDom } from './test/dom.js';

const demoDir = join(process.cwd(), 'demo');
const dataDir = join(process.cwd(), '..', 'examples', 'demo');
const html = readFileSync(join(demoDir, 'index.html'), 'utf8');
const bodyHtml = /<body>([\\s\\S]*)<\\/body>/.exec(html)[1].replace(/<script[\\s\\S]*?<\\/script>/g, '');
const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });

const xssScript = '<script>window.__pacingXss=1</script>';
const xssImg = '<img src=x onerror="window.__pacingXss=2">';

setupDom();
document.head.innerHTML = '<style id="legend-css"></style>';
document.body.innerHTML = bodyHtml;
globalThis.fetch = async (url) => {
  const u = String(url);
  if (u === '/api/analysis/status') return json({ enabled: true, url: 'http://127.0.0.1:9999' });
  if (u === '/api/analysis/batch') {
    return json({
      results: [
        {
          id: 'unmatched-sec-node',
          result: {
            node_id: 'unmatched-sec-node',
            signals: [
              {
                node_id: 'unmatched-sec-node',
                level: 'section',
                kind: 'section_pacing',
                value: {
                  observation: 'section_pacing_envelope',
                  section_type: xssImg,
                  metric: 'word_count',
                  direction: 'above_envelope',
                  observed: 140,
                  low_bound: 20,
                  high_bound: 80,
                  n_docs: 9,
                  message: xssScript + ' observed pacing detail',
                },
                confidence: 1.0,
                method_ref: 'fp-pacing/empirical-v1',
                layer: 'provisional',
              },
            ],
          },
        },
      ],
    });
  }
  if (u === '/api/legend') return json(JSON.parse(readFileSync(join(dataDir, 'legend.json'), 'utf8')));
  if (u === '/api/genre') return json(JSON.parse(readFileSync(join(dataDir, 'genre.json'), 'utf8')));
  if (u === '/api/samples') return json({ samples: ['synthetic-sample-1.md'] });
  if (u === '/api/sample/synthetic-sample-1.md') return new Response(readFileSync(join(dataDir, 'synthetic-sample-1.md'), 'utf8'));
  if (u === '/api/corrections/synthetic-sample-1.md') return json([]);
  return json({ error: 'not found' }, 404);
};

const { demoState } = await import('./demo/app.js?case=pacing-xss');
for (let i = 0; i < 300 && !demoState.editor; i += 1) await new Promise((r) => setTimeout(r, 10));
await new Promise((r) => setTimeout(r, 80));

const desc = document.getElementById('descriptive-signals-panel');
assert.ok(desc, '#descriptive-signals-panel must exist');
assert.equal(desc.hidden, false, '#descriptive-signals-panel must show for section_pacing');
assert.equal(desc.querySelectorAll('script, img').length, 0, 'XSS elements must never be injected');
const text = desc.textContent ?? '';
assert.ok(text.includes(xssScript), 'XSS message payload must render as inert text');
assert.ok(text.includes(xssImg), 'XSS section_type payload must render as inert text');
assert.ok(text.includes('Section pacing · word_count above envelope (observed 140 vs 20–80, n=9 docs)'));
`;
  const result = await new Promise((done) => {
    const proc = spawn(process.execPath, ['--input-type=module', '-e', script], {
      cwd: resolve(REPO_DIR, 'editor'),
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let stderr = '';
    proc.stderr.on('data', (c) => { stderr += c.toString('utf8'); });
    proc.on('exit', (code) => done({ code, stderr }));
  });
  assert.equal(result.code, 0, `jsdom section_pacing XSS test failed:\n${result.stderr}`);
});

test('real Python live_analysis_server --enable-section-pacing <-> Node server.js E2E loopback (D-192 P1, I4, I6, I8, D-197)', async () => {
  const BANNED_I8 = ['quality', 'score', 'coherence', 'correct'];
  const BANNED_D197 = ['filler', 'fluff', 'cuttable', 'trim', 'keep', 'delete', 'remove', 'rewrite'];

  const longMethodsParagraph =
    'Each titanium calibration fixture was annealed at six hundred kelvin for four hours before mounting on the granite optical table, '
    + 'after which dual interferometers sampled axial displacement at ten kilohertz across twelve thermal soak intervals while differential '
    + 'pressure transducers logged manifold stability without aliasing across all four instrumentation channels during steady operation.';

  const doc = fakeDoc([
    { type: 'heading', id: 'methods', text: 'Methods' },
    { type: 'paragraph', id: 'methods::p0', text: longMethodsParagraph },
  ]);
  const items = await extractBatchItems(doc);

  const fixture = await createTinyOnnxFixture();
  const envelopePath = resolve(fixture.tmpDir, 'pacing-envelope.json');
  const syntheticEnvelope = {
    schema_version: 1,
    min_support: 5,
    sections: {
      methods: {
        section_type: 'methods',
        n_docs: 12,
        n_sections: 12,
        word_count: {
          count: 12,
          quantiles: { '0.1': 15.0, '0.25': 20.0, '0.5': 25.0, '0.75': 30.0, '0.9': 35.0 },
          min_value: 10.0,
          max_value: 40.0,
        },
        sentence_count: {
          count: 12,
          quantiles: { '0.1': 4.0, '0.25': 5.0, '0.5': 6.0, '0.75': 7.0, '0.9': 9.0 },
          min_value: 3.0,
          max_value: 10.0,
        },
        role_shares: {},
      },
    },
  };
  await writeFile(envelopePath, JSON.stringify(syntheticEnvelope, null, 2), 'utf8');

  try {
    const py = await startLiveAnalysisCli(fixture.onnxPath, [
      '--enable-section-pacing',
      '--pacing-envelope-json',
      envelopePath,
    ]);
    let nodeDemo = null;
    /** @type {any} */
    let batchPayload = null;
    try {
      nodeDemo = await startDemoServerCli(py.url);
      const batchRes = await fetch(new URL('api/analysis/batch', nodeDemo.url), {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(items),
      });
      assert.equal(batchRes.status, 200);
      batchPayload = await batchRes.json();
    } finally {
      if (nodeDemo) await nodeDemo.close();
      await py.close();
    }

    const signals = normalizeAnalysisSignals(batchPayload);
    const pacingSignals = signals.filter((s) => s.kind === 'section_pacing');
    assert.equal(pacingSignals.length, 2, 'expected word_count above_envelope and sentence_count below_envelope signals');
    assert.equal(signals.filter((s) => s.kind === 'move').length, 0, 'G-01 move must stay gated off under I6');

    const descriptives = buildDescriptiveObservations(signals, doc);
    assert.equal(descriptives.length, 2, 'both section_pacing metrics must appear without collision');

    const sentObs = descriptives.find((d) => d.id.includes(':sentence_count:below_envelope'));
    const wordObs = descriptives.find((d) => d.id.includes(':word_count:above_envelope'));
    assert.ok(sentObs, 'expected sentence_count below_envelope observation');
    assert.ok(wordObs, 'expected word_count above_envelope observation');
    assert.match(sentObs.meta, /^Section pacing · sentence_count below envelope \(observed 2 vs 4–9, n=12 docs\)$/);
    assert.match(wordObs.meta, /^Section pacing · word_count above envelope \(observed \d+ vs 15–35, n=12 docs\)$/);
    assert.equal(sentObs.reasons.length, 1);
    assert.equal(wordObs.reasons.length, 1);
    assert.equal(sentObs.layer, 'provisional');
    assert.equal(wordObs.layer, 'provisional');

    const uiBlob = JSON.stringify({ batchPayload, signals, descriptives }).toLowerCase();
    for (const banned of [...BANNED_I8, ...BANNED_D197]) {
      assert.ok(!uiBlob.includes(banned), `I8/D-197 violation in section_pacing E2E: found ${banned}`);
    }

    const domScript = `
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { setupDom } from './test/dom.js';

const batchPayload = JSON.parse(process.env.E2E_PACING_PAYLOAD);
const demoDir = join(process.cwd(), 'demo');
const dataDir = join(process.cwd(), '..', 'examples', 'demo');
const html = readFileSync(join(demoDir, 'index.html'), 'utf8');
const bodyHtml = /<body>([\\s\\S]*)<\\/body>/.exec(html)[1].replace(/<script[\\s\\S]*?<\\/script>/g, '');
const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });

setupDom();
document.head.innerHTML = '<style id="legend-css"></style>';
document.body.innerHTML = bodyHtml;
globalThis.fetch = async (url) => {
  const u = String(url);
  if (u === '/api/analysis/status') return json({ enabled: true, url: 'http://127.0.0.1:9999' });
  if (u === '/api/analysis/batch') return json(batchPayload);
  if (u === '/api/legend') return json(JSON.parse(readFileSync(join(dataDir, 'legend.json'), 'utf8')));
  if (u === '/api/genre') return json(JSON.parse(readFileSync(join(dataDir, 'genre.json'), 'utf8')));
  if (u === '/api/samples') return json({ samples: ['synthetic-sample-1.md'] });
  if (u === '/api/sample/synthetic-sample-1.md') return new Response(readFileSync(join(dataDir, 'synthetic-sample-1.md'), 'utf8'));
  if (u === '/api/corrections/synthetic-sample-1.md') return json([]);
  return json({ error: 'not found' }, 404);
};

const { demoState } = await import('./demo/app.js?case=pacing-e2e');
for (let i = 0; i < 300 && !demoState.editor; i += 1) await new Promise((r) => setTimeout(r, 10));
await new Promise((r) => setTimeout(r, 80));

const desc = document.getElementById('descriptive-signals-panel');
assert.ok(desc, '#descriptive-signals-panel must exist');
assert.equal(desc.hidden, false, '#descriptive-signals-panel must be visible');
assert.equal(desc.querySelectorAll('script, img').length, 0);
assert.equal(desc.querySelectorAll('.descriptive-signal-card').length, 2);

const text = desc.textContent ?? '';
assert.match(text, /Section pacing · sentence_count below envelope/);
assert.match(text, /Section pacing · word_count above envelope/);
const lower = text.toLowerCase();
for (const banned of ['quality', 'score', 'coherence', 'correct', 'filler', 'fluff', 'cuttable', 'trim', 'keep', 'delete', 'remove', 'rewrite']) {
  assert.ok(!lower.includes(banned), 'I8/D-197 violation in rendered DOM: ' + banned);
}
`;
    const domResult = await new Promise((done) => {
      const proc = spawn(process.execPath, ['--input-type=module', '-e', domScript], {
        cwd: resolve(REPO_DIR, 'editor'),
        env: { ...process.env, E2E_PACING_PAYLOAD: JSON.stringify(batchPayload) },
        stdio: ['ignore', 'pipe', 'pipe'],
      });
      let stderr = '';
      proc.stderr.on('data', (c) => { stderr += c.toString('utf8'); });
      proc.on('exit', (code) => done({ code, stderr }));
    });
    assert.equal(domResult.code, 0, `jsdom section_pacing E2E rendering failed:\n${domResult.stderr}`);
  } finally {
    await fixture.cleanup();
  }
});

test('buildDescriptiveObservations handles D-192 P3 source_coverage multi-fact signals without collision', () => {
  const doc = fakeDoc([
    { type: 'heading', id: 'sec1', text: 'Apparatus' },
    { type: 'paragraph', id: 'sec1::p0', text: 'Optical interferometers recorded axial displacement at ten kilohertz.' },
  ]);

  const unaddressedSig = {
    node_id: 'sec1',
    level: 'document',
    kind: 'source_coverage',
    value: {
      observation: 'unaddressed_source_item',
      fact_id: 'fact_02',
      source_id: 'synth-spec-b',
      heading: 'vacuum_integrity',
      best_similarity: 0.124,
      best_match_unit_id: 'sec1::p0',
    },
    confidence: 0.876,
    method_ref: 'sc-embed/v1',
    layer: /** @type {const} */ ('provisional'),
  };

  const partialSig = {
    node_id: 'sec1',
    level: 'document',
    kind: 'source_coverage',
    value: {
      observation: 'partial_source_coverage',
      fact_id: 'fact_03',
      source_id: 'synth-spec-c',
      heading: 'mechanical_envelope',
      best_similarity: 0.448,
      best_match_unit_id: 'sec1::p0',
      reasons: ['related lexical overlap without full coverage'],
    },
    confidence: 0.552,
    method_ref: 'sc-embed/v1',
    layer: /** @type {const} */ ('provisional'),
  };

  const addressedSig = {
    node_id: 'sec1',
    level: 'document',
    kind: 'source_coverage',
    value: {
      observation: 'addressed_source_item',
      fact_id: 'fact_01',
      source_id: 'synth-spec-a',
      heading: 'instrumentation',
      best_similarity: 0.996,
      best_match_unit_id: 'sec1::p0',
    },
    confidence: 0.996,
    method_ref: 'sc-embed/v1',
    layer: /** @type {const} */ ('confirmed'),
  };

  const forward = buildDescriptiveObservations([unaddressedSig, partialSig, addressedSig], doc);
  const reverse = buildDescriptiveObservations([addressedSig, partialSig, unaddressedSig], doc);

  assert.equal(forward.length, 3, 'multiple source_coverage facts on nodes[0].node_id must not collide');
  assert.deepEqual(reverse, forward, 'multi-fact source_coverage ordering must be deterministic');

  const [addressedObs, partialObs, unaddressedObs] = forward;
  assert.equal(addressedObs.id, 'sec1:source_coverage:addressed_source_item:fact_01');
  assert.equal(addressedObs.label, 'Addressed source item');
  assert.equal(
    addressedObs.meta,
    'Addressed source item · fact_01 · source synth-spec-a · instrumentation · best sim 1.00 (sec1::p0)',
  );
  assert.equal(addressedObs.layer, 'confirmed');
  assert.equal(addressedObs.methodRef, 'sc-embed/v1');
  assert.equal(addressedObs.confidence, 0.996);

  assert.equal(partialObs.id, 'sec1:source_coverage:partial_source_coverage:fact_03');
  assert.equal(partialObs.label, 'Partial source coverage');
  assert.equal(
    partialObs.meta,
    'Partial source coverage · fact_03 · source synth-spec-c · mechanical_envelope · best sim 0.45 (sec1::p0)',
  );
  assert.deepEqual(partialObs.reasons, ['related lexical overlap without full coverage']);
  assert.equal(partialObs.layer, 'provisional');
  assert.equal(partialObs.confidence, 0.552);

  assert.equal(unaddressedObs.id, 'sec1:source_coverage:unaddressed_source_item:fact_02');
  assert.equal(unaddressedObs.label, 'Unaddressed source item');
  assert.equal(
    unaddressedObs.meta,
    'Unaddressed source item · fact_02 · source synth-spec-b · vacuum_integrity · best sim 0.12 (sec1::p0)',
  );
  assert.equal(unaddressedObs.reasons.length, 1);
  assert.match(unaddressedObs.reasons[0], /synth-spec-b/);
  assert.match(unaddressedObs.reasons[0], /0\.12/);
  assert.equal(unaddressedObs.layer, 'provisional');
  assert.equal(unaddressedObs.methodRef, 'sc-embed/v1');
  assert.equal(unaddressedObs.confidence, 0.876);

  // Also verify same observation with two distinct fact_ids does not collide
  const unaddressedSigB = {
    ...unaddressedSig,
    value: { ...unaddressedSig.value, fact_id: 'fact_04', source_id: 'synth-spec-d' },
  };
  const sameObsForward = buildDescriptiveObservations([unaddressedSigB, unaddressedSig], doc);
  assert.equal(sameObsForward.length, 2);
  assert.equal(sameObsForward[0].id, 'sec1:source_coverage:unaddressed_source_item:fact_02');
  assert.equal(sameObsForward[1].id, 'sec1:source_coverage:unaddressed_source_item:fact_04');

  // Verify source_coverage absent produces zero change to existing descriptive kinds
  const densityOnly = buildDescriptiveObservations([
    {
      node_id: 'sec1::p0',
      level: 'paragraph',
      kind: 'contextual_density',
      value: { observation: 'low_concrete_density', word_count: 15 },
      confidence: 0.8,
      method_ref: 'fp/v1',
      layer: /** @type {const} */ ('provisional'),
    },
  ], doc);
  assert.equal(densityOnly.length, 1);
  assert.equal(densityOnly[0].id, 'sec1::p0:contextual_density:low_concrete_density');
  assert.equal(densityOnly[0].meta, 'Low concrete density · 15 words');

  const blob = JSON.stringify({ forward, sameObsForward }).toLowerCase();
  for (const banned of [
    'quality', 'score', 'coherence', 'correct',
    'filler', 'fluff', 'cuttable', 'trim', 'keep', 'delete', 'remove', 'rewrite',
  ]) {
    assert.ok(!blob.includes(banned), `I8/D-197 violation: found ${banned} in ${blob}`);
  }
});

test('buildDescriptiveObservations enforces I8 and D-197 fail-closed sanitization on source_coverage fields', () => {
  const doc = fakeDoc([
    { type: 'paragraph', id: 'p-1', text: 'Apparatus operated within nominal thermal limits.' },
  ]);

  const signals = [
    {
      node_id: 'p-1',
      level: 'document',
      kind: 'source_coverage',
      value: {
        observation: 'cuttable_quality_omission',
        fact_id: 'fact_score_bad',
        source_id: 'fluff_spec',
        heading: 'rewrite_heading',
        best_similarity: 0.15,
        best_match_unit_id: 'delete_unit',
        reasons: ['Rewrite to improve coherence score', 'trim filler passage'],
      },
      confidence: 0.85,
      method_ref: 'sc-embed/test',
      layer: /** @type {const} */ ('provisional'),
    },
  ];

  const items = buildDescriptiveObservations(signals, doc);
  assert.equal(items.length, 1);
  assert.equal(items[0].observation, 'unaddressed_source_item');
  assert.equal(items[0].label, 'Unaddressed source item');
  assert.equal(items[0].meta, 'Unaddressed source item · best sim 0.15');
  assert.deepEqual(items[0].reasons, ['best similarity 0.15']);

  const blob = JSON.stringify(items).toLowerCase();
  for (const banned of [
    'quality', 'score', 'coherence', 'correct',
    'filler', 'fluff', 'cuttable', 'trim', 'keep', 'delete', 'remove', 'rewrite',
  ]) {
    assert.ok(!blob.includes(banned), `I8/D-197 violation: found ${banned} in ${blob}`);
  }
});

test('demo DOM: #descriptive-signals-panel renders source_coverage XSS payloads safely via textContent', async () => {
  const script = `
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { setupDom } from './test/dom.js';

const demoDir = join(process.cwd(), 'demo');
const dataDir = join(process.cwd(), '..', 'examples', 'demo');
const html = readFileSync(join(demoDir, 'index.html'), 'utf8');
const bodyHtml = /<body>([\\s\\S]*)<\\/body>/.exec(html)[1].replace(/<script[\\s\\S]*?<\\/script>/g, '');
const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });

const xssImgFact = '<img src=x onerror="window.__scXss=1">';
const xssImgSource = '<img src=x onerror="window.__scXss=2">';
const xssImgHeading = '<img src=x onerror="window.__scXss=3">';
const xssImgObs = '<img src=x onerror="window.__scXss=4">';
const xssImgReason = '<img src=x onerror="window.__scXss=5">';

setupDom();
document.head.innerHTML = '<style id="legend-css"></style>';
document.body.innerHTML = bodyHtml;
globalThis.fetch = async (url) => {
  const u = String(url);
  if (u === '/api/analysis/status') return json({ enabled: true, url: 'http://127.0.0.1:9999' });
  if (u === '/api/analysis/batch') {
    return json({
      results: [
        {
          id: 'doc-node-0',
          result: {
            node_id: 'doc-node-0',
            signals: [
              {
                node_id: 'doc-node-0',
                level: 'document',
                kind: 'source_coverage',
                value: {
                  observation: xssImgObs,
                  fact_id: xssImgFact,
                  source_id: xssImgSource,
                  heading: xssImgHeading,
                  best_similarity: 0.21,
                  best_match_unit_id: 'doc-node-0',
                  reasons: [xssImgReason + ' source detail'],
                },
                confidence: 0.79,
                method_ref: 'sc-embed/v1',
                layer: 'provisional',
              },
            ],
          },
        },
      ],
    });
  }
  if (u === '/api/legend') return json(JSON.parse(readFileSync(join(dataDir, 'legend.json'), 'utf8')));
  if (u === '/api/genre') return json(JSON.parse(readFileSync(join(dataDir, 'genre.json'), 'utf8')));
  if (u === '/api/samples') return json({ samples: ['synthetic-sample-1.md'] });
  if (u === '/api/sample/synthetic-sample-1.md') return new Response(readFileSync(join(dataDir, 'synthetic-sample-1.md'), 'utf8'));
  if (u === '/api/corrections/synthetic-sample-1.md') return json([]);
  return json({ error: 'not found' }, 404);
};

const { demoState } = await import('./demo/app.js?case=source-coverage-xss');
for (let i = 0; i < 300 && !demoState.editor; i += 1) await new Promise((r) => setTimeout(r, 10));
await new Promise((r) => setTimeout(r, 80));

const desc = document.getElementById('descriptive-signals-panel');
assert.ok(desc, '#descriptive-signals-panel must exist');
assert.equal(desc.hidden, false, '#descriptive-signals-panel must show for source_coverage');
assert.equal(desc.querySelectorAll('script, img').length, 0, 'XSS elements must never be injected');
const text = desc.textContent ?? '';
assert.ok(text.includes(xssImgFact), 'XSS fact_id payload must render as inert text');
assert.ok(text.includes(xssImgSource), 'XSS source_id payload must render as inert text');
assert.ok(text.includes(xssImgHeading), 'XSS heading payload must render as inert text');
assert.ok(text.includes('<img src=x onerror="window. scXss=4">'), 'XSS observation payload must render as inert text');
assert.ok(text.includes(xssImgReason), 'XSS reason payload must render as inert text');
`;
  const result = await new Promise((done) => {
    const proc = spawn(process.execPath, ['--input-type=module', '-e', script], {
      cwd: resolve(REPO_DIR, 'editor'),
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let stderr = '';
    proc.stderr.on('data', (c) => { stderr += c.toString('utf8'); });
    proc.on('exit', (code) => done({ code, stderr }));
  });
  assert.equal(result.code, 0, `jsdom source_coverage XSS test failed:\n${result.stderr}`);
});

test('real Python live_analysis_server --enable-source-coverage <-> Node server.js E2E loopback (D-192 P3, I4, I6, I8, D-197)', async () => {
  const BANNED_I8 = ['quality', 'score', 'coherence', 'correct'];
  const BANNED_D197 = ['filler', 'fluff', 'cuttable', 'trim', 'keep', 'delete', 'remove', 'rewrite'];

  const matchedText =
    'Optical interferometers recorded axial displacement at ten kilohertz without aliasing.';
  const doc = fakeDoc([
    { type: 'heading', id: 'sec1', text: 'Instrumentation' },
    { type: 'paragraph', id: 'sec1::p0', text: matchedText },
    { type: 'paragraph', id: 'sec1::p1', text: 'Each titanium fixture was annealed for six hours prior to baseline mounting.' },
  ]);
  const items = await extractBatchItems(doc);

  const fixture = await createTinyOnnxFixture();
  const factsPath = resolve(fixture.tmpDir, 'source-facts.json');
  const syntheticFacts = [
    {
      fact_id: 'fact_01',
      text: matchedText,
      source_id: 'synth-spec-a',
      heading: 'instrumentation',
    },
    {
      fact_id: 'fact_02',
      text: 'Helium mass spectrometry verified vacuum chamber leak rates below ten to the minus nine mbar liters per second.',
      source_id: 'synth-spec-b',
      heading: 'vacuum_integrity',
    },
    {
      fact_id: 'fact_03',
      text: 'Sapphire observation viewports withstood differential hydrostatic loading up to twelve megapascals.',
      source_id: 'synth-spec-c',
      heading: 'mechanical_envelope',
    },
  ];
  await writeFile(factsPath, JSON.stringify(syntheticFacts, null, 2), 'utf8');

  try {
    const py = await startLiveAnalysisCli(fixture.onnxPath, [
      '--enable-source-coverage',
      '--source-facts-json',
      factsPath,
    ]);
    let nodeDemo = null;
    /** @type {any} */
    let batchPayload = null;
    try {
      nodeDemo = await startDemoServerCli(py.url);
      const batchRes = await fetch(new URL('api/analysis/batch', nodeDemo.url), {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(items),
      });
      assert.equal(batchRes.status, 200);
      batchPayload = await batchRes.json();
    } finally {
      if (nodeDemo) await nodeDemo.close();
      await py.close();
    }

    const signals = normalizeAnalysisSignals(batchPayload);
    const covSignals = signals.filter((s) => s.kind === 'source_coverage');
    assert.equal(covSignals.length, 2, 'expected two omitted/partial source_coverage signals (fact_02 and fact_03)');
    assert.equal(signals.filter((s) => s.kind === 'move').length, 0, 'G-01 move must stay gated off under I6');

    const descriptives = buildDescriptiveObservations(signals, doc);
    const covDescriptives = descriptives.filter((d) => d.kind === 'source_coverage');
    assert.equal(covDescriptives.length, 2, 'both source_coverage facts attached to nodes[0].node_id must survive without collision');

    const fact02 = covDescriptives.find((d) => d.id.endsWith(':fact_02'));
    const fact03 = covDescriptives.find((d) => d.id.endsWith(':fact_03'));
    assert.ok(fact02, 'expected descriptive observation for fact_02');
    assert.ok(fact03, 'expected descriptive observation for fact_03');
    assert.ok(['Unaddressed source item', 'Partial source coverage'].includes(fact02.label));
    assert.ok(['Unaddressed source item', 'Partial source coverage'].includes(fact03.label));
    assert.match(fact02.meta, /fact_02 · source synth-spec-b · vacuum_integrity · best sim -?\d+\.\d{2}/);
    assert.match(fact03.meta, /fact_03 · source synth-spec-c · mechanical_envelope · best sim -?\d+\.\d{2}/);
    assert.equal(fact02.layer, 'provisional');
    assert.equal(fact03.layer, 'provisional');
    assert.ok(fact02.methodRef.length > 0 && fact03.methodRef.length > 0);

    const uiBlob = JSON.stringify({ batchPayload, signals, descriptives }).toLowerCase();
    for (const banned of [...BANNED_I8, ...BANNED_D197]) {
      assert.ok(!uiBlob.includes(banned), `I8/D-197 violation in source_coverage E2E: found ${banned}`);
    }

    const domScript = `
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { setupDom } from './test/dom.js';

const batchPayload = JSON.parse(process.env.E2E_SOURCE_COVERAGE_PAYLOAD);
const demoDir = join(process.cwd(), 'demo');
const dataDir = join(process.cwd(), '..', 'examples', 'demo');
const html = readFileSync(join(demoDir, 'index.html'), 'utf8');
const bodyHtml = /<body>([\\s\\S]*)<\\/body>/.exec(html)[1].replace(/<script[\\s\\S]*?<\\/script>/g, '');
const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });

setupDom();
document.head.innerHTML = '<style id="legend-css"></style>';
document.body.innerHTML = bodyHtml;
globalThis.fetch = async (url) => {
  const u = String(url);
  if (u === '/api/analysis/status') return json({ enabled: true, url: 'http://127.0.0.1:9999' });
  if (u === '/api/analysis/batch') return json(batchPayload);
  if (u === '/api/legend') return json(JSON.parse(readFileSync(join(dataDir, 'legend.json'), 'utf8')));
  if (u === '/api/genre') return json(JSON.parse(readFileSync(join(dataDir, 'genre.json'), 'utf8')));
  if (u === '/api/samples') return json({ samples: ['synthetic-sample-1.md'] });
  if (u === '/api/sample/synthetic-sample-1.md') return new Response(readFileSync(join(dataDir, 'synthetic-sample-1.md'), 'utf8'));
  if (u === '/api/corrections/synthetic-sample-1.md') return json([]);
  return json({ error: 'not found' }, 404);
};

const { demoState } = await import('./demo/app.js?case=source-coverage-e2e');
for (let i = 0; i < 300 && !demoState.editor; i += 1) await new Promise((r) => setTimeout(r, 10));
await new Promise((r) => setTimeout(r, 80));

const desc = document.getElementById('descriptive-signals-panel');
assert.ok(desc, '#descriptive-signals-panel must exist');
assert.equal(desc.hidden, false, '#descriptive-signals-panel must be visible');
assert.equal(desc.querySelectorAll('script, img').length, 0);
assert.equal(desc.querySelectorAll('.descriptive-signal-card').length, 2);

const text = desc.textContent ?? '';
assert.match(text, /fact_02 · source synth-spec-b · vacuum_integrity/);
assert.match(text, /fact_03 · source synth-spec-c · mechanical_envelope/);
const lower = text.toLowerCase();
for (const banned of ['quality', 'score', 'coherence', 'correct', 'filler', 'fluff', 'cuttable', 'trim', 'keep', 'delete', 'remove', 'rewrite']) {
  assert.ok(!lower.includes(banned), 'I8/D-197 violation in rendered DOM: ' + banned);
}
`;
    const domResult = await new Promise((done) => {
      const proc = spawn(process.execPath, ['--input-type=module', '-e', domScript], {
        cwd: resolve(REPO_DIR, 'editor'),
        env: { ...process.env, E2E_SOURCE_COVERAGE_PAYLOAD: JSON.stringify(batchPayload) },
        stdio: ['ignore', 'pipe', 'pipe'],
      });
      let stderr = '';
      proc.stderr.on('data', (c) => { stderr += c.toString('utf8'); });
      proc.on('exit', (code) => done({ code, stderr }));
    });
    assert.equal(domResult.code, 0, `jsdom source_coverage E2E rendering failed:\n${domResult.stderr}`);
  } finally {
    await fixture.cleanup();
  }
});

/**
 * Create a temporary synthetic 3-mark ONNX fixture matching `load_mark_onnx_heads` contract
 * (2 MLP candidate heads + 1 logreg baseline head, binary absent/present, 16-dim for hash-stub).
 * Uses `tau_present: 0.01` so multiple marks deterministically fire on the same sentence.
 * @param {string} tmpDir
 */
async function createSyntheticMarksFixture(tmpDir) {
  const script = `
import json, sys
from pathlib import Path
import numpy as np
from analysis.calibration import TemperatureScaling
from analysis.classifier_head import LogisticRegression, MLP
from analysis.onnx_export import export_onnx

tmp_dir = Path(sys.argv[1])
dim = 16

def export_mark(path: Path, *, model_type: str, dir_idx: int, temperature: float):
    rng = np.random.default_rng(200 + dir_idx)
    pos = np.zeros(dim, dtype=np.float64)
    pos[dir_idx % dim] = 1.0
    neg = -pos
    rows, vectors = [], {}
    idx = 0
    for label, center in (("absent", neg), ("present", pos)):
        for _ in range(8):
            nid = f"m{idx}"
            idx += 1
            vec = center + rng.normal(0.0, 0.05, size=dim)
            vec = vec / np.linalg.norm(vec)
            rows.append((nid, "doc0", label, "llm_consensus"))
            vectors[nid] = vec.tolist()
    if model_type == "mlp":
        model = MLP(hidden=8, epochs=30, learning_rate=0.2, l2=1e-3, seed=0)
    else:
        model = LogisticRegression(epochs=30, learning_rate=0.5, l2=1e-3, seed=0)
    model.fit(rows, vectors)
    export_onnx(model, path, calibrator=TemperatureScaling(temperature))
    return path

quant_onnx = export_mark(tmp_dir / "quantified.onnx", model_type="mlp", dir_idx=0, temperature=1.15)
hedged_onnx = export_mark(tmp_dir / "hedged.onnx", model_type="mlp", dir_idx=1, temperature=1.05)
cites_onnx = export_mark(tmp_dir / "cites_source.onnx", model_type="logreg", dir_idx=2, temperature=0.90)

summary = {
    "schema": "ds03-live-mark-distill-run/1",
    "marks": {
        "quantified": {
            "active_source": "candidate",
            "adopted": True,
            "onnx_path": str(quant_onnx),
            "calibration": {"onnx_path": str(quant_onnx), "temperature": 1.15},
            "threshold_tuning": {"tau_present": 0.01},
        },
        "hedged": {
            "active_source": "candidate",
            "adopted": True,
            "onnx_path": str(hedged_onnx),
            "calibration": {"onnx_path": str(hedged_onnx), "temperature": 1.05},
            "threshold_tuning": {"tau_present": 0.01},
        },
        "cites_source": {
            "active_source": "baseline",
            "adopted": False,
            "baseline_onnx_path": str(cites_onnx),
            "calibration": {"onnx_path": str(cites_onnx), "temperature": 0.90},
            "threshold_tuning": {"tau_present": 0.01},
        },
    },
}
summary_path = tmp_dir / "distill_marks_summary.json"
summary_path.write_text(json.dumps(summary), encoding="utf-8")
print(json.dumps({"summaryPath": str(summary_path)}), flush=True)
`;
  const out = await new Promise((resolveOut, rejectOut) => {
    const proc = spawn(PYTHON_BIN, ['-u', '-c', script, tmpDir], {
      cwd: REPO_DIR,
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let stdout = '';
    let stderr = '';
    proc.stdout.on('data', (c) => { stdout += c.toString('utf8'); });
    proc.stderr.on('data', (c) => { stderr += c.toString('utf8'); });
    proc.once('exit', (code) => {
      if (code !== 0) {
        rejectOut(new Error(`failed to create synthetic marks fixture (${code}): ${stderr}`));
        return;
      }
      try {
        resolveOut(JSON.parse(stdout.trim()));
      } catch (err) {
        rejectOut(err);
      }
    });
  });
  return out.summaryPath;
}

test('normalizeAnalysisSignals and buildDescriptiveObservations handle multi-mark signals on one node_id without collision', () => {
  const doc = fakeDoc([
    { type: 'heading', id: 'sec1', text: 'Results' },
    {
      type: 'paragraph',
      id: 'sec1::p0',
      text: 'Thermal drift likely stayed below 1.5 mV across four cycles (Smith et al., 2024).',
    },
  ]);

  const rawBatch = {
    results: [
      {
        id: 'sec1::p0',
        result: {
          node_id: 'sec1::p0',
          signals: [
            {
              node_id: 'sec1::p0',
              level: 'sentence',
              kind: 'mark',
              value: {
                mark: 'quantified',
                present: true,
                prob: 0.9123,
                threshold: 0.5,
                model_kind: 'mlp',
                active_source: 'candidate',
              },
              confidence: 0.9123,
              method_ref: 'ds03-live-marks-onnx-r313',
              layer: 'provisional',
              computed_at: '2026-12-26T00:00:00Z',
            },
            {
              node_id: 'sec1::p0',
              level: 'sentence',
              kind: 'mark',
              value: {
                mark: 'hedged',
                present: true,
                prob: 0.784,
                threshold: 0.45,
                model_kind: 'mlp',
                active_source: 'candidate',
              },
              confidence: 0.784,
              method_ref: 'ds03-live-marks-onnx-r313',
              layer: 'provisional',
              computed_at: '2026-12-26T00:00:00Z',
            },
            {
              node_id: 'sec1::p0',
              level: 'sentence',
              kind: 'mark',
              value: {
                mark: 'cites_source',
                present: true,
                prob: 0.861,
                threshold: 0.55,
                model_kind: 'logreg',
                active_source: 'baseline',
              },
              confidence: 0.861,
              method_ref: 'ds03-live-marks-onnx-r313',
              layer: 'provisional',
              computed_at: '2026-12-26T00:00:00Z',
            },
            // Absent mark must be dropped
            {
              node_id: 'sec1::p0',
              level: 'sentence',
              kind: 'mark',
              value: {
                mark: 'states_own_conclusion',
                present: false,
                prob: 0.12,
                threshold: 0.5,
                model_kind: 'logreg',
                active_source: 'baseline',
              },
              confidence: 0.12,
              method_ref: 'ds03-live-marks-onnx-r313',
              layer: 'provisional',
            },
          ],
        },
      },
    ],
  };

  const normalized = normalizeAnalysisSignals(rawBatch);
  assert.equal(normalized.length, 3, 'normalizeAnalysisSignals must keep all 3 present marks and drop present:false');

  const forward = buildDescriptiveObservations(normalized, doc);
  const reverse = buildDescriptiveObservations([...normalized].reverse(), doc);

  assert.equal(forward.length, 3, 'all 3 distinct marks on sec1::p0 must survive without collision');
  assert.deepEqual(reverse, forward, 'multi-mark ordering on the same node_id must be deterministic');

  const [citesObs, hedgedObs, quantObs] = forward;
  assert.equal(citesObs.id, 'sec1::p0:mark:cites_source');
  assert.equal(citesObs.kind, 'mark');
  assert.equal(citesObs.observation, 'cites_source');
  assert.equal(citesObs.label, 'Cites source');
  assert.equal(citesObs.meta, 'Mark: Cites source · p=0.86 (threshold 0.55) · logreg/baseline');
  assert.equal(citesObs.sectionLabel, 'Results');
  assert.equal(citesObs.confidence, 0.861);
  assert.equal(citesObs.methodRef, 'ds03-live-marks-onnx-r313');
  assert.equal(citesObs.layer, 'provisional');

  assert.equal(hedgedObs.id, 'sec1::p0:mark:hedged');
  assert.equal(hedgedObs.label, 'Hedged');
  assert.equal(hedgedObs.meta, 'Mark: Hedged · p=0.78 (threshold 0.45) · mlp/candidate');
  assert.equal(hedgedObs.confidence, 0.784);
  assert.equal(hedgedObs.methodRef, 'ds03-live-marks-onnx-r313');
  assert.equal(hedgedObs.layer, 'provisional');

  assert.equal(quantObs.id, 'sec1::p0:mark:quantified');
  assert.equal(quantObs.label, 'Quantified');
  assert.equal(quantObs.meta, 'Mark: Quantified · p=0.91 (threshold 0.50) · mlp/candidate');
  assert.equal(quantObs.confidence, 0.9123);
  assert.equal(quantObs.methodRef, 'ds03-live-marks-onnx-r313');
  assert.equal(quantObs.layer, 'provisional');

  // Duplicate (node_id, mark) deduplicates cleanly
  const deduped = buildDescriptiveObservations([...normalized, normalized[0]], doc);
  assert.equal(deduped.length, 3);

  const blob = JSON.stringify({ normalized, forward }).toLowerCase();
  for (const banned of [
    'quality', 'score', 'coherence', 'correct',
    'filler', 'fluff', 'cuttable', 'trim', 'keep', 'delete', 'remove', 'rewrite',
  ]) {
    assert.ok(!blob.includes(banned), `I8/D-197 violation: found ${banned} in ${blob}`);
  }
});

test('normalizeAnalysisSignals and buildDescriptiveObservations enforce I8/D-197 fail-closed sanitization on mark signals', () => {
  const doc = fakeDoc([
    { type: 'paragraph', id: 'p-1', text: 'Apparatus operated within nominal thermal limits.' },
  ]);

  const rawSignals = [
    // Forbidden I8 mark name -> rejected fail-closed
    {
      node_id: 'p-1',
      level: 'sentence',
      kind: 'mark',
      value: {
        mark: 'quality_score_flag',
        present: true,
        prob: 0.9,
        threshold: 0.5,
      },
      confidence: 0.9,
      method_ref: 'ds03-live-marks-onnx-r313',
      layer: /** @type {const} */ ('provisional'),
    },
    // Forbidden D-197 prescriptive mark name -> rejected fail-closed
    {
      node_id: 'p-1',
      level: 'sentence',
      kind: 'mark',
      value: {
        mark: 'cuttable_filler_rewrite',
        present: true,
        prob: 0.85,
        threshold: 0.5,
      },
      confidence: 0.85,
      method_ref: 'ds03-live-marks-onnx-r313',
      layer: /** @type {const} */ ('provisional'),
    },
    // Missing mark name -> rejected fail-closed
    {
      node_id: 'p-1',
      level: 'sentence',
      kind: 'mark',
      value: {
        present: true,
        prob: 0.8,
      },
      confidence: 0.8,
      method_ref: 'ds03-live-marks-onnx-r313',
      layer: /** @type {const} */ ('provisional'),
    },
    // Valid mark with forbidden auxiliary metadata -> valid mark kept, forbidden fields stripped
    {
      node_id: 'p-1',
      level: 'sentence',
      kind: 'mark',
      value: {
        mark: 'hedged',
        present: true,
        prob: 0.76,
        threshold: 0.4,
        observation: 'trim_coherence_score',
        model_kind: 'quality_mlp',
        active_source: 'fluff_candidate',
        reasons: ['Delete this filler sentence to improve quality score'],
        message: 'Rewrite for coherence',
        quality_score: 0.99,
      },
      confidence: 0.76,
      method_ref: 'ds03-live-marks-onnx-r313',
      layer: /** @type {const} */ ('provisional'),
    },
  ];

  const normalized = normalizeAnalysisSignals({ node_id: 'p-1', signals: rawSignals });
  assert.equal(normalized.length, 1, 'normalizeAnalysisSignals must reject forbidden/missing mark names fail-closed');
  assert.equal(/** @type {any} */ (normalized[0].value).mark, 'hedged');

  // Also test buildDescriptiveObservations directly (bypassing normalizeAnalysisSignals)
  const items = buildDescriptiveObservations(rawSignals, doc);
  assert.equal(items.length, 1, 'buildDescriptiveObservations must reject forbidden/missing mark names fail-closed');
  assert.equal(items[0].id, 'p-1:mark:hedged');
  assert.equal(items[0].observation, 'hedged');
  assert.equal(items[0].label, 'Hedged');
  assert.equal(items[0].meta, 'Mark: Hedged · p=0.76 (threshold 0.40)');
  assert.deepEqual(items[0].reasons, []);

  const blob = JSON.stringify(items).toLowerCase();
  for (const banned of [
    'quality', 'score', 'coherence', 'correct',
    'filler', 'fluff', 'cuttable', 'trim', 'keep', 'delete', 'remove', 'rewrite',
  ]) {
    assert.ok(!blob.includes(banned), `I8/D-197 violation: found ${banned} in ${blob}`);
  }
});

test('demo DOM: #descriptive-signals-panel renders mark XSS payloads safely via textContent', async () => {
  const script = `
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { setupDom } from './test/dom.js';

const demoDir = join(process.cwd(), 'demo');
const dataDir = join(process.cwd(), '..', 'examples', 'demo');
const html = readFileSync(join(demoDir, 'index.html'), 'utf8');
const bodyHtml = /<body>([\\s\\S]*)<\\/body>/.exec(html)[1].replace(/<script[\\s\\S]*?<\\/script>/g, '');
const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });

const xssMark = '<img src=x onerror="window.__markXss=1">';
const xssModel = '<script>window.__markXss=2</script>';
const xssSource = '<img src=x onerror="window.__markXss=3">';
const xssReason = '<script>window.__markXss=4</script>';

setupDom();
document.head.innerHTML = '<style id="legend-css"></style>';
document.body.innerHTML = bodyHtml;
globalThis.fetch = async (url) => {
  const u = String(url);
  if (u === '/api/analysis/status') return json({ enabled: true, url: 'http://127.0.0.1:9999' });
  if (u === '/api/analysis/batch') {
    return json({
      results: [
        {
          id: 'doc-node-0',
          result: {
            node_id: 'doc-node-0',
            signals: [
              {
                node_id: 'doc-node-0',
                level: 'sentence',
                kind: 'mark',
                value: {
                  mark: xssMark,
                  present: true,
                  prob: 0.88,
                  threshold: 0.5,
                  model_kind: xssModel,
                  active_source: xssSource,
                  reasons: [xssReason + ' mark detail'],
                },
                confidence: 0.88,
                method_ref: 'ds03-live-marks-onnx-r313',
                layer: 'provisional',
              },
            ],
          },
        },
      ],
    });
  }
  if (u === '/api/legend') return json(JSON.parse(readFileSync(join(dataDir, 'legend.json'), 'utf8')));
  if (u === '/api/genre') return json(JSON.parse(readFileSync(join(dataDir, 'genre.json'), 'utf8')));
  if (u === '/api/samples') return json({ samples: ['synthetic-sample-1.md'] });
  if (u === '/api/sample/synthetic-sample-1.md') return new Response(readFileSync(join(dataDir, 'synthetic-sample-1.md'), 'utf8'));
  if (u === '/api/corrections/synthetic-sample-1.md') return json([]);
  return json({ error: 'not found' }, 404);
};

const { demoState } = await import('./demo/app.js?case=marks-xss');
for (let i = 0; i < 300 && !demoState.editor; i += 1) await new Promise((r) => setTimeout(r, 10));
await new Promise((r) => setTimeout(r, 80));

const desc = document.getElementById('descriptive-signals-panel');
assert.ok(desc, '#descriptive-signals-panel must exist');
assert.equal(desc.hidden, false, '#descriptive-signals-panel must show for mark signals');
assert.equal(desc.querySelectorAll('script, img').length, 0, 'XSS elements must never be injected');
const text = desc.textContent ?? '';
assert.ok(text.includes('<img src=x onerror="window. markXss=1">'), 'XSS mark payload must render as inert text');
assert.ok(text.includes(xssModel), 'XSS model_kind payload must render as inert text');
assert.ok(text.includes(xssSource), 'XSS active_source payload must render as inert text');
assert.ok(text.includes(xssReason), 'XSS reason payload must render as inert text');
`;
  const result = await new Promise((done) => {
    const proc = spawn(process.execPath, ['--input-type=module', '-e', script], {
      cwd: resolve(REPO_DIR, 'editor'),
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let stderr = '';
    proc.stderr.on('data', (c) => { stderr += c.toString('utf8'); });
    proc.on('exit', (code) => done({ code, stderr }));
  });
  assert.equal(result.code, 0, `jsdom mark XSS test failed:\n${result.stderr}`);
});

test('real Python live_analysis_server --enable-marks <-> Node server.js E2E loopback (G-04, DS-03, I4, I6, I8, D-197)', async () => {
  const BANNED_I8 = ['quality', 'score', 'coherence', 'correct'];
  const BANNED_D197 = ['filler', 'fluff', 'cuttable', 'trim', 'keep', 'delete', 'remove', 'rewrite'];

  const doc = fakeDoc([
    { type: 'heading', id: 'sec1', text: 'Measurements' },
    {
      type: 'paragraph',
      id: 'sec1::p0',
      text: 'Interferometer drift likely remained below 2.4 mV across twelve cycles (Keller et al., 2023).',
    },
  ]);
  const items = await extractBatchItems(doc);

  const fixture = await createTinyOnnxFixture();
  const marksSummaryPath = await createSyntheticMarksFixture(fixture.tmpDir);

  try {
    // (a) Default-OFF (--enable-marks omitted): zero mark signals emitted/rendered (I6), move gated off (I6)
    const pyOff = await startLiveAnalysisCli(fixture.onnxPath);
    let nodeOff = null;
    try {
      nodeOff = await startDemoServerCli(pyOff.url);
      const batchRes = await fetch(new URL('api/analysis/batch', nodeOff.url), {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(items),
      });
      assert.equal(batchRes.status, 200);
      const offPayload = await batchRes.json();
      const offSignals = normalizeAnalysisSignals(offPayload);
      assert.equal(offSignals.filter((s) => s.kind === 'mark').length, 0, 'default-OFF must emit zero mark signals (I6)');
      assert.equal(offSignals.filter((s) => s.kind === 'move').length, 0, 'G-01 move must stay gated off (I6)');
      const offDesc = buildDescriptiveObservations(offSignals, doc);
      assert.equal(offDesc.filter((d) => d.kind === 'mark').length, 0, 'default-OFF must render zero mark observations (I6)');
    } finally {
      if (nodeOff) await nodeOff.close();
      await pyOff.close();
    }

    // (b) Opt-in (--enable-marks --marks-summary-json): live mark signals flow end-to-end
    const pyOn = await startLiveAnalysisCli(fixture.onnxPath, [
      '--enable-marks',
      '--marks-summary-json',
      marksSummaryPath,
    ]);
    let nodeOn = null;
    /** @type {any} */
    let onPayload = null;
    try {
      nodeOn = await startDemoServerCli(pyOn.url);
      const batchRes = await fetch(new URL('api/analysis/batch', nodeOn.url), {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(items),
      });
      assert.equal(batchRes.status, 200);
      onPayload = await batchRes.json();
    } finally {
      if (nodeOn) await nodeOn.close();
      await pyOn.close();
    }

    const signals = normalizeAnalysisSignals(onPayload);
    const markSignals = signals.filter((s) => s.kind === 'mark');
    assert.ok(markSignals.length >= 2, `expected multiple live mark signals under --enable-marks, got ${markSignals.length}`);
    assert.equal(signals.filter((s) => s.kind === 'move').length, 0, 'G-01 move must stay gated off under I6');

    const descriptives = buildDescriptiveObservations(signals, doc);
    const markDescriptives = descriptives.filter((d) => d.kind === 'mark');
    assert.equal(
      markDescriptives.length,
      markSignals.length,
      'every distinct (node_id, mark) emitted by Python must survive without collision',
    );

    const p0Marks = markDescriptives.filter((d) => d.nodeId === 'sec1::p0');
    assert.ok(p0Marks.length >= 2, `expected multiple marks on sec1::p0 without collapsing, got ${p0Marks.length}`);
    for (const obs of markDescriptives) {
      assert.equal(obs.layer, 'provisional');
      assert.equal(obs.methodRef, 'ds03-live-marks-onnx-r313');
      assert.ok(obs.confidence >= 0 && obs.confidence <= 1);
      assert.match(obs.id, /^[^:]+(?:::[^:]+)?:mark:[a-z0-9_]+$/);
      assert.match(obs.meta, /^Mark: .+ · p=\d\.\d{2} \(threshold 0\.01\) · (?:mlp\/candidate|logreg\/baseline)$/);
    }

    const uiBlob = JSON.stringify({ onPayload, signals, descriptives }).toLowerCase();
    for (const banned of [...BANNED_I8, ...BANNED_D197]) {
      assert.ok(!uiBlob.includes(banned), `I8/D-197 violation in marks E2E: found ${banned}`);
    }

    const domScript = `
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { setupDom } from './test/dom.js';

const batchPayload = JSON.parse(process.env.E2E_MARKS_PAYLOAD);
const expectedMarkCount = Number(process.env.E2E_MARKS_COUNT);
const demoDir = join(process.cwd(), 'demo');
const dataDir = join(process.cwd(), '..', 'examples', 'demo');
const html = readFileSync(join(demoDir, 'index.html'), 'utf8');
const bodyHtml = /<body>([\\s\\S]*)<\\/body>/.exec(html)[1].replace(/<script[\\s\\S]*?<\\/script>/g, '');
const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });

setupDom();
document.head.innerHTML = '<style id="legend-css"></style>';
document.body.innerHTML = bodyHtml;
globalThis.fetch = async (url) => {
  const u = String(url);
  if (u === '/api/analysis/status') return json({ enabled: true, url: 'http://127.0.0.1:9999' });
  if (u === '/api/analysis/batch') return json(batchPayload);
  if (u === '/api/legend') return json(JSON.parse(readFileSync(join(dataDir, 'legend.json'), 'utf8')));
  if (u === '/api/genre') return json(JSON.parse(readFileSync(join(dataDir, 'genre.json'), 'utf8')));
  if (u === '/api/samples') return json({ samples: ['synthetic-sample-1.md'] });
  if (u === '/api/sample/synthetic-sample-1.md') return new Response(readFileSync(join(dataDir, 'synthetic-sample-1.md'), 'utf8'));
  if (u === '/api/corrections/synthetic-sample-1.md') return json([]);
  return json({ error: 'not found' }, 404);
};

const { demoState } = await import('./demo/app.js?case=marks-e2e');
for (let i = 0; i < 300 && !demoState.editor; i += 1) await new Promise((r) => setTimeout(r, 10));
await new Promise((r) => setTimeout(r, 80));

const desc = document.getElementById('descriptive-signals-panel');
assert.ok(desc, '#descriptive-signals-panel must exist');
assert.equal(desc.hidden, false, '#descriptive-signals-panel must be visible');
assert.equal(desc.querySelectorAll('script, img').length, 0);
assert.equal(desc.querySelectorAll('.descriptive-signal-card').length, expectedMarkCount);

const text = desc.textContent ?? '';
assert.match(text, /Mark: /);
assert.match(text, /threshold 0\\.01/);
const lower = text.toLowerCase();
for (const banned of ['quality', 'score', 'coherence', 'correct', 'filler', 'fluff', 'cuttable', 'trim', 'keep', 'delete', 'remove', 'rewrite']) {
  assert.ok(!lower.includes(banned), 'I8/D-197 violation in rendered DOM: ' + banned);
}
`;
    const domResult = await new Promise((done) => {
      const proc = spawn(process.execPath, ['--input-type=module', '-e', domScript], {
        cwd: resolve(REPO_DIR, 'editor'),
        env: {
          ...process.env,
          E2E_MARKS_PAYLOAD: JSON.stringify(onPayload),
          E2E_MARKS_COUNT: String(markDescriptives.length),
        },
        stdio: ['ignore', 'pipe', 'pipe'],
      });
      let stderr = '';
      proc.stderr.on('data', (c) => { stderr += c.toString('utf8'); });
      proc.on('exit', (code) => done({ code, stderr }));
    });
    assert.equal(domResult.code, 0, `jsdom marks E2E rendering failed:\n${domResult.stderr}`);
  } finally {
    await fixture.cleanup();
  }
});

// R313/A832 (D-197, D-199, DE-06): word-boundary D-197 guard, section_heading, document granularity,
// source_coverage fact_text/best_entailment/top_matches, stw.signal/v2 pair anchors, side-by-side DOM & dual highlight.
test('D-197 word-boundary guard preserves bookkeeping/timekeeping while blocking expanded prescriptive terms', () => {
  const doc = fakeDoc([
    { type: 'paragraph', id: 'p1', text: 'Routine bookkeeping and timekeeping records were logged daily.' },
  ]);

  // Must NOT be falsely stripped
  const allowedSignals = normalizeAnalysisSignals({
    node_id: 'p1',
    signals: [
      {
        node_id: 'p1',
        level: 'paragraph',
        kind: 'contextual_density',
        value: {
          observation: 'bookkeeping_note',
          reasons: ['Routine bookkeeping and timekeeping entries appear here'],
        },
        confidence: 0.72,
        method_ref: 'cd/v2',
        layer: 'provisional',
      },
    ],
  });
  const allowedObs = buildDescriptiveObservations(allowedSignals, doc);
  assert.equal(allowedObs.length, 1);
  assert.equal(allowedObs[0].observation, 'bookkeeping_note');
  assert.deepEqual(allowedObs[0].reasons, ['Routine bookkeeping and timekeeping entries appear here']);

  // Expanded D-197 prescriptive terms MUST be blocked
  const blockedTerms = [
    'bloat', 'bloated', 'verbose', 'verbosity', 'wordy',
    'shorten', 'shortened', 'condense', 'condensed', 'eliminate', 'eliminated',
    'must_fix', 'must-fix', 'must fix',
    'should_cut', 'should-trim', 'should delete', 'should remove', 'should rewrite', 'should shorten',
    'throat_clearing', 'empty_metadiscourse',
  ];
  const blockedSignals = blockedTerms.map((term, idx) => ({
    node_id: 'p1',
    level: 'paragraph',
    kind: 'contextual_density',
    value: {
      observation: 'low_concrete_density',
      reasons: [`Notice ${term} in passage ${idx}`],
    },
    confidence: 0.7,
    method_ref: 'cd/v2',
    layer: /** @type {const} */ ('provisional'),
  }));
  const blockedObs = buildDescriptiveObservations(blockedSignals, doc);
  assert.equal(blockedObs.length, 1);
  assert.deepEqual(blockedObs[0].reasons, [], 'all expanded D-197 prescriptive terms must be stripped from reasons');
});

test('extractBatchItems includes section_heading (empty before any heading, heading text inside sections)', async () => {
  const doc = fakeDoc([
    { type: 'paragraph', id: 'p0', text: 'Lead paragraph before headings.' },
    { type: 'heading', id: 'h1', text: '  Methods  ' },
    { type: 'paragraph', id: 'p1', text: 'Apparatus setup details.' },
    { type: 'heading', id: 'h2', text: 'Results' },
    { type: 'paragraph', id: 'p2', text: 'Observed drift.' },
  ]);
  const items = await extractBatchItems(doc);
  assert.deepEqual(
    items.map(({ node_id, section_id, section_heading }) => ({ node_id, section_id, section_heading })),
    [
      { node_id: 'p0', section_id: 'doc', section_heading: '' },
      { node_id: 'h1', section_id: 'h1', section_heading: 'Methods' },
      { node_id: 'p1', section_id: 'h1', section_heading: 'Methods' },
      { node_id: 'h2', section_id: 'h2', section_heading: 'Results' },
      { node_id: 'p2', section_id: 'h2', section_heading: 'Results' },
    ],
  );
});

test('source_coverage accepts document granularity and preserves fact_text / best_entailment / top_matches over nodes[0].text', async () => {
  const { filterLiveNonMoveSignals } = await import('../demo/live-analysis.js');
  const doc = fakeDoc([
    { type: 'paragraph', id: 'p0', text: 'First document paragraph that must NOT replace source_coverage fact_text.' },
  ]);
  const raw = {
    results: [
      {
        id: 'p0',
        result: {
          node_id: 'p0',
          signals: [
            {
              node_id: 'p0',
              level: 'document',
              kind: 'source_coverage',
              subkind: 'unaddressed_source_item',
              value: {
                observation: 'unaddressed_source_item',
                fact_id: 'src-fact-1',
                source_id: 'field-notes',
                evidence: {
                  fact_text: 'Source note: baseline pressure was 101.3 kPa before calibration.',
                  best_entailment: 0.24,
                  top_matches: [{ node_id: 'p0', similarity: 0.41 }],
                },
              },
              confidence: 0.82,
              method_ref: 'sc/v2',
              layer: 'provisional',
            },
            {
              node_id: 'p0',
              level: 'document',
              kind: 'source_coverage',
              value: {
                observation: 'partial_source_coverage',
                fact_id: 'src-fact-2',
                fact_text: 'Direct value.fact_text: secondary gauge read 98.7 kPa.',
                best_entailment: 0.52,
                top_matches: [{ node_id: 'p0', similarity: 0.68 }],
              },
              confidence: 0.77,
              method_ref: 'sc/v2',
              layer: 'confirmed',
            },
          ],
        },
      },
    ],
  };

  const normalized = normalizeAnalysisSignals(raw);
  assert.equal(normalized.length, 2);
  assert.equal(normalized[0].level, 'document');

  // VALID_GRANULARITIES accepts 'document'
  const filteredDocLevel = filterLiveNonMoveSignals(
    [{
      node_id: 'p0',
      level: 'document',
      kind: 'support',
      overlay: 'support',
      value: { candidates: [] },
      confidence: 0.8,
      method_ref: 'sup/v2',
      layer: 'provisional',
    }],
    { on: true, overlay: 'support', granularity: 'document' },
  );
  assert.equal(filteredDocLevel.length, 1);
  assert.equal(filteredDocLevel[0].level, 'document');

  const desc = buildDescriptiveObservations(normalized, doc);
  assert.equal(desc.length, 2);
  const byFact = new Map(desc.map((d) => [d.id, d]));
  const f1 = byFact.get('p0:source_coverage:unaddressed_source_item:src-fact-1');
  const f2 = byFact.get('p0:source_coverage:partial_source_coverage:src-fact-2');
  assert.ok(f1);
  assert.ok(f2);
  assert.equal(f1.text, 'Source note: baseline pressure was 101.3 kPa before calibration.');
  assert.equal(f1.factText, 'Source note: baseline pressure was 101.3 kPa before calibration.');
  assert.equal(f1.bestEntailment, 0.24);
  assert.deepEqual(f1.topMatches, [{ node_id: 'p0', similarity: 0.41 }]);

  assert.equal(f2.text, 'Direct value.fact_text: secondary gauge read 98.7 kPa.');
  assert.equal(f2.factText, 'Direct value.fact_text: secondary gauge read 98.7 kPa.');
  assert.equal(f2.bestEntailment, 0.52);
  assert.deepEqual(f2.topMatches, [{ node_id: 'p0', similarity: 0.68 }]);
});

test('buildPairedObservations parses stw.signal/v2 value.pair.{anchor_a, anchor_b} with context_text and highlight_span', () => {
  const doc = fakeDoc([
    { type: 'heading', id: 'h-intro', text: 'Introduction' },
    { type: 'paragraph', id: 'p-a', text: 'First sentence. Drift stayed below 2 mV across trials. Closing sentence.' },
    { type: 'heading', id: 'h-disc', text: 'Discussion' },
    { type: 'paragraph', id: 'p-b', text: 'Opening context. Across trials drift stayed below 2 mV. Final remark.' },
  ]);

  const v2SigA = {
    schema: 'stw.signal/v2',
    node_id: 'p-a',
    level: 'sentence',
    kind: 'redundancy',
    subkind: 'repeated_passage',
    value: {
      observation: 'repeated_passage',
      evidence: { similarity: 0.94 },
      pair: {
        anchor_a: {
          node_id: 'p-a',
          section_id: 'h-intro',
          section_heading: 'Introduction',
          context_text: 'First sentence. Drift stayed below 2 mV across trials. Closing sentence.',
          sentence_text: 'Drift stayed below 2 mV across trials.',
          highlight_span: [16, 54],
          mention_span: [35, 39],
        },
        anchor_b: {
          node_id: 'p-b',
          section_id: 'h-disc',
          section_heading: 'Discussion',
          context_text: 'Opening context. Across trials drift stayed below 2 mV. Final remark.',
          sentence_text: 'Across trials drift stayed below 2 mV.',
          highlight_span: [17, 55],
          mention_span: [50, 54],
        },
      },
    },
    confidence: 0.94,
    method_ref: 'rd01/v2',
    layer: /** @type {const} */ ('provisional'),
  };

  const pairs = buildPairedObservations([v2SigA], doc);
  assert.equal(pairs.length, 1);
  const p = pairs[0];
  assert.equal(p.kind, 'redundancy');
  assert.equal(p.observation, 'repeated_passage');
  assert.equal(p.similarity, 0.94);
  assert.equal(p.segmentA.nodeId, 'p-a');
  assert.equal(p.segmentA.sectionLabel, 'Introduction');
  assert.equal(p.segmentA.contextText, 'First sentence. Drift stayed below 2 mV across trials. Closing sentence.');
  assert.equal(p.segmentA.sentenceText, 'Drift stayed below 2 mV across trials.');
  assert.deepEqual(p.segmentA.highlightSpan, [16, 54]);
  assert.deepEqual(p.segmentA.mentionSpan, [35, 39]);

  assert.equal(p.segmentB.nodeId, 'p-b');
  assert.equal(p.segmentB.sectionLabel, 'Discussion');
  assert.equal(p.segmentB.contextText, 'Opening context. Across trials drift stayed below 2 mV. Final remark.');
  assert.deepEqual(p.segmentB.highlightSpan, [17, 55]);
  assert.deepEqual(p.segmentB.mentionSpan, [50, 54]);
});

test('demo DOM: D-199 side-by-side <mark> XSS-safe rendering, dual ProseMirror highlight (0 steps) & source_coverage fact_text', async () => {
  const script = `
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { setupDom } from './test/dom.js';

const demoDir = join(process.cwd(), 'demo');
const dataDir = join(process.cwd(), '..', 'examples', 'demo');
const html = readFileSync(join(demoDir, 'index.html'), 'utf8');
const bodyHtml = /<body>([\\s\\S]*)<\\/body>/.exec(html)[1].replace(/<script[\\s\\S]*?<\\/script>/g, '');
const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });

setupDom();
document.head.innerHTML = '<style id="legend-css"></style>';
document.body.innerHTML = bodyHtml;

let batchCall = 0;
globalThis.fetch = async (url, init) => {
  const u = String(url);
  if (u === '/api/analysis/status') return json({ enabled: true, url: 'http://127.0.0.1:9999' });
  if (u === '/api/analysis/batch') {
    batchCall += 1;
    const reqItems = JSON.parse(String(init?.body ?? '[]'));
    const a = reqItems[0]?.node_id ?? 'n0';
    const b = reqItems[1]?.node_id ?? 'n1';
    const ctxA = 'Prefix text. <img src=x onerror=1> Target sentence A. Suffix text.';
    const ctxB = 'Lead context. <script>alert(1)</script> Target sentence B. Tail.';
    return json({
      results: [
        {
          id: a,
          result: {
            node_id: a,
            signals: [
              {
                schema: 'stw.signal/v2',
                node_id: a,
                level: 'sentence',
                kind: 'redundancy',
                subkind: 'repeated_passage',
                value: {
                  observation: 'repeated_passage',
                  evidence: { similarity: 0.93 },
                  pair: {
                    anchor_a: {
                      node_id: a,
                      section_heading: 'Section One',
                      context_text: ctxA,
                      sentence_text: '<img src=x onerror=1> Target sentence A.',
                      highlight_span: [13, 53],
                    },
                    anchor_b: {
                      node_id: b,
                      section_heading: 'Section Two',
                      context_text: ctxB,
                      sentence_text: '<script>alert(1)</script> Target sentence B.',
                      highlight_span: [14, 58],
                    },
                  },
                },
                confidence: 0.93,
                method_ref: 'rd01/v2',
                layer: 'provisional',
              },
              {
                schema: 'stw.signal/v2',
                node_id: a,
                level: 'document',
                kind: 'source_coverage',
                subkind: 'unaddressed_source_item',
                value: {
                  observation: 'unaddressed_source_item',
                  fact_id: 'f-01',
                  evidence: {
                    fact_text: 'Source fact: thermal soak lasted 45 minutes.',
                    best_entailment: 0.19,
                  },
                },
                confidence: 0.85,
                method_ref: 'sc/v2',
                layer: 'provisional',
              },
            ],
          },
        },
      ],
    });
  }
  if (u === '/api/legend') return json(JSON.parse(readFileSync(join(dataDir, 'legend.json'), 'utf8')));
  if (u === '/api/genre') return json(JSON.parse(readFileSync(join(dataDir, 'genre.json'), 'utf8')));
  if (u === '/api/samples') return json({ samples: ['synthetic-sample-1.md', 'synthetic-sample-2.md'] });
  if (u.startsWith('/api/sample/')) {
    const name = decodeURIComponent(u.slice('/api/sample/'.length));
    return new Response(readFileSync(join(dataDir, name), 'utf8'));
  }
  if (u.startsWith('/api/corrections/')) return json([]);
  return json({ error: 'not found' }, 404);
};

const { demoState } = await import('./demo/app.js?case=d199-paired-highlight');
for (let i = 0; i < 300 && (!demoState.editor || batchCall < 1); i += 1) await new Promise((r) => setTimeout(r, 10));
await new Promise((r) => setTimeout(r, 80));

const panel = document.getElementById('paired-signals-panel');
assert.ok(panel && !panel.hidden, '#paired-signals-panel must be visible');
assert.equal(panel.querySelectorAll('img, script').length, 0, 'ZERO raw HTML injection');
const marks = [...panel.querySelectorAll('mark.paired-signal-mark')];
assert.equal(marks.length, 2, 'both paired columns must render <mark> highlights');
assert.equal(marks[0].textContent, '<img src=x onerror=1> Target sentence A.');
assert.equal(marks[1].textContent, '<script>alert(1)</script> Target sentence B.');

// Dual ProseMirror highlight with 0 doc steps
const view = demoState.editor.view;
const beforeMd = demoState.editor.getMarkdown();
const steps = [];
const origDispatch = view.dispatch.bind(view);
view.dispatch = (tr) => {
  steps.push(tr.steps.length);
  return origDispatch(tr);
};

const card = panel.querySelector('.paired-signal-card');
assert.ok(card);
card.dispatchEvent(new window.MouseEvent('mouseenter', { bubbles: false }));
assert.equal(view.dom.querySelectorAll('.paired-highlight-active').length, 2, 'hover must highlight BOTH paired blocks in ProseMirror');
assert.equal(steps.reduce((x, y) => x + y, 0), 0, 'highlighting must dispatch 0 doc steps');

card.dispatchEvent(new window.MouseEvent('mouseleave', { bubbles: false }));
assert.equal(view.dom.querySelectorAll('.paired-highlight-active').length, 0, 'mouseleave must clear dual highlight');
assert.equal(demoState.editor.getMarkdown(), beforeMd);

// source_coverage card displays value.evidence.fact_text instead of nodes[0].text
const desc = document.getElementById('descriptive-signals-panel');
assert.ok(desc && !desc.hidden);
const descText = desc.querySelector('.descriptive-signal-text')?.textContent ?? '';
assert.equal(descText, 'Source fact: thermal soak lasted 45 minutes.');
`;
  const result = await new Promise((done) => {
    const proc = spawn(process.execPath, ['--input-type=module', '-e', script], {
      cwd: resolve(REPO_DIR, 'editor'),
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let stderr = '';
    proc.stderr.on('data', (c) => { stderr += c.toString('utf8'); });
    proc.on('exit', (code) => done({ code, stderr }));
  });
  assert.equal(result.code, 0, `jsdom D-199 paired context & dual highlight test failed:\n${result.stderr}`);
});

test('real service.live_analysis_server serve (hash-stub + onnx-mlp + D-192) <-> Node server loopback E2E emits canonical stw.signal/v2 with I6/I8/D-197/XSS checks', async () => {
  const workDir = await mkdtemp(join(tmpdir(), 'stw-live-e2e-'));
  const onnxPath = join(workDir, 'tiny.onnx');
  const pacingPath = join(workDir, 'pacing_envelope.json');
  const factsPath = join(workDir, 'source_facts.json');

  // 1. Generate CI-safe synthetic ONNX model, pacing envelope, and source facts in workDir.
  const prepScript = `
import json, sys
from pathlib import Path
import numpy as np
from analysis.classifier_head import LogisticRegression
from analysis.fluff_pacing import SectionProfile, fit_pacing_envelope
from analysis.onnx_export import export_onnx
from service.live_analysis_server import SYNTHETIC_D192_SOURCE_FACTS

onnx_path, pacing_path, facts_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
dim = 16
rng = np.random.default_rng(7)
labels = ["provide_background_or_context", "report_finding_or_observation", "state_limitation_or_caveat"]
rows, vectors = [], {}
idx_counter = 0
for idx, label in enumerate(labels):
    center = np.zeros(dim, dtype=np.float64)
    center[idx] = 1.0
    for _ in range(6):
        nid = f"n{idx_counter}"
        idx_counter += 1
        vec = center + rng.normal(0.0, 0.05, size=dim)
        vec = vec / np.linalg.norm(vec)
        rows.append((nid, "doc0", label, "llm_consensus"))
        vectors[nid] = vec.tolist()
model = LogisticRegression(epochs=40, learning_rate=0.5, l2=1e-3, seed=0)
model.fit(rows, vectors)
export_onnx(model, onnx_path)

env = fit_pacing_envelope([
    SectionProfile(
        doc_id=f"d{i}",
        section_id=f"sec_{stype}",
        section_type=stype,
        word_count=100 + i * 20,
        sentence_count=10 + i,
        role_counts={},
    )
    for stype in ("introduction", "methods", "results", "other")
    for i in range(10)
])
pacing_path.write_text(json.dumps(env.to_dict()), encoding="utf-8")
facts_path.write_text(json.dumps({"facts": list(SYNTHETIC_D192_SOURCE_FACTS)}), encoding="utf-8")
`;
  const prepRes = await new Promise((done) => {
    const p = spawn(PYTHON_BIN, ['-c', prepScript, onnxPath, pacingPath, factsPath], {
      cwd: REPO_DIR,
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let stderr = '';
    p.stderr.on('data', (c) => { stderr += c.toString('utf8'); });
    p.on('exit', (code) => done({ code, stderr }));
  });
  assert.equal(prepRes.code, 0, `prep synthetic fixtures failed:\n${prepRes.stderr}`);

  // 2. Spawn real service.live_analysis_server serve (CI-safe hash-stub + onnx-mlp + all D-192 flags).
  const pyProc = spawn(
    PYTHON_BIN,
    [
      '-u',
      '-m',
      'service.live_analysis_server',
      'serve',
      '--onnx-model',
      onnxPath,
      '--fast-classifier',
      'onnx-mlp',
      '--embedder',
      'hash-stub',
      '--device',
      'cpu',
      '--host',
      '127.0.0.1',
      '--port',
      '0',
      '--enable-contextual-density',
      '--enable-cross-section-consistency',
      '--enable-section-pacing',
      '--pacing-envelope-json',
      pacingPath,
      '--enable-source-coverage',
      '--source-facts-json',
      factsPath,
    ],
    { cwd: REPO_DIR, stdio: ['ignore', 'pipe', 'pipe'] },
  );

  let pyStderr = '';
  pyProc.stderr.on('data', (c) => { pyStderr += c.toString('utf8'); });
  const ready = await new Promise((resolveReady, rejectReady) => {
    let buf = '';
    const timer = setTimeout(() => {
      pyProc.kill('SIGTERM');
      rejectReady(new Error(`timed out waiting for live_analysis_server serve: ${pyStderr}`));
    }, 15000);
    pyProc.stdout.on('data', (chunk) => {
      buf += chunk.toString('utf8');
      const nl = buf.indexOf('\n');
      if (nl >= 0) {
        clearTimeout(timer);
        try {
          resolveReady(JSON.parse(buf.slice(0, nl)));
        } catch (err) {
          rejectReady(err);
        }
      }
    });
    pyProc.once('exit', (code) => {
      clearTimeout(timer);
      rejectReady(new Error(`live_analysis_server exited early (${code}): ${pyStderr}`));
    });
  });

  const demo = await startServer({ dir: DEMO_DIR, port: 0, analysisUrl: ready.url });
  try {
    assert.equal(ready.embedder, 'hash-stub');
    assert.equal(ready.fast_classifier, 'onnx-mlp');
    assert.ok(!ready.enabled_kinds.includes('move'), 'I6: move must be gated OFF by default');

    const rep = 'Steady-state calibration drift remained below two millivolts across all four thermal cycles.';
    const doc = fakeDoc([
      { type: 'heading', id: 'h-intro', text: 'Introduction' },
      { type: 'paragraph', id: 'p-1', text: rep },
      { type: 'paragraph', id: 'p-2', text: 'In this section, we will discuss the general approach in general terms.' },
      { type: 'paragraph', id: 'p-3', text: 'Optical interferometers recorded axial displacement at ten kilohertz without aliasing.' },
      { type: 'heading', id: 'h-methods', text: 'Methods' },
      { type: 'paragraph', id: 'p-4', text: 'The cooling manifold pressure drop measured 18.5 kPa during steady-state operation.' },
      { type: 'paragraph', id: 'p-5', text: 'Acoustic damping pads isolated floor vibrations below forty hertz during acquisition.' },
      { type: 'heading', id: 'h-results', text: 'Results' },
      { type: 'paragraph', id: 'p-6', text: 'The cooling manifold pressure drop measured 31.2 kPa during steady-state operation.' },
      { type: 'paragraph', id: 'p-7', text: rep },
      { type: 'paragraph', id: 'p-8', text: '<img src=x onerror=1> Post-run inspection confirmed zero delamination along ceramic seams.' },
    ]);

    const items = await extractBatchItems(doc);
    assert.equal(items.find((it) => it.node_id === 'p-4')?.section_heading, 'Methods');
    assert.equal(items.find((it) => it.node_id === 'p-6')?.section_heading, 'Results');

    const batchRes = await fetch(new URL('api/analysis/batch', demo.url), {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(items),
    });
    assert.equal(batchRes.status, 200);
    const payload = await batchRes.json();

    const rawSignals = payload.results.flatMap((entry) => entry?.result?.signals ?? []);
    assert.ok(rawSignals.length > 0, 'expected live signals from /v1/batch');

    // I6: 0 move signals emitted
    assert.equal(rawSignals.filter((s) => s.kind === 'move').length, 0, 'I6: 0 move signals emitted');

    // Canonical stw.signal/v2 fields on all v2 kinds
    const v2Kinds = new Set([
      'redundancy',
      'contextual_density',
      'cross_section_consistency',
      'section_pacing',
      'source_coverage',
    ]);
    const emittedV2Kinds = new Set();
    for (const sig of rawSignals) {
      if (v2Kinds.has(sig.kind)) {
        emittedV2Kinds.add(sig.kind);
        assert.equal(sig.schema, 'stw.signal/v2', `expected stw.signal/v2 schema on ${sig.kind}`);
      }
    }
    for (const expectedKind of v2Kinds) {
      assert.ok(emittedV2Kinds.has(expectedKind), `expected live server to emit ${expectedKind}`);
    }

    // cross_section_consistency carries value.pair.{anchor_a, anchor_b} with context_text, highlight_span & section_heading
    const cscSigs = rawSignals.filter((s) => s.kind === 'cross_section_consistency');
    assert.ok(cscSigs.length >= 2, 'expected symmetric cross_section_consistency pair');
    for (const sig of cscSigs) {
      const pair = sig.value?.pair;
      assert.ok(pair?.anchor_a && pair?.anchor_b, 'expected value.pair.{anchor_a, anchor_b}');
      assert.ok(typeof pair.anchor_a.context_text === 'string' && pair.anchor_a.context_text.length > 0);
      assert.ok(typeof pair.anchor_b.context_text === 'string' && pair.anchor_b.context_text.length > 0);
      assert.equal(pair.anchor_a.highlight_span?.length, 2);
      assert.equal(pair.anchor_b.highlight_span?.length, 2);
      const headings = new Set([pair.anchor_a.section_heading, pair.anchor_b.section_heading]);
      assert.ok(headings.has('Methods') && headings.has('Results'), `expected Methods/Results headings, got ${[...headings]}`);
    }

    // source_coverage carries non-empty fact_text
    const scSigs = rawSignals.filter((s) => s.kind === 'source_coverage');
    assert.ok(scSigs.length >= 1, 'expected source_coverage signals');
    for (const sig of scSigs) {
      const factText = sig.value?.evidence?.fact_text || sig.value?.fact_text || '';
      assert.ok(factText.length > 0, 'expected non-empty fact_text on source_coverage');
    }

    // live-analysis.js consumes the real server payload cleanly with 0 I8/D-197 violations
    const normalized = normalizeAnalysisSignals(payload);
    assert.equal(normalized.filter((s) => s.kind === 'move').length, 0);

    const paired = buildPairedObservations(normalized, doc);
    assert.ok(paired.some((p) => p.kind === 'redundancy'), 'paired observations must include redundancy');
    assert.ok(paired.some((p) => p.kind === 'cross_section_consistency'), 'paired observations must include cross_section_consistency');
    const cscPair = paired.find((p) => p.kind === 'cross_section_consistency');
    assert.ok(cscPair);
    assert.ok(cscPair.segmentA.contextText && cscPair.segmentB.contextText);
    assert.equal(cscPair.segmentA.highlightSpan?.length, 2);
    assert.equal(cscPair.segmentB.highlightSpan?.length, 2);
    assert.deepEqual(
      new Set([cscPair.segmentA.sectionLabel, cscPair.segmentB.sectionLabel]),
      new Set(['Methods', 'Results']),
    );

    const descriptive = buildDescriptiveObservations(normalized, doc);
    assert.ok(descriptive.some((d) => d.kind === 'contextual_density'), 'descriptive must include contextual_density');
    assert.ok(descriptive.some((d) => d.kind === 'section_pacing'), 'descriptive must include section_pacing');
    const scDesc = descriptive.filter((d) => d.kind === 'source_coverage');
    assert.ok(scDesc.length >= 1, 'descriptive must include source_coverage');
    for (const item of scDesc) {
      assert.ok(item.factText && item.factText.length > 0, 'descriptive source_coverage must preserve factText');
    }

    // 0 I8/D-197 forbidden words across labels, observations, meta, and reasons
    const bannedTerms = [
      'quality', 'score', 'coherence', 'bloat', 'verbose', 'wordy', 'fluff',
      'filler', 'cuttable', 'must_fix', 'should_cut', 'delete', 'remove', 'rewrite',
    ];
    const checkStrings = [
      ...paired.flatMap((p) => [p.kind, p.observation, p.label, p.meta]),
      ...descriptive.flatMap((d) => [d.kind, d.observation, d.label, d.meta, ...(d.reasons ?? [])]),
    ].join(' ').toLowerCase();
    for (const term of bannedTerms) {
      assert.ok(!checkStrings.includes(term), `I8/D-197 violation: found ${term} in rendered metadata`);
    }
  } finally {
    await demo.close();
    await new Promise((done) => {
      if (pyProc.exitCode !== null) return done(undefined);
      pyProc.once('exit', () => done(undefined));
      pyProc.kill('SIGTERM');
      setTimeout(() => { if (pyProc.exitCode === null) pyProc.kill('SIGKILL'); }, 2000);
    });
    await rm(workDir, { recursive: true, force: true });
  }
});

test('AP-05 /api/analysis/debug proxy: 503 unconfigured, 405 non-GET, 200 loopback, 502 upstream failure', async () => {
  // 1. Unconfigured demo server -> 503
  const demoOff = await startServer({ dir: DEMO_DIR, port: 0 });
  try {
    const res503 = await fetch(new URL('api/analysis/debug', demoOff.url));
    assert.equal(res503.status, 503);
    const body503 = await res503.json();
    assert.match(body503.error, /not configured/i);

    const res405 = await fetch(new URL('api/analysis/debug', demoOff.url), { method: 'POST', body: '{}' });
    assert.equal(res405.status, 405);
  } finally {
    await demoOff.close();
  }

  // 2. Configured demo server -> 200 on healthy upstream /v1/debug, 502 on upstream 500
  let failUpstream = false;
  const stub = await startStubServer((req, res) => {
    if (req.method === 'GET' && req.url === '/v1/debug') {
      if (failUpstream) {
        res.writeHead(500, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ error: 'debug handler failed' }));
        return;
      }
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({
        caches: [],
        latency: [],
        disagreement: [],
        gates: {
          passed_count: 1,
          total_gates: 1,
          results_dir_present: true,
          note: 'stub snapshot',
          violations: [],
          gates: [{ gate: 'G-04', result_exists: true, passed: true, verdict: 'passed', bound_signals: ['redundancy'], bound_flags: ['redundancy'] }],
          flags: [{ name: 'redundancy', gates: ['G-04'], enabled: true, source: 'signal_flags', reason: '', compliant: true }],
        },
      }));
      return;
    }
    res.writeHead(404, { 'content-type': 'application/json' });
    res.end(JSON.stringify({ error: 'not found' }));
  });

  const demoOn = await startServer({ dir: DEMO_DIR, port: 0, analysisUrl: stub.url });
  try {
    const res200 = await fetch(new URL('api/analysis/debug', demoOn.url));
    assert.equal(res200.status, 200);
    const payload = await res200.json();
    validateDebugPanel(payload);
    assert.equal(payload.gates.passed_count, 1);

    failUpstream = true;
    const res502 = await fetch(new URL('api/analysis/debug', demoOn.url));
    assert.equal(res502.status, 502);
  } finally {
    await demoOn.close();
    await stub.close();
  }

  // 3. Unreachable upstream (closed port) -> 502
  const demoDead = await startServer({ dir: DEMO_DIR, port: 0, analysisUrl: stub.url });
  try {
    const resDead = await fetch(new URL('api/analysis/debug', demoDead.url));
    assert.equal(resDead.status, 502);
  } finally {
    await demoDead.close();
  }
});

test('AP-05 / CE-03 loopback E2E: Python live_analysis_server <-> Node /api/analysis/debug <-> collapsible panel', async () => {
  const workDir = await mkdtemp(join(tmpdir(), 'stw-ap05-debug-e2e-'));
  /** @type {import('node:child_process').ChildProcess | null} */
  let pyProc = null;
  /** @type {Awaited<ReturnType<typeof startServer>> | null} */
  let demo = null;

  try {
    const onnxPath = join(workDir, 'tiny.onnx');
    const prepScript = `
import sys
from pathlib import Path
import numpy as np
from analysis.classifier_head import LogisticRegression
from analysis.onnx_export import export_onnx

onnx_path = Path(sys.argv[1])
rng = np.random.default_rng(7)
dim = 16
labels = ["provide_background_or_context", "report_finding_or_observation", "state_limitation_or_caveat"]
rows, vectors = [], {}
idx_counter = 0
for idx, label in enumerate(labels):
    center = np.zeros(dim, dtype=np.float64)
    center[idx] = 1.0
    for _ in range(6):
        nid = f"n{idx_counter}"
        idx_counter += 1
        vec = center + rng.normal(0.0, 0.05, size=dim)
        vec = vec / np.linalg.norm(vec)
        rows.append((nid, "doc0", label, "llm_consensus"))
        vectors[nid] = vec.tolist()
model = LogisticRegression(epochs=40, learning_rate=0.5, l2=1e-3, seed=0)
model.fit(rows, vectors)
export_onnx(model, onnx_path)
`;
    const prepRes = await new Promise((done) => {
      const p = spawn(PYTHON_BIN, ['-c', prepScript, onnxPath], {
        cwd: REPO_DIR,
        stdio: ['ignore', 'pipe', 'pipe'],
      });
      let stderr = '';
      p.stderr.on('data', (c) => { stderr += c.toString('utf8'); });
      p.on('exit', (code) => done({ code, stderr }));
    });
    assert.equal(prepRes.code, 0, `prep tiny onnx failed:\n${prepRes.stderr}`);

    pyProc = spawn(
      PYTHON_BIN,
      [
        '-u',
        '-m',
        'service.live_analysis_server',
        'serve',
        '--onnx-model',
        onnxPath,
        '--fast-classifier',
        'onnx-mlp',
        '--embedder',
        'hash-stub',
        '--device',
        'cpu',
        '--host',
        '127.0.0.1',
        '--port',
        '0',
      ],
      { cwd: REPO_DIR, stdio: ['ignore', 'pipe', 'pipe'] },
    );

    let pyStderr = '';
    pyProc.stderr?.on('data', (c) => { pyStderr += c.toString('utf8'); });
    const ready = await new Promise((resolveReady, rejectReady) => {
      let buf = '';
      const timer = setTimeout(() => {
        pyProc?.kill('SIGTERM');
        rejectReady(new Error(`timed out waiting for live_analysis_server serve: ${pyStderr}`));
      }, 15000);
      pyProc?.stdout?.on('data', (chunk) => {
        buf += chunk.toString('utf8');
        const nl = buf.indexOf('\n');
        if (nl >= 0) {
          clearTimeout(timer);
          try {
            resolveReady(JSON.parse(buf.slice(0, nl)));
          } catch (err) {
            rejectReady(err);
          }
        }
      });
      pyProc?.once('exit', (code) => {
        clearTimeout(timer);
        rejectReady(new Error(`live_analysis_server exited early (${code}): ${pyStderr}`));
      });
    });

    demo = await startServer({ dir: DEMO_DIR, port: 0, analysisUrl: ready.url });

    // Before batch: debug snapshot is valid with 0 lookups and 0 latency samples
    const dbg0Res = await fetch(new URL('api/analysis/debug', demo.url));
    assert.equal(dbg0Res.status, 200);
    const dbg0 = await dbg0Res.json();
    validateDebugPanel(dbg0);
    const embed0 = dbg0.caches.find((c) => c.name === 'embed_cache');
    assert.ok(embed0, 'expected embed_cache in live /api/analysis/debug');
    assert.equal(embed0.lookups, 0);
    assert.equal(dbg0.latency.length, 0);

    // Run two identical batches to exercise cache misses -> hits and latency tracking
    const rep = 'Steady-state calibration drift remained below two millivolts across all four thermal cycles.';
    const doc = fakeDoc([
      { type: 'heading', id: 'h-1', text: 'Introduction' },
      { type: 'paragraph', id: 'p-1', text: rep },
      { type: 'heading', id: 'h-2', text: 'Discussion' },
      { type: 'paragraph', id: 'p-2', text: rep },
    ]);
    const items = await extractBatchItems(doc);

    for (let i = 0; i < 2; i += 1) {
      const batchRes = await fetch(new URL('api/analysis/batch', demo.url), {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(items),
      });
      assert.equal(batchRes.status, 200);
    }

    const dbg1Res = await fetch(new URL('api/analysis/debug', demo.url));
    assert.equal(dbg1Res.status, 200);
    const dbg1 = await dbg1Res.json();
    validateDebugPanel(dbg1);

    const embed1 = dbg1.caches.find((c) => c.name === 'embed_cache');
    assert.ok(embed1 && embed1.misses > 0 && embed1.hits > 0, 'expected embed_cache misses and hits after 2 batches');

    const batchLat = dbg1.latency.find((s) => s.operation === 'batch_total');
    assert.ok(batchLat && batchLat.count === 2, 'expected batch_total latency with count=2');

    const g03 = dbg1.gates.gates.find((g) => g.gate === 'G-03');
    const g04 = dbg1.gates.gates.find((g) => g.gate === 'G-04');
    assert.equal(g03?.passed, true, 'G-03 must be passed');
    assert.equal(g04?.passed, true, 'G-04 must be passed');
    const moveFlag = dbg1.gates.flags.find((f) => f.name === 'move');
    assert.equal(moveFlag?.enabled, false, 'I6: move must be gated OFF');
    assert.equal(moveFlag?.compliant, true, 'I6: move flag must be compliant');
    assert.equal(dbg1.gates.violations.length, 0);

    // Mount into JSDOM via mountCollapsibleDebugPanel and verify I5/I6/I8/D-197 + XSS safety
    const dom = new JSDOM('<!doctype html><html><body><div id="debug-panel-host"></div></body></html>');
    const host = dom.window.document.getElementById('debug-panel-host');
    assert.ok(host);
    const panel = mountCollapsibleDebugPanel(host, dbg1, {
      document: dom.window.document,
      initialOpen: false,
    });
    const toggle = host.querySelector('button.debug-panel-toggle');
    const body = host.querySelector('.debug-panel-body');
    assert.ok(toggle && body);
    assert.equal(toggle.getAttribute('aria-expanded'), 'false');
    assert.equal(body.hidden, true);

    toggle.click();
    assert.equal(toggle.getAttribute('aria-expanded'), 'true');
    assert.equal(body.hidden, false);

    // I5/I6: zero mutation controls (only the read-only toggle button)
    assert.equal(host.querySelectorAll('input, select, textarea, form').length, 0);
    assert.equal(host.querySelectorAll('button').length, 1);

    // I8/D-197: zero forbidden aggregate/directive terms in rendered text
    const renderedText = (host.textContent ?? '').toLowerCase();
    for (const term of ['quality_score', 'overall_score', 'aggregate_score', 'coherence', 'must_fix', 'should_cut', 'rewrite']) {
      assert.ok(!renderedText.includes(term), `I8/D-197 violation in debug panel: ${term}`);
    }

    // XSS safety: injecting HTML into a string field renders as inert textContent (0 <img> elements)
    const xssPayload = structuredClone(dbg1);
    xssPayload.gates.note = '<img src=x onerror=alert(1)> safe note';
    panel.update(xssPayload);
    assert.equal(host.querySelectorAll('img, script').length, 0);
    assert.ok((host.textContent ?? '').includes('<img src=x onerror=alert(1)>'));
    panel.destroy();
  } finally {
    if (demo) await demo.close();
    if (pyProc) {
      await new Promise((done) => {
        if (pyProc?.exitCode !== null) return done(undefined);
        const killTimer = setTimeout(() => {
          if (pyProc && pyProc.exitCode === null) pyProc.kill('SIGKILL');
        }, 2000);
        pyProc.once('exit', () => {
          clearTimeout(killTimer);
          done(undefined);
        });
        pyProc.kill('SIGTERM');
      });
    }
    await rm(workDir, { recursive: true, force: true });
  }
});
