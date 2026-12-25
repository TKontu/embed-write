// LY-01 (D-050, D-191, D-194): opt-in loopback live analysis bridge in editor/demo.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { createServer } from 'node:http';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { resolve } from 'node:path';
import { startServer, validateAnalysisUrl } from '../demo/server.js';
import {
  buildDescriptiveObservations,
  buildPairedObservations,
  computeNodeHash,
  createLiveAnalysisClient,
  extractBatchItems,
  normalizeAnalysisSignals,
} from '../demo/live-analysis.js';

const REPO_DIR = resolve(fileURLToPath(new URL('../..', import.meta.url)));
const DEMO_DIR = resolve(REPO_DIR, 'examples', 'demo');
const SERVER_JS = resolve(REPO_DIR, 'editor', 'demo', 'server.js');
const PYTHON_BIN = '/work/embed-write/.venv/bin/python';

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
assert.ok(pairedOn.textContent.includes(xssScript), 'XSS mention/text must render as inert text in paired panel');
assert.ok(pairedOn.textContent.includes(xssImg), 'XSS anchor/text must render as inert text in paired panel');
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
