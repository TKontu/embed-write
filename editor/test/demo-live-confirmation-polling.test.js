// LY-04 / LY-05 / LY-06 / LY-07 (D-210, D-050, D-194, I5, I6, I8, I9):
// Bounded provisional-to-confirmed confirmation polling in createLiveAnalysisClient + app.js,
// and real Python TwoLayerAnalysisHandler <-> Node server.js <-> jsdom app.js integration tests.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { copyFile, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { join, resolve } from 'node:path';
import { startServer } from '../demo/server.js';
import { createLiveAnalysisClient } from '../demo/live-analysis.js';

const REPO_DIR = resolve(fileURLToPath(new URL('../..', import.meta.url)));
const EDITOR_DIR = resolve(REPO_DIR, 'editor');
const DEMO_DIR = resolve(REPO_DIR, 'examples', 'demo');
const SHARED_VENV_PYTHON = '/work/embed-write/.venv/bin/python';

function resolvePythonBin() {
  const fromEnv = typeof process.env.PYTHON_BIN === 'string' ? process.env.PYTHON_BIN.trim() : '';
  if (fromEnv) return fromEnv;
  const localVenv = resolve(REPO_DIR, '.venv', 'bin', 'python');
  if (existsSync(localVenv)) return localVenv;
  if (existsSync(SHARED_VENV_PYTHON)) return SHARED_VENV_PYTHON;
  return 'python3';
}

const PYTHON_BIN = resolvePythonBin();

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

/**
 * Run an isolated ESM script in a child Node process from `editor/` so jsdom globals stay isolated.
 * @param {string} script
 * @param {Record<string, string>} [envExtra]
 */
async function runChildScript(script, envExtra = {}) {
  return new Promise((resolveDone, rejectDone) => {
    const proc = spawn(process.execPath, ['--input-type=module', '-e', script], {
      cwd: EDITOR_DIR,
      env: { ...process.env, ...envExtra },
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let stdout = '';
    let stderr = '';
    proc.stdout.on('data', (c) => { stdout += c.toString('utf8'); });
    proc.stderr.on('data', (c) => { stderr += c.toString('utf8'); });
    proc.on('exit', (code) => {
      if (code === 0) resolveDone({ stdout, stderr });
      else rejectDone(new Error(`child exited with code ${code}\nSTDOUT:\n${stdout}\nSTDERR:\n${stderr}`));
    });
  });
}

/**
 * Start a real Python `create_analysis_service` + `TwoLayerAnalysisHandler` with real `SlowPath`,
 * `SlowLayerCache`, `StalenessGuard`, `LayerReconciler`, `DisagreementMonitor`, and `VisibilityPolicy`
 * loaded from tracked `experiments/results/G-04.md` (offline I9, $0.00 USD, synthetic callbacks).
 */
async function startTwoLayerPythonService({ slowDelaySec = 0.08, enableMove = true, showCautious = false } = {}) {
  const script = `
import json, sys, threading, time
from dataclasses import replace
from pathlib import Path
from analysis.signal_gates import default_flags
from analysis.signals import Signal, registered_kinds
from service.analysis_handler import create_analysis_service

slow_lock = threading.Lock()
slow_calls = []
node_by_text = {}
ordered_nodes = []

def embed_fn(nodes):
    return {n.node_id: (float(len(n.text)), 1.0) for n in nodes}

def classify_fn(nodes, embeddings):
    del embeddings
    with slow_lock:
        ordered_nodes.clear()
        for n in nodes:
            node_by_text[n.text] = (n.node_id, n.level)
            ordered_nodes.append((n.node_id, n.text, n.level))
    out = []
    for n in nodes:
        out.append(Signal(
            node_id=n.node_id,
            level=n.level,
            kind="move",
            value="context",
            confidence=0.60,
            method_ref="fast/synthetic-move",
            layer="provisional",
            computed_at="2026-12-27T16:00:00Z",
        ))
    return out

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
            value={
                "other_node_id": b.node_id,
                "self_text": a.text,
                "other_text": b.text,
                "observation": "repeated_passage",
                "similarity": 0.91,
            },
            confidence=0.62,
            method_ref="fast/synthetic-redundancy",
            layer="provisional",
            computed_at="2026-12-27T16:00:00Z",
        ),
        Signal(
            node_id=b.node_id,
            level=b.level,
            kind="redundancy",
            value={
                "other_node_id": a.node_id,
                "self_text": b.text,
                "other_text": a.text,
                "observation": "repeated_passage",
                "similarity": 0.91,
            },
            confidence=0.62,
            method_ref="fast/synthetic-redundancy",
            layer="provisional",
            computed_at="2026-12-27T16:00:00Z",
        ),
    ]

def slow_review_fn(section_text, context):
    time.sleep(${Number(slowDelaySec)})
    with slow_lock:
        slow_calls.append({"len": len(section_text), "heading": context.get("section_heading", "")})
        direct_entry = node_by_text.get(section_text)
        snapshot = list(ordered_nodes)
    out = []
    if direct_entry is not None:
        direct_nid, direct_lvl = direct_entry
        out.append(Signal(
            node_id=direct_nid,
            level=direct_lvl,
            kind="move",
            value="method",
            confidence=0.93,
            method_ref="slow/synthetic-move",
            layer="confirmed",
            computed_at="2026-12-27T16:00:01Z",
        ))
    else:
        for nid, _txt, lvl in snapshot:
            out.append(Signal(
                node_id=nid,
                level=lvl,
                kind="move",
                value="method",
                confidence=0.93,
                method_ref="slow/synthetic-move",
                layer="confirmed",
                computed_at="2026-12-27T16:00:01Z",
            ))
        if len(snapshot) >= 2:
            (a_id, a_txt, a_lvl), (b_id, b_txt, b_lvl) = snapshot[0], snapshot[1]
            out.append(Signal(
                node_id=a_id,
                level=a_lvl,
                kind="redundancy",
                value={
                    "other_node_id": b_id,
                    "self_text": a_txt,
                    "other_text": b_txt,
                    "observation": "repeated_passage",
                    "similarity": 0.95,
                },
                confidence=0.95,
                method_ref="slow/synthetic-redundancy",
                layer="confirmed",
                computed_at="2026-12-27T16:00:01Z",
            ))
            out.append(Signal(
                node_id=b_id,
                level="paragraph",
                kind="redundancy",
                value={
                    "other_node_id": a_id,
                    "self_text": b_txt,
                    "other_text": a_txt,
                    "observation": "repeated_passage",
                    "similarity": 0.95,
                },
                confidence=0.95,
                method_ref="slow/synthetic-redundancy",
                layer="confirmed",
                computed_at="2026-12-27T16:00:01Z",
            ))
    return out

flags = default_flags(registered_kinds())
flags["redundancy"] = replace(flags["redundancy"], enabled=True)
if ${enableMove ? 'True' : 'False'}:
    flags["move"] = replace(flags["move"], enabled=True)

svc, handler = create_analysis_service(
    embed_fn=embed_fn,
    classify_fn=classify_fn,
    redundancy_fn=redundancy_fn,
    slow_review_fn=slow_review_fn,
    signal_flags=flags,
    enforce_gates=False,
    results_dir=Path("experiments/results"),
    show_cautious=${showCautious ? 'True' : 'False'},
    triage_cutoff=0.95,
    host="127.0.0.1",
    port=0,
)

def stats_debug():
    with slow_lock:
        calls = list(slow_calls)
    sc = getattr(handler.slow_path, "cache", None) or getattr(handler.slow_path, "_cache", None)
    cache_stats = {}
    if sc is not None and hasattr(sc, "stats"):
        st = sc.stats()
        cache_stats = {
            "hits": getattr(st, "hits", 0),
            "misses": getattr(st, "misses", 0),
        }
    def _mode_str(kind):
        m = handler.visibility.mode_for(kind)
        return m.value if hasattr(m, "value") else str(m)
    return {
        "slow_calls_count": len(calls),
        "slow_calls": calls,
        "cache": cache_stats,
        "visibility": {
            "move": _mode_str("move"),
            "redundancy": _mode_str("redundancy"),
        },
    }

svc._debug_handler = stats_debug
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

// --- Unit tests for createLiveAnalysisClient ---

test('createLiveAnalysisClient default confirmPollIntervalMs=0 sends exactly 1 request for provisional signals', async () => {
  let calls = 0;
  /** @type {any[]} */
  const delivered = [];
  const client = createLiveAnalysisClient({
    fetchImpl: async () => {
      calls += 1;
      return jsonResponse({
        signals: [
          { node_id: 'p1', level: 'paragraph', kind: 'move', value: 'context', confidence: 0.6, method_ref: 'fast@1', layer: 'provisional' },
        ],
      });
    },
    onSignals: (sigs) => delivered.push(sigs),
  });

  await client.analyzeNow(fakeDoc([{ type: 'paragraph', id: 'p1', text: 'First paragraph.' }]));
  await sleep(80);
  assert.equal(calls, 1, 'default confirmPollIntervalMs=0 must not schedule extra polls');
  assert.equal(delivered.length, 1);
  assert.equal(delivered[0][0].layer, 'provisional');
});

test('createLiveAnalysisClient polls until all signals become confirmed and stops immediately', async () => {
  let calls = 0;
  /** @type {string[]} */
  const sentBodies = [];
  /** @type {any[][]} */
  const delivered = [];
  const client = createLiveAnalysisClient({
    confirmPollIntervalMs: 25,
    confirmPollMaxAttempts: 6,
    fetchImpl: async (_url, init) => {
      calls += 1;
      sentBodies.push(String(init?.body ?? ''));
      const layer = calls >= 3 ? 'confirmed' : 'provisional';
      return jsonResponse({
        signals: [
          { node_id: 'p1', level: 'paragraph', kind: 'move', value: layer === 'confirmed' ? 'method' : 'context', confidence: layer === 'confirmed' ? 0.94 : 0.6, method_ref: `${layer}@1`, layer },
        ],
      });
    },
    onSignals: (sigs) => delivered.push(sigs),
  });

  await client.analyzeNow(fakeDoc([{ type: 'paragraph', id: 'p1', text: 'First paragraph.' }]));
  await sleep(180);

  assert.equal(calls, 3, 'should stop immediately once all signals are confirmed (1 initial + 2 polls)');
  assert.equal(delivered.length, 3);
  assert.equal(delivered[0][0].layer, 'provisional');
  assert.equal(delivered[1][0].layer, 'provisional');
  assert.equal(delivered[2][0].layer, 'confirmed');
  assert.equal(delivered[2][0].value, 'method');
  assert.equal(sentBodies[1], sentBodies[0], 'confirmation poll must send exact same items payload');
  assert.equal(sentBodies[2], sentBodies[0], 'confirmation poll must send exact same items payload');
});

test('createLiveAnalysisClient caps confirmation polling cleanly at confirmPollMaxAttempts', async () => {
  let calls = 0;
  const client = createLiveAnalysisClient({
    confirmPollIntervalMs: 15,
    confirmPollMaxAttempts: 3,
    fetchImpl: async () => {
      calls += 1;
      return jsonResponse({
        signals: [
          { node_id: 'p1', level: 'paragraph', kind: 'move', value: 'context', confidence: 0.6, method_ref: 'fast@1', layer: 'provisional' },
        ],
      });
    },
  });

  await client.analyzeNow(fakeDoc([{ type: 'paragraph', id: 'p1', text: 'Stays provisional.' }]));
  await sleep(160);
  assert.equal(calls, 4, '1 initial request + 3 confirmation polls = 4 total requests');
});

test('createLiveAnalysisClient schedule(), analyzeNow(), and cancel() abort pending polls and discard stale in-flight poll responses (LY-05)', async () => {
  // Part 1: cancel() aborts pending confirmation poll timer and discards an in-flight poll response
  let calls = 0;
  /** @type {Array<(res: Response) => void>} */
  const resolvers = [];
  /** @type {any[][]} */
  const delivered = [];
  /** @type {Error[]} */
  const errors = [];

  const client = createLiveAnalysisClient({
    debounceMs: 30,
    confirmPollIntervalMs: 20,
    confirmPollMaxAttempts: 5,
    fetchImpl: async () => {
      calls += 1;
      if (calls === 1) {
        return jsonResponse({
          signals: [{ node_id: 'p1', level: 'paragraph', kind: 'move', value: 'old-prov', confidence: 0.5, method_ref: 'fast@1', layer: 'provisional' }],
        });
      }
      return new Promise((resolveRes) => resolvers.push(resolveRes));
    },
    onSignals: (sigs) => delivered.push(sigs),
    onError: (err) => errors.push(err),
  });

  await client.analyzeNow(fakeDoc([{ type: 'paragraph', id: 'p1', text: 'Revision 1' }]));
  assert.equal(delivered.length, 1);
  // Wait for confirmation poll #1 to start (in-flight)
  for (let i = 0; i < 40 && calls < 2; i += 1) await sleep(10);
  assert.equal(calls, 2, 'confirmation poll should be in-flight');

  // Calling schedule() immediately invalidates the in-flight poll even before debounce fires
  client.schedule(fakeDoc([{ type: 'paragraph', id: 'p1', text: 'Revision 2' }]));
  resolvers[0](jsonResponse({
    signals: [{ node_id: 'p1', level: 'paragraph', kind: 'move', value: 'stale-confirmed', confidence: 0.99, method_ref: 'slow@1', layer: 'confirmed' }],
  }));
  await sleep(10);
  assert.equal(delivered.length, 1, 'stale in-flight poll response must be discarded after schedule()');

  // Wait for debounced Revision 2 request to start, then supersede via analyzeNow()
  for (let i = 0; i < 40 && calls < 3; i += 1) await sleep(10);
  assert.equal(calls, 3);
  const rev3Promise = client.analyzeNow(fakeDoc([{ type: 'paragraph', id: 'p1', text: 'Revision 3' }]));
  // Resolve stale Revision 2 request
  resolvers[1](jsonResponse({
    signals: [{ node_id: 'p1', level: 'paragraph', kind: 'move', value: 'stale-rev2', confidence: 0.9, method_ref: 'fast@1', layer: 'provisional' }],
  }));
  // Resolve Revision 3 request
  for (let i = 0; i < 40 && resolvers.length < 3; i += 1) await sleep(10);
  resolvers[2](jsonResponse({
    signals: [{ node_id: 'p1', level: 'paragraph', kind: 'move', value: 'rev3-prov', confidence: 0.6, method_ref: 'fast@1', layer: 'provisional' }],
  }));
  await rev3Promise;
  assert.equal(delivered.length, 2);
  assert.equal(delivered[1][0].value, 'rev3-prov');

  // cancel() before confirmation poll fires must prevent any further request
  client.cancel();
  await sleep(60);
  assert.equal(calls, 4, 'cancel() must clear pending confirmation poll timer');
  assert.equal(errors.length, 0);
});

test('createLiveAnalysisClient routes poll HTTP/network failure to onError, stops polling, and produces 0 unhandled rejections', async () => {
  let unhandled = 0;
  const onUnhandled = () => { unhandled += 1; };
  process.on('unhandledRejection', onUnhandled);
  try {
    let calls = 0;
    /** @type {Error[]} */
    const errors = [];
    const client = createLiveAnalysisClient({
      confirmPollIntervalMs: 15,
      confirmPollMaxAttempts: 5,
      fetchImpl: async () => {
        calls += 1;
        if (calls === 1) {
          return jsonResponse({
            signals: [{ node_id: 'p1', level: 'paragraph', kind: 'move', value: 'context', confidence: 0.5, method_ref: 'fast@1', layer: 'provisional' }],
          });
        }
        return jsonResponse({ error: 'upstream overloaded' }, 502);
      },
      onError: (err) => errors.push(err),
    });

    await client.analyzeNow(fakeDoc([{ type: 'paragraph', id: 'p1', text: 'Text.' }]));
    await sleep(120);
    assert.equal(calls, 2, 'polling must stop immediately after poll failure');
    assert.equal(errors.length, 1);
    assert.match(errors[0].message, /502/);
    assert.equal(unhandled, 0);
  } finally {
    process.off('unhandledRejection', onUnhandled);
  }
});

// --- Real Python <-> Node <-> jsdom app.js integration tests (LY-04, LY-05, LY-06, LY-07, I5, I6) ---

test('real Python TwoLayerAnalysisHandler <-> Node server.js <-> jsdom app.js: LY-04 promotion (0 doc steps), LY-06 cache, LY-07 G-04 visibility', async () => {
  const pySvc = await startTwoLayerPythonService({ slowDelaySec: 0.08, enableMove: true, showCautious: false });
  const tmpDir = await mkdtemp(join(tmpdir(), 'ly04-e2e-'));
  try {
    await writeFile(
      join(tmpDir, 'sample-a.md'),
      '# Sample\n\nFirst repeated observation paragraph in this section.\n\nSecond repeated observation paragraph in this section.\n',
      'utf8',
    );
    await copyFile(join(DEMO_DIR, 'genre.json'), join(tmpDir, 'genre.json'));
    await copyFile(join(DEMO_DIR, 'legend.json'), join(tmpDir, 'legend.json'));

    const demoSrv = await startServer({ dir: tmpDir, port: 0, analysisUrl: pySvc.url });
    try {
      const childScript = `
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { setupDom } from './test/dom.js';

const baseUrl = process.env.DEMO_URL;
const html = readFileSync(join(process.cwd(), 'demo', 'index.html'), 'utf8');
const bodyHtml = /<body>([\\s\\S]*)<\\/body>/.exec(html)[1].replace(/<script[\\s\\S]*?<\\/script>/g, '');

setupDom({ url: 'http://127.0.0.1/?confirmPollMs=50&watch=0&autosave=0' });
document.head.innerHTML = '<style id="legend-css"></style>';
document.body.innerHTML = bodyHtml;

let batchRequests = 0;
const origFetch = globalThis.fetch;
globalThis.fetch = async (url, init) => {
  const u = String(url);
  if (u === '/api/analysis/batch') batchRequests += 1;
  const full = u.startsWith('/') ? new URL(u, baseUrl).toString() : u;
  return origFetch(full, init);
};

const { demoState } = await import('./demo/app.js?case=ly04-ly06-ly07');
for (let i = 0; i < 300 && !demoState.editor; i += 1) await new Promise((r) => setTimeout(r, 10));
assert.ok(demoState.editor, 'editor must mount');

const view = demoState.editor.view;
let docSteps = 0;
const origDispatch = view.dispatch.bind(view);
view.dispatch = (tr) => {
  docSteps += tr.steps.length;
  return origDispatch(tr);
};

// Wait for initial provisional redundancy signal (G-04: redundancy is show_provisional, move is cautious -> hidden while provisional)
let sawProvisionalOnly = false;
let sawConfirmedMoveAndRedundancy = false;
for (let i = 0; i < 120; i += 1) {
  const paired = document.getElementById('paired-signals-panel');
  const moveConfirmed = document.querySelectorAll('[data-signal-overlay="moves"][data-signal-layer="confirmed"]');
  const moveProv = document.querySelectorAll('[data-signal-overlay="moves"][data-signal-layer="provisional"]');
  if (paired && !paired.hidden && moveConfirmed.length === 0 && moveProv.length === 0) {
    sawProvisionalOnly = true;
  }
  if (moveConfirmed.length >= 2) {
    sawConfirmedMoveAndRedundancy = true;
    break;
  }
  await new Promise((r) => setTimeout(r, 25));
}

assert.ok(sawProvisionalOnly, 'LY-07: G-04 cautious move must stay hidden while provisional while show_provisional redundancy renders');
assert.ok(sawConfirmedMoveAndRedundancy, 'LY-04: confirmation poll must automatically upgrade signals to confirmed without user input');
assert.equal(docSteps, 0, 'I5: confirmation promotion must produce 0 ProseMirror doc steps');
assert.ok(batchRequests >= 2, 'confirmation polling must issue follow-up /api/analysis/batch request');

// Wait briefly for any in-flight slow-path worker from the initial pass to finish caching,
// then verify LY-06: re-sending unchanged text hits SlowLayerCache with 0 additional slow-review invocations.
await new Promise((r) => setTimeout(r, 250));
const debugBefore = await (await origFetch(new URL('/api/analysis/debug', baseUrl))).json();
assert.equal(debugBefore.visibility.move, 'cautious');
assert.equal(debugBefore.visibility.redundancy, 'show_provisional');
const slowCallsBefore = debugBefore.slow_calls_count;
assert.ok(slowCallsBefore >= 1, 'slow path must have run at least once');

// Re-send identical batch directly through /api/analysis/batch using extractBatchItems
const { extractBatchItems } = await import('./demo/live-analysis.js');
const sampleItems = await extractBatchItems(view.state.doc, { granularity: 'sentence' });
const res2 = await origFetch(new URL('/api/analysis/batch', baseUrl), {
  method: 'POST',
  headers: { 'content-type': 'application/json' },
  body: JSON.stringify(sampleItems),
});
assert.equal(res2.status, 200);
await new Promise((r) => setTimeout(r, 150));
const debugAfter = await (await origFetch(new URL('/api/analysis/debug', baseUrl))).json();
assert.equal(debugAfter.slow_calls_count, slowCallsBefore, 'LY-06: unchanged text must hit SlowLayerCache with 0 additional slow invocations');
assert.ok((debugAfter.cache.hits ?? 0) > (debugBefore.cache.hits ?? 0), 'LY-06: SlowLayerCache hits must increase on unchanged text');
`;
      await runChildScript(childScript, { DEMO_URL: demoSrv.url });
    } finally {
      await demoSrv.close();
    }
  } finally {
    await pySvc.close();
    await rm(tmpDir, { recursive: true, force: true });
  }
});

test('real Python TwoLayerAnalysisHandler <-> Node server.js <-> jsdom app.js: LY-05 edit during in-flight slow review discards stale result', async () => {
  const pySvc = await startTwoLayerPythonService({ slowDelaySec: 0.12, enableMove: true, showCautious: false });
  const tmpDir = await mkdtemp(join(tmpdir(), 'ly05-e2e-'));
  try {
    await writeFile(
      join(tmpDir, 'sample-a.md'),
      '# Sample\n\nOriginal paragraph text alpha.\n\nOriginal paragraph text beta.\n',
      'utf8',
    );
    await copyFile(join(DEMO_DIR, 'genre.json'), join(tmpDir, 'genre.json'));
    await copyFile(join(DEMO_DIR, 'legend.json'), join(tmpDir, 'legend.json'));

    const demoSrv = await startServer({ dir: tmpDir, port: 0, analysisUrl: pySvc.url });
    try {
      const childScript = `
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { setupDom } from './test/dom.js';

const baseUrl = process.env.DEMO_URL;
const html = readFileSync(join(process.cwd(), 'demo', 'index.html'), 'utf8');
const bodyHtml = /<body>([\\s\\S]*)<\\/body>/.exec(html)[1].replace(/<script[\\s\\S]*?<\\/script>/g, '');

setupDom({ url: 'http://127.0.0.1/?confirmPollMs=50&watch=0&autosave=0' });
document.head.innerHTML = '<style id="legend-css"></style>';
document.body.innerHTML = bodyHtml;

const origFetch = globalThis.fetch;
globalThis.fetch = async (url, init) => {
  const u = String(url);
  const full = u.startsWith('/') ? new URL(u, baseUrl).toString() : u;
  return origFetch(full, init);
};

const { demoState } = await import('./demo/app.js?case=ly05');
for (let i = 0; i < 300 && !demoState.editor; i += 1) await new Promise((r) => setTimeout(r, 10));

// Wait briefly so initial request is sent and slow review is in-flight, then edit the document
await new Promise((r) => setTimeout(r, 40));
const view = demoState.editor.view;
const firstParaPos = (() => {
  let pos = -1;
  view.state.doc.descendants((node, p) => {
    if (pos < 0 && node.type.name === 'paragraph') {
      pos = p + 1;
      return false;
    }
    return true;
  });
  return pos;
})();
assert.ok(firstParaPos > 0);
view.dispatch(view.state.tr.insertText('EDITED_REV2 ', firstParaPos));

// Wait for the edited revision's confirmation poll to deliver confirmed signals for the newer text
let confirmed = false;
for (let i = 0; i < 120; i += 1) {
  const moveConfirmed = document.querySelectorAll('[data-signal-overlay="moves"][data-signal-layer="confirmed"]');
  if (moveConfirmed.length >= 2) {
    confirmed = true;
    break;
  }
  await new Promise((r) => setTimeout(r, 30));
}
assert.ok(confirmed, 'newer edited revision must reach confirmed state after superseding stale slow review');
assert.ok(view.state.doc.textContent.includes('EDITED_REV2'), 'editor text must reflect newer revision');
`;
      await runChildScript(childScript, { DEMO_URL: demoSrv.url });
    } finally {
      await demoSrv.close();
    }
  } finally {
    await pySvc.close();
    await rm(tmpDir, { recursive: true, force: true });
  }
});

test('I6: static, placement, and live-disabled modes make 0 /api/analysis/batch requests and 0 confirmation polls', async () => {
  const header = `
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { setupDom } from './test/dom.js';

const demoDir = join(process.cwd(), 'demo');
const dataDir = join(process.cwd(), '..', 'examples', 'demo');
const html = readFileSync(join(demoDir, 'index.html'), 'utf8');
const bodyHtml = /<body>([\\s\\S]*)<\\/body>/.exec(html)[1].replace(/<script[\\s\\S]*?<\\/script>/g, '');
const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
`;

  // 1. Live-disabled mode
  await runChildScript(`${header}
setupDom({ url: 'http://127.0.0.1/?confirmPollMs=20&watch=0&autosave=0' });
document.head.innerHTML = '<style id="legend-css"></style>';
document.body.innerHTML = bodyHtml;
let batchCalls = 0;
globalThis.fetch = async (url) => {
  const u = String(url);
  if (u === '/api/analysis/batch') batchCalls += 1;
  if (u === '/api/analysis/status') return json({ enabled: false, url: null });
  if (u === '/api/legend') return json(JSON.parse(readFileSync(join(dataDir, 'legend.json'), 'utf8')));
  if (u === '/api/genre') return json(JSON.parse(readFileSync(join(dataDir, 'genre.json'), 'utf8')));
  if (u === '/api/samples') return json({ samples: ['synthetic-sample-1.md'] });
  if (u === '/api/sample/synthetic-sample-1.md') return new Response(readFileSync(join(dataDir, 'synthetic-sample-1.md'), 'utf8'));
  if (u === '/api/corrections/synthetic-sample-1.md') return json([]);
  return json({ error: 'not found' }, 404);
};
const { demoState } = await import('./demo/app.js?case=i6-disabled');
for (let i = 0; i < 300 && !demoState.editor; i += 1) await new Promise((r) => setTimeout(r, 10));
await new Promise((r) => setTimeout(r, 80));
assert.equal(batchCalls, 0, 'live-disabled mode must make 0 /api/analysis/batch calls');
`);

  // 2. Placement mode (even when /api/analysis/status reports enabled: true)
  await runChildScript(`${header}
import { createHash } from 'node:crypto';
setupDom({ url: 'http://127.0.0.1/?confirmPollMs=20&watch=0&autosave=0' });
document.head.innerHTML = '<style id="legend-css"></style>';
document.body.innerHTML = bodyHtml;
const sampleText = readFileSync(join(dataDir, 'synthetic-sample-1.md'), 'utf8');
const targetSentence = 'The provisional overlay labels each block.';
const otherSentence = 'A team keeps a short weekly report.';
const targetStart = sampleText.indexOf(targetSentence);
const otherStart = sampleText.indexOf(otherSentence);
const placementPayload = {
  schema: 1,
  row: 'DE-08',
  list: 'N',
  report_sha256: createHash('sha256').update(sampleText).digest('hex'),
  wording: { label: 'machine suggestion', limits: 'Synthetic limits text.' },
  items: [
    {
      list: 'N',
      score: 0.42,
      sentence: { paragraph: 3, start: targetStart, end: targetStart + targetSentence.length },
      other: { paragraph: 1, start: otherStart, end: otherStart + otherSentence.length },
    },
  ],
};
let batchCalls = 0;
globalThis.fetch = async (url) => {
  const u = String(url);
  if (u === '/api/analysis/batch') batchCalls += 1;
  if (u === '/api/analysis/status') return json({ enabled: true, url: 'http://127.0.0.1:9999' });
  if (u === '/api/legend') return json(JSON.parse(readFileSync(join(dataDir, 'legend.json'), 'utf8')));
  if (u === '/api/genre') return json(JSON.parse(readFileSync(join(dataDir, 'genre.json'), 'utf8')));
  if (u === '/api/samples') return json({ mode: 'report', samples: ['synthetic-sample-1.md'] });
  if (u === '/api/sample/synthetic-sample-1.md') return new Response(sampleText);
  if (u === '/api/placement/synthetic-sample-1.md') return json(placementPayload);
  if (u === '/api/corrections/synthetic-sample-1.md') return json([]);
  return json({ error: 'not found' }, 404);
};
const { demoState } = await import('./demo/app.js?case=i6-placement');
for (let i = 0; i < 300 && !demoState.editor; i += 1) await new Promise((r) => setTimeout(r, 10));
assert.equal(document.body.classList.contains('placement-page'), true, 'placement mode must be active');
const view = demoState.editor.view;
if (view.editable) {
  view.dispatch(view.state.tr.insertText('x', 1));
}
await new Promise((r) => setTimeout(r, 250));
assert.equal(batchCalls, 0, 'placement mode must make 0 /api/analysis/batch calls');
`);

  // 3. STATIC mode
  await runChildScript(`${header}
setupDom({ url: 'http://127.0.0.1/?confirmPollMs=20&watch=0&autosave=0' });
document.head.innerHTML = '<style id="legend-css"></style>';
document.body.innerHTML = bodyHtml;
const staticScript = document.createElement('script');
staticScript.id = 'demo-static';
staticScript.type = 'application/json';
staticScript.textContent = JSON.stringify({
  name: 'synthetic-sample-1.md',
  report: readFileSync(join(dataDir, 'synthetic-sample-1.md'), 'utf8'),
  placement: null,
  legend: JSON.parse(readFileSync(join(dataDir, 'legend.json'), 'utf8')),
  genre: JSON.parse(readFileSync(join(dataDir, 'genre.json'), 'utf8')),
});
document.body.append(staticScript);
let fetchCalls = 0;
globalThis.fetch = async () => {
  fetchCalls += 1;
  throw new Error('fetch must not be called in STATIC mode');
};
const { demoState } = await import('./demo/app.js?case=i6-static');
for (let i = 0; i < 300 && !demoState.editor; i += 1) await new Promise((r) => setTimeout(r, 10));
await new Promise((r) => setTimeout(r, 80));
assert.equal(fetchCalls, 0, 'STATIC mode must make 0 network requests');
`);
});
