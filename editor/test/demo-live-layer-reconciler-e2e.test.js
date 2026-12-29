// LY-10 / LY-11 (D-210, D-050, D-056, D-154, I5, I6, I8, I9):
// Real end-to-end live-editor tests exercising lock-coordinated fast/slow LayerReconciler (LY-10)
// and sentence-hash slow storage + DisagreementMonitor pairing (LY-11) across:
//   Python create_analysis_service + TwoLayerAnalysisHandler (offline I9, $0.00 USD)
//   <-> Node editor/demo/server.js --analysis-url
//   <-> jsdom editor/demo/app.js
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { copyFile, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { join, resolve } from 'node:path';
import { startServer } from '../demo/server.js';
import { computeNodeHash } from '../demo/live-analysis.js';

const REPO_DIR = resolve(fileURLToPath(new URL('../..', import.meta.url)));
const EDITOR_DIR = resolve(REPO_DIR, 'editor');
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

/** @param {number} ms */
function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

/**
 * Recursively collect any object key matching forbidden I8 aggregate score words.
 * @param {unknown} value
 * @param {string} [path]
 * @returns {string[]}
 */
function findForbiddenI8Keys(value, path = '') {
  if (value === null || typeof value !== 'object') return [];
  if (Array.isArray(value)) {
    /** @type {string[]} */
    const out = [];
    for (let i = 0; i < value.length; i += 1) {
      out.push(...findForbiddenI8Keys(value[i], `${path}[${i}]`));
    }
    return out;
  }
  /** @type {string[]} */
  const found = [];
  for (const [k, v] of Object.entries(value)) {
    const nextPath = path ? `${path}.${k}` : k;
    if (FORBIDDEN_I8_KEY_RE.test(k)) found.push(nextPath);
    found.push(...findForbiddenI8Keys(v, nextPath));
  }
  return found;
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
 * Start a real offline Python `create_analysis_service` + `TwoLayerAnalysisHandler`
 * (`FastPath` + `SlowPath` + `LayerReconciler` + `StalenessGuard` + `SlowLayerCache` +
 * `DisagreementMonitor` + `VisibilityPolicy` loaded from `experiments/results/G-04.md`).
 *
 * `valueMode`:
 * - `'role'`: fast emits `'context'`, slow emits `'method'` (triggers DisagreementMonitor)
 * - `'echo'`: fast emits `'fast:' + text`, slow emits `'slow:' + text` (tracks exact revision)
 */
async function startTwoLayerPythonService({
  slowDelaySec = 0.10,
  showCautious = true,
  valueMode = 'role',
  maxWorkers = 2,
  maxPending = 16,
} = {}) {
  const script = `
import json, sys, threading, time
from dataclasses import replace
from pathlib import Path
from analysis.signal_gates import default_flags
from analysis.signals import Signal, registered_kinds
from service.analysis_handler import create_analysis_service

VALUE_MODE = ${JSON.stringify(valueMode)}
SLOW_DELAY = ${Number(slowDelaySec)}

state_lock = threading.Lock()
# Maps exact paragraph/sentence text -> (node_id, level) for deterministic section-review matching.
text_to_node = {}

def embed_fn(nodes):
    return {n.node_id: (float(len(n.text)), 1.0) for n in nodes}

def classify_fn(nodes, embeddings):
    del embeddings
    with state_lock:
        for n in nodes:
            text_to_node[n.text] = (n.node_id, n.level)
    out = []
    for n in nodes:
        val = "context" if VALUE_MODE == "role" else f"fast:{n.text}"
        out.append(Signal(
            node_id=n.node_id,
            level=n.level,
            kind="move",
            value=val,
            confidence=0.60,
            method_ref="fast/synthetic-ly10-11",
            layer="provisional",
            computed_at="2026-12-27T17:45:00Z",
        ))
    return out

def slow_review_fn(section_text, context):
    del context
    time.sleep(SLOW_DELAY)
    with state_lock:
        known = list(text_to_node.items())
    out = []
    seen_ids = set()
    # Exact match first (single-unit review), else all known sentences present in section_text.
    for txt, (nid, lvl) in known:
        if txt == section_text:
            val = "method" if VALUE_MODE == "role" else f"slow:{txt}"
            return [Signal(
                node_id=nid,
                level=lvl,
                kind="move",
                value=val,
                confidence=0.94,
                method_ref="slow/synthetic-ly10-11",
                layer="confirmed",
                computed_at="2026-12-27T17:45:01Z",
            )]
    # Sort longest texts first so edited text matches before any shorter substring.
    known.sort(key=lambda item: len(item[0]), reverse=True)
    for txt, (nid, lvl) in known:
        if txt and txt in section_text and nid not in seen_ids:
            seen_ids.add(nid)
            val = "method" if VALUE_MODE == "role" else f"slow:{txt}"
            out.append(Signal(
                node_id=nid,
                level=lvl,
                kind="move",
                value=val,
                confidence=0.94,
                method_ref="slow/synthetic-ly10-11",
                layer="confirmed",
                computed_at="2026-12-27T17:45:01Z",
            ))
    return out

flags = default_flags(registered_kinds())
flags["move"] = replace(flags["move"], enabled=True)

svc, handler = create_analysis_service(
    embed_fn=embed_fn,
    classify_fn=classify_fn,
    slow_review_fn=slow_review_fn,
    signal_flags=flags,
    enforce_gates=False,
    results_dir=Path("experiments/results"),
    show_cautious=${showCautious ? 'True' : 'False'},
    triage_cutoff=0.95,
    max_workers=${Number(maxWorkers)},
    max_pending=${Number(maxPending)},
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

test('LY-11 sentence-hash preservation & DisagreementMonitor pairing via real Python <-> Node <-> jsdom app.js (0 doc steps I5, 0 I8 keys)', async () => {
  const pySvc = await startTwoLayerPythonService({ slowDelaySec: 0.10, showCautious: true, valueMode: 'role' });
  const tmpDir = await mkdtemp(join(tmpdir(), 'ly11-e2e-'));
  try {
    await writeFile(
      join(tmpDir, 'sample-a.md'),
      '# Section One\n\nAlpha sentence stays unchanged.\n\nBeta sentence gets edited.\n',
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

/** @type {Array<{ phase: string, signalsByNode: Record<string, Array<{ kind: string, layer: string, value: unknown }>> }>} */
const batchResponses = [];
let phase = 'initial';

const origFetch = globalThis.fetch;
globalThis.fetch = async (url, init) => {
  const u = String(url);
  const full = u.startsWith('/') ? new URL(u, baseUrl).toString() : u;
  const res = await origFetch(full, init);
  if (u === '/api/analysis/batch') {
    const clone = res.clone();
    const payload = await clone.json();
    const signalsByNode = {};
    const list = Array.isArray(payload) ? payload : (Array.isArray(payload?.results) ? payload.results : []);
    for (const entry of list) {
      const inner = entry?.result && typeof entry.result === 'object' ? entry.result : entry;
      const nid = inner?.node_id ?? entry?.id;
      if (typeof nid === 'string' && Array.isArray(inner?.signals)) {
        signalsByNode[nid] = inner.signals.map((s) => ({ kind: s.kind, layer: s.layer, value: s.value }));
      }
    }
    batchResponses.push({ phase, signalsByNode });
  }
  return res;
};

const { demoState } = await import('./demo/app.js?case=ly11-sentence-hash');
for (let i = 0; i < 300 && !demoState.editor; i += 1) await new Promise((r) => setTimeout(r, 10));
assert.ok(demoState.editor, 'editor must mount');

const view = demoState.editor.view;

// Locate the two paragraph nodes S1 and S2 in the mounted ProseMirror document.
const paragraphs = [];
view.state.doc.descendants((node, pos) => {
  if (node.type.name === 'paragraph') {
    paragraphs.push({ id: node.attrs.id, text: node.textContent, pos, size: node.nodeSize });
    return false;
  }
  return true;
});
assert.equal(paragraphs.length, 2, 'fixture must contain exactly 2 sentence paragraphs');
const s1 = paragraphs[0];
const s2 = paragraphs[1];
assert.ok(s1.text.includes('Alpha sentence stays unchanged.'));
assert.ok(s2.text.includes('Beta sentence gets edited.'));

const moveSigFor = (byNode, id) => (byNode?.[id] ?? byNode?.[id + '::s0'])?.find((s) => s.kind === 'move');

// Wait for initial slow section review to confirm both S1 and S2 via confirmation polling.
let initialConfirmed = false;
for (let i = 0; i < 120; i += 1) {
  const latest = batchResponses.at(-1)?.signalsByNode;
  const s1Sig = moveSigFor(latest, s1.id);
  const s2Sig = moveSigFor(latest, s2.id);
  if (s1Sig?.layer === 'confirmed' && s2Sig?.layer === 'confirmed') {
    initialConfirmed = true;
    break;
  }
  await new Promise((r) => setTimeout(r, 25));
}
assert.ok(initialConfirmed, 'both S1 and S2 must reach confirmed layer after initial section review');

// Verify LY-11 DisagreementMonitor pairing on /api/analysis/debug (fast='context' vs slow='method').
const debugInitial = await (await origFetch(new URL('/api/analysis/debug', baseUrl))).json();
assert.equal(debugInitial.visibility.gate_passed, true, 'G-04 visibility policy must be loaded');
assert.ok(
  (debugInitial.disagreement?.kinds?.move?.total ?? 0) >= 2,
  'LY-11: DisagreementMonitor must pair both sentences under sentence hash (total >= 2)',
);
assert.ok(
  (debugInitial.disagreement?.kinds?.move?.disagreements ?? 0) >= 2,
  'LY-11: DisagreementMonitor must record fast-vs-slow disagreements for move',
);

// Edit ONLY S2 (leaving S1 untouched), then count ProseMirror doc steps during all post-edit analysis updates.
// D-216 completed-sentence writing mode seals S2 on blur / sentence completion.
phase = 'post-edit';
view.dispatch(view.state.tr.insertText(' EDITED_S2. ', s2.pos + s2.size - 1));
view.dom.dispatchEvent(new window.FocusEvent('blur'));

let postEditDocSteps = 0;
const origDispatch = view.dispatch.bind(view);
view.dispatch = (tr) => {
  postEditDocSteps += tr.steps.length;
  return origDispatch(tr);
};

// Wait for post-edit responses: S2 first provisional, then promoted to confirmed via confirmation polling.
let sawS2Provisional = false;
let sawS2ConfirmedAfterEdit = false;
for (let i = 0; i < 160; i += 1) {
  const postResponses = batchResponses.filter((r) => r.phase === 'post-edit');
  for (const r of postResponses) {
    const s1Sig = moveSigFor(r.signalsByNode, s1.id);
    const s2Sig = (r.signalsByNode?.[s2.id + '::s1'] ?? r.signalsByNode?.[s2.id] ?? r.signalsByNode?.[s2.id + '::s0'])?.find((s) => s.kind === 'move');
    assert.equal(
      s1Sig?.layer,
      'confirmed',
      'LY-11: unchanged S1 must retain confirmed layer (ignored_provisional) and never demote to provisional',
    );
    if (s2Sig?.layer === 'provisional') sawS2Provisional = true;
    if (sawS2Provisional && s2Sig?.layer === 'confirmed') {
      sawS2ConfirmedAfterEdit = true;
    }
  }
  if (sawS2ConfirmedAfterEdit) break;
  await new Promise((r) => setTimeout(r, 25));
}

assert.ok(sawS2Provisional, 'edited S2 must first receive a provisional signal');
assert.ok(sawS2ConfirmedAfterEdit, 'edited S2 must promote from provisional to confirmed via confirmation polling');
assert.equal(postEditDocSteps, 0, 'I5: live analysis updates and confirmation polling must produce 0 ProseMirror doc steps');

// Verify DOM overlay reflects confirmed move badges for both S1 and S2.
const confirmedOverlays = document.querySelectorAll('[data-signal-overlay="moves"][data-signal-layer="confirmed"]');
assert.ok(confirmedOverlays.length >= 2, 'DOM must render confirmed move overlays for both sentences');

// Re-check /api/analysis/debug after the second section review.
const debugFinal = await (await origFetch(new URL('/api/analysis/debug', baseUrl))).json();
assert.ok(
  debugFinal.disagreement.kinds.move.total > debugInitial.disagreement.kinds.move.total,
  'LY-11: edited S2 confirmation must record an additional DisagreementMonitor comparison',
);
console.log(JSON.stringify({ debugInitial, debugFinal }));
`;
      const { stdout } = await runChildScript(childScript, { DEMO_URL: demoSrv.url });
      const parsed = JSON.parse(stdout.trim().split('\n').at(-1));
      assert.deepEqual(
        findForbiddenI8Keys(parsed.debugInitial),
        [],
        'I8: /api/analysis/debug initial payload must contain 0 forbidden aggregate keys',
      );
      assert.deepEqual(
        findForbiddenI8Keys(parsed.debugFinal),
        [],
        'I8: /api/analysis/debug final payload must contain 0 forbidden aggregate keys',
      );
    } finally {
      await demoSrv.close();
    }
  } finally {
    await pySvc.close();
    await rm(tmpDir, { recursive: true, force: true });
  }
});

test('LY-10 concurrent fast+slow safety: rapid overlapping edits produce 0 HTTP 500s, 0 lost S1 confirmations, and 0 stale overwrites of newer S2', async () => {
  const pySvc = await startTwoLayerPythonService({
    slowDelaySec: 0.06,
    showCautious: true,
    valueMode: 'echo',
    maxWorkers: 2,
    maxPending: 16,
  });
  const tmpDir = await mkdtemp(join(tmpdir(), 'ly10-concurrent-e2e-'));
  try {
    await writeFile(
      join(tmpDir, 'sample-a.md'),
      '# Concurrent Section\n\nUnchanged anchor sentence.\n\nMutable draft sentence v0.\n',
      'utf8',
    );
    await copyFile(join(DEMO_DIR, 'genre.json'), join(tmpDir, 'genre.json'));
    await copyFile(join(DEMO_DIR, 'legend.json'), join(tmpDir, 'legend.json'));

    const demoSrv = await startServer({ dir: tmpDir, port: 0, analysisUrl: pySvc.url });
    try {
      const s1Text = 'Unchanged anchor sentence.';
      const s1Hash = await computeNodeHash(s1Text);
      const makeItems = async (s2Text) => ([
        {
          node_id: 's1-anchor',
          text: s1Text,
          content_hash: s1Hash,
          level: 'paragraph',
          section_id: 'sec-concurrent',
          section_heading: 'Concurrent Section',
        },
        {
          node_id: 's2-mutable',
          text: s2Text,
          content_hash: await computeNodeHash(s2Text),
          level: 'paragraph',
          section_id: 'sec-concurrent',
          section_heading: 'Concurrent Section',
        },
      ]);

      const postBatch = async (items) => {
        const res = await fetch(new URL('/api/analysis/batch', demoSrv.url), {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify(items),
        });
        assert.equal(res.status, 200, `expected HTTP 200, got ${res.status}`);
        const payload = await res.json();
        const byNode = {};
        const entries = Array.isArray(payload) ? payload : (Array.isArray(payload?.results) ? payload.results : []);
        for (const entry of entries) {
          const inner = entry?.result && typeof entry.result === 'object' ? entry.result : entry;
          const nid = inner?.node_id ?? entry?.id;
          if (typeof nid === 'string' && Array.isArray(inner?.signals)) {
            byNode[nid] = inner.signals;
          }
        }
        return byNode;
      };

      // Step 1: Confirm baseline v0 so S1 has a confirmed slow-layer signal under its sentence hash.
      const v0Items = await makeItems('Mutable draft sentence v0.');
      let baselineConfirmed = false;
      for (let i = 0; i < 40; i += 1) {
        const res = await postBatch(v0Items);
        const s1Sig = res['s1-anchor']?.find((s) => s.kind === 'move');
        const s2Sig = res['s2-mutable']?.find((s) => s.kind === 'move');
        if (s1Sig?.layer === 'confirmed' && s2Sig?.layer === 'confirmed') {
          assert.equal(s1Sig.value, `slow:${s1Text}`);
          assert.equal(s2Sig.value, 'slow:Mutable draft sentence v0.');
          baselineConfirmed = true;
          break;
        }
        await sleep(25);
      }
      assert.ok(baselineConfirmed, 'baseline v0 must reach confirmed state for both S1 and S2');

      // Step 2: Rapid overlapping edits v1..v12 while slow reviews complete concurrently.
      const totalRevisions = 12;
      /** @type {Array<Promise<{ rev: number, byNode: Record<string, any[]> }>>} */
      const inflight = [];
      for (let rev = 1; rev <= totalRevisions; rev += 1) {
        const items = await makeItems(`Mutable draft sentence v${rev}.`);
        inflight.push(postBatch(items).then((byNode) => ({ rev, byNode })));
        if (rev < totalRevisions) {
          await sleep(12);
        }
      }
      const results = await Promise.all(inflight);
      assert.equal(results.length, totalRevisions);

      for (const { rev, byNode } of results) {
        const s1Sig = byNode['s1-anchor']?.find((s) => s.kind === 'move');
        assert.equal(
          s1Sig?.layer,
          'confirmed',
          `LY-10/LY-11: revision v${rev} must never lose S1 confirmed signal`,
        );
        assert.equal(s1Sig?.value, `slow:${s1Text}`);
      }

      // Step 3: Poll final revision v12 until confirmed; must reflect v12 and never a stale v0..v11 value.
      const finalText = `Mutable draft sentence v${totalRevisions}.`;
      const finalItems = await makeItems(finalText);
      let finalConfirmed = false;
      for (let i = 0; i < 60; i += 1) {
        const byNode = await postBatch(finalItems);
        const s1Sig = byNode['s1-anchor']?.find((s) => s.kind === 'move');
        const s2Sig = byNode['s2-mutable']?.find((s) => s.kind === 'move');
        assert.equal(s1Sig?.layer, 'confirmed', 'S1 must stay confirmed during final poll');
        assert.ok(
          s2Sig?.value === `fast:${finalText}` || s2Sig?.value === `slow:${finalText}`,
          `LY-10: S2 must never show a stale older revision value, got ${JSON.stringify(s2Sig?.value)}`,
        );
        if (s2Sig?.layer === 'confirmed' && s2Sig?.value === `slow:${finalText}`) {
          finalConfirmed = true;
          break;
        }
        await sleep(30);
      }
      assert.ok(finalConfirmed, 'final revision v12 must confirm with exact v12 slow value');

      // Step 4: Verify /api/analysis/debug has 0 I8 banned keys and recorded comparisons.
      const debugRes = await fetch(new URL('/api/analysis/debug', demoSrv.url));
      assert.equal(debugRes.status, 200);
      const debugPayload = await debugRes.json();
      assert.equal(debugPayload.slow_path_active, true);
      assert.ok((debugPayload.disagreement?.kinds?.move?.total ?? 0) >= 1);
      assert.deepEqual(findForbiddenI8Keys(debugPayload), []);
    } finally {
      await demoSrv.close();
    }
  } finally {
    await pySvc.close();
    await rm(tmpDir, { recursive: true, force: true });
  }
});

test('I6 isolation: static and live-disabled modes make 0 /api/analysis/batch and 0 /api/analysis/debug requests', async () => {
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
let analysisCalls = 0;
globalThis.fetch = async (url) => {
  const u = String(url);
  if (u === '/api/analysis/batch' || u === '/api/analysis/debug') analysisCalls += 1;
  if (u === '/api/analysis/status') return json({ enabled: false, url: null });
  if (u === '/api/legend') return json(JSON.parse(readFileSync(join(dataDir, 'legend.json'), 'utf8')));
  if (u === '/api/genre') return json(JSON.parse(readFileSync(join(dataDir, 'genre.json'), 'utf8')));
  if (u === '/api/samples') return json({ samples: ['synthetic-sample-1.md'] });
  if (u === '/api/sample/synthetic-sample-1.md') return new Response(readFileSync(join(dataDir, 'synthetic-sample-1.md'), 'utf8'));
  if (u === '/api/corrections/synthetic-sample-1.md') return json([]);
  return json({ error: 'not found' }, 404);
};
const { demoState } = await import('./demo/app.js?case=ly10-i6-disabled');
for (let i = 0; i < 300 && !demoState.editor; i += 1) await new Promise((r) => setTimeout(r, 10));
const view = demoState.editor.view;
view.dispatch(view.state.tr.insertText('edited ', 1));
await new Promise((r) => setTimeout(r, 220));
assert.equal(analysisCalls, 0, 'live-disabled mode must make 0 /api/analysis/batch or /debug calls');
`);

  // 2. STATIC mode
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
const { demoState } = await import('./demo/app.js?case=ly10-i6-static');
for (let i = 0; i < 300 && !demoState.editor; i += 1) await new Promise((r) => setTimeout(r, 10));
await new Promise((r) => setTimeout(r, 120));
assert.equal(fetchCalls, 0, 'STATIC mode must make 0 fetch calls');
`);
});
