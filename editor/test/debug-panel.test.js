// AP-05 / CE-03 / LY-08: Read-only local debug panel UI component (invariants I5/I6/I8/I9, D-197).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { resolve } from 'node:path';
import { setupDom } from './dom.js';

setupDom();

const {
  validateDebugPanel,
  renderDebugPanel,
  mountCollapsibleDebugPanel,
} = await import('../src/index.js');

const REPO_DIR = resolve(fileURLToPath(new URL('../..', import.meta.url)));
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

/** @returns {any} Minimal valid payload matching service.debug_panel.panel_to_dict() */
function makeMinimalPayload() {
  return {
    caches: [],
    latency: [],
    disagreement: [],
    gates: {
      gates: [],
      flags: [],
      violations: [],
      passed_count: 0,
      total_gates: 0,
      results_dir_present: true,
      note: 'Read-only debug panel (I5/I6): all flags compliant with gate verdicts; no flags modified.',
    },
  };
}

/** @returns {any} Full valid payload matching service.debug_panel.panel_to_dict() */
function makeFullPayload() {
  return {
    caches: [
      {
        name: 'slow_layer',
        hits: 8,
        misses: 2,
        evictions: 1,
        size: 3,
        lookups: 10,
        hit_rate: 0.8,
      },
      {
        name: 'empty_cache',
        hits: 0,
        misses: 0,
        evictions: 0,
        size: 0,
        lookups: 0,
        hit_rate: null,
      },
    ],
    latency: [
      {
        operation: 'fast_path',
        count: 4,
        total_recorded: 12,
        min_ms: 10.5,
        p50_ms: 21.25,
        p95_ms: 48.0,
        max_ms: 52.75,
        mean_ms: 25.5,
        window_size: 200,
      },
    ],
    disagreement: [
      {
        kind: 'move',
        total: 10,
        disagreements: 2,
        rate: 0.2,
        window_size: 200,
      },
      {
        kind: 'redundancy',
        total: 0,
        disagreements: 0,
        rate: null,
        window_size: 200,
      },
    ],
    gates: {
      gates: [
        {
          gate: 'G-03',
          result_exists: true,
          passed: true,
          verdict: 'passed (operator ruling D-193)',
          bound_signals: [],
          bound_flags: [],
        },
        {
          gate: 'G-01',
          result_exists: true,
          passed: false,
          verdict: 'provisionally passed; not yet operator-ratified',
          bound_signals: ['move'],
          bound_flags: ['moves_overlay'],
        },
        {
          gate: 'G-02',
          result_exists: false,
          passed: false,
          verdict: null,
          bound_signals: [],
          bound_flags: [],
        },
      ],
      flags: [
        {
          name: 'signal_move',
          gates: ['G-01', 'G-04'],
          enabled: false,
          source: 'signal_flags',
          reason: '',
          compliant: true,
        },
        {
          name: 'premature_flag',
          gates: ['G-02'],
          enabled: true,
          source: 'flag_registry',
          reason: 'synthetic test violation',
          compliant: false,
        },
      ],
      violations: ["registry flag 'premature_flag' enabled but gate 'G-02' has not passed"],
      passed_count: 1,
      total_gates: 3,
      results_dir_present: true,
      note: 'Read-only debug panel (I5/I6): 1 I6 violation(s) detected; no flags modified.',
    },
  };
}

/** Recursively freeze an object tree to assert non-mutation (I5). */
function deepFreeze(obj) {
  if (obj && typeof obj === 'object' && !Object.isFrozen(obj)) {
    Object.freeze(obj);
    for (const value of Object.values(obj)) deepFreeze(value);
  }
  return obj;
}

test('validateDebugPanel accepts minimal and full payloads without mutating frozen inputs (I5)', () => {
  const minimal = deepFreeze(makeMinimalPayload());
  const full = deepFreeze(makeFullPayload());
  assert.doesNotThrow(() => validateDebugPanel(minimal));
  assert.doesNotThrow(() => validateDebugPanel(full));
});

test('validateDebugPanel rejects non-object payloads and missing or malformed sections', () => {
  for (const bad of [null, undefined, 'string', 42, [], true]) {
    assert.throws(() => validateDebugPanel(bad), (err) => err instanceof TypeError);
  }
  for (const section of ['caches', 'latency', 'disagreement', 'gates']) {
    const missing = makeMinimalPayload();
    delete missing[section];
    assert.throws(() => validateDebugPanel(missing), /caches|latency|disagreement|gates/);

    const wrongType = makeMinimalPayload();
    wrongType[section] = section === 'gates' ? [] : {};
    assert.throws(() => validateDebugPanel(wrongType), (err) => err instanceof TypeError);
  }
});

test('validateDebugPanel rejects NaN, Infinity, negative counts/latencies, and out-of-range rates', () => {
  for (const badNum of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
    const lat = makeFullPayload();
    lat.latency[0].p95_ms = badNum;
    assert.throws(() => validateDebugPanel(lat), RangeError);

    const cache = makeFullPayload();
    cache.caches[0].hit_rate = badNum;
    assert.throws(() => validateDebugPanel(cache), RangeError);
  }

  const negHits = makeFullPayload();
  negHits.caches[0].hits = -1;
  assert.throws(() => validateDebugPanel(negHits), RangeError);

  const negLat = makeFullPayload();
  negLat.latency[0].min_ms = -0.1;
  assert.throws(() => validateDebugPanel(negLat), RangeError);

  const negDisagree = makeFullPayload();
  negDisagree.disagreement[0].disagreements = -1;
  assert.throws(() => validateDebugPanel(negDisagree), RangeError);

  for (const badRate of [-0.01, 1.01]) {
    const badCacheRate = makeFullPayload();
    badCacheRate.caches[0].hit_rate = badRate;
    assert.throws(() => validateDebugPanel(badCacheRate), RangeError);

    const badDisagreeRate = makeFullPayload();
    badDisagreeRate.disagreement[0].rate = badRate;
    assert.throws(() => validateDebugPanel(badDisagreeRate), RangeError);
  }

  const missingField = makeFullPayload();
  delete missingField.caches[0].evictions;
  assert.throws(() => validateDebugPanel(missingField), /evictions/);
});

test('validateDebugPanel enforces Invariant I8 by rejecting aggregate quality/score keys anywhere in payload', () => {
  const forbiddenKeys = [
    'quality_score',
    'overall_score',
    'combined_score',
    'aggregate_score',
    'overall_disagreement',
    'composite_score',
  ];

  for (const key of forbiddenKeys) {
    const topLevel = makeMinimalPayload();
    topLevel[key] = 0.5;
    assert.throws(
      () => validateDebugPanel(topLevel),
      (err) => err instanceof Error && err.message.includes(key),
      `expected top-level ${key} to be rejected`,
    );

    const nested = makeFullPayload();
    nested.disagreement[0][key] = 0.25;
    assert.throws(
      () => validateDebugPanel(nested),
      (err) => err instanceof Error && err.message.includes(key),
      `expected nested ${key} to be rejected`,
    );
  }
});

test('renderDebugPanel renders all four sections with exact values, null rates as n/a, and CE-03 gate/flag states', () => {
  const payload = deepFreeze(makeFullPayload());
  const el = renderDebugPanel(payload, { document });

  assert.equal(el.tagName, 'ASIDE');
  assert.equal(el.className, 'debug-panel');
  assert.equal(el.getAttribute('aria-label'), 'Debug panel');

  // Four required sections in order
  const sections = [...el.querySelectorAll('section[data-debug-section]')];
  assert.deepEqual(
    sections.map((s) => s.getAttribute('data-debug-section')),
    ['caches', 'latency', 'disagreement', 'gates'],
  );

  // Caches section
  const cachesSec = el.querySelector('section[data-debug-section="caches"]');
  assert.ok(cachesSec.textContent.includes('slow_layer'));
  assert.ok(cachesSec.textContent.includes('80.0%'));
  assert.ok(cachesSec.textContent.includes('empty_cache'));
  assert.ok(cachesSec.textContent.includes('n/a'));

  // Latency section
  const latencySec = el.querySelector('section[data-debug-section="latency"]');
  assert.ok(latencySec.textContent.includes('fast_path'));
  assert.ok(latencySec.textContent.includes('4/12'));
  assert.ok(latencySec.textContent.includes('10.50'));
  assert.ok(latencySec.textContent.includes('21.25'));
  assert.ok(latencySec.textContent.includes('48.00'));
  assert.ok(latencySec.textContent.includes('52.75'));
  assert.ok(latencySec.textContent.includes('25.50'));

  // Disagreement section (per-kind only, no combined/overall aggregate per I8)
  const disagreeSec = el.querySelector('section[data-debug-section="disagreement"]');
  assert.ok(disagreeSec.textContent.includes('move'));
  assert.ok(disagreeSec.textContent.includes('2/10'));
  assert.ok(disagreeSec.textContent.includes('20.0%'));
  assert.ok(disagreeSec.textContent.includes('redundancy'));
  assert.ok(disagreeSec.textContent.includes('0/0'));
  assert.ok(disagreeSec.textContent.includes('n/a'));
  assert.equal(/\b(overall|combined|aggregate|composite)\b/i.test(disagreeSec.textContent), false);

  // Gates & flags section (CE-03)
  const gatesSec = el.querySelector('section[data-debug-section="gates"]');
  assert.ok(gatesSec.textContent.includes('1/3 gates passed'));
  assert.ok(gatesSec.textContent.includes('1 violation'));
  assert.ok(gatesSec.textContent.includes(payload.gates.note));

  const g03 = gatesSec.querySelector('[data-gate-id="G-03"]');
  const g01 = gatesSec.querySelector('[data-gate-id="G-01"]');
  const g02 = gatesSec.querySelector('[data-gate-id="G-02"]');
  assert.equal(g03?.getAttribute('data-gate-status'), 'passed');
  assert.equal(g01?.getAttribute('data-gate-status'), 'not-passed');
  assert.equal(g02?.getAttribute('data-gate-status'), 'no-result');
  assert.ok(g01.textContent.includes('move'));
  assert.ok(g01.textContent.includes('moves_overlay'));

  const compliantFlag = gatesSec.querySelector('[data-flag-name="signal_move"]');
  const violatingFlag = gatesSec.querySelector('[data-flag-name="premature_flag"]');
  assert.equal(compliantFlag?.getAttribute('data-flag-compliant'), 'true');
  assert.equal(violatingFlag?.getAttribute('data-flag-compliant'), 'false');

  // Read-only guarantee (I5/I6): zero mutation controls inside the debug panel
  assert.equal(el.querySelectorAll('input, select, textarea, form, button').length, 0);
});

test('renderDebugPanel renders empty-state notes when sections have no entries', () => {
  const el = renderDebugPanel(makeMinimalPayload(), { document });
  for (const name of ['caches', 'latency', 'disagreement']) {
    const sec = el.querySelector(`section[data-debug-section="${name}"]`);
    assert.ok(sec.textContent.trim().length > 0);
    assert.equal(sec.querySelectorAll('tbody tr').length, 0);
  }
});

test('renderDebugPanel renders hostile XSS payloads strictly as inert text (zero injected elements)', () => {
  const xss = makeFullPayload();
  xss.caches[0].name = '<script>window.__xss=1</script><img src=x onerror=alert(1)>';
  xss.latency[0].operation = '<svg onload=alert(2)>';
  xss.disagreement[0].kind = '<b>kind</b>';
  xss.gates.note = '<iframe src="javascript:alert(3)"></iframe>';
  xss.gates.gates[0].verdict = '<img src=x onerror=alert(4)>';
  xss.gates.flags[0].reason = '<script>alert(5)</script>';

  const el = renderDebugPanel(xss, { document });
  assert.equal(el.querySelectorAll('script, img, svg, iframe, b').length, 0);
  assert.ok(el.textContent.includes('<script>window.__xss=1</script>'));
  assert.ok(el.textContent.includes('<svg onload=alert(2)>'));
  assert.ok(el.textContent.includes('<iframe src="javascript:alert(3)"></iframe>'));
});

test('mountCollapsibleDebugPanel starts collapsed, toggles, preserves open state across update, and cleans up on destroy', () => {
  const container = document.body.appendChild(document.createElement('div'));
  try {
    const handle = mountCollapsibleDebugPanel(container, makeMinimalPayload(), { document });
    const toggle = container.querySelector('button.debug-panel-toggle');
    assert.ok(toggle, 'toggle button mounted');
    assert.equal(toggle.getAttribute('type'), 'button');
    assert.equal(toggle.getAttribute('aria-expanded'), 'false');
    assert.equal(toggle.textContent, 'Show debug panel');
    assert.equal(handle.isOpen(), false);

    const bodyId = toggle.getAttribute('aria-controls');
    const body = bodyId ? container.querySelector(`#${bodyId}`) : null;
    assert.ok(body, 'controlled body element exists');
    assert.equal(body.hidden, true);
    assert.ok(body.querySelector('aside.debug-panel'));

    // Click to open
    toggle.click();
    assert.equal(handle.isOpen(), true);
    assert.equal(toggle.getAttribute('aria-expanded'), 'true');
    assert.equal(toggle.textContent, 'Hide debug panel');
    assert.equal(body.hidden, false);

    // Update payload while open -> preserves open state and refreshes content
    handle.update(makeFullPayload());
    assert.equal(handle.isOpen(), true);
    assert.equal(toggle.getAttribute('aria-expanded'), 'true');
    assert.equal(body.hidden, false);
    assert.ok(body.textContent.includes('slow_layer'));
    assert.ok(body.textContent.includes('fast_path'));

    // Programmatic setOpen(false)
    handle.setOpen(false);
    assert.equal(handle.isOpen(), false);
    assert.equal(toggle.getAttribute('aria-expanded'), 'false');
    assert.equal(toggle.textContent, 'Show debug panel');
    assert.equal(body.hidden, true);

    // Update while closed -> stays closed
    handle.update(makeMinimalPayload());
    assert.equal(handle.isOpen(), false);
    assert.equal(body.hidden, true);

    // Destroy detaches listeners and empties container
    handle.destroy();
    assert.equal(container.childNodes.length, 0);
    // Idempotent second destroy
    assert.doesNotThrow(() => handle.destroy());
  } finally {
    container.remove();
  }
});

test('real Python<->JS contract: service.debug_panel.panel_to_json renders cleanly in renderDebugPanel', () => {
  const pyCode = [
    'from pathlib import Path',
    'from analysis.disagreement_monitor import DisagreementMonitor',
    'from analysis.signals import Signal',
    'from analysis.slow_cache import SlowLayerCache',
    'from service.debug_panel import LatencyTracker, build_debug_panel, panel_to_json',
    'cache = SlowLayerCache(max_entries=8)',
    'cache.put("c1", "ctx1", {"ok": True})',
    'assert cache.get("c1", "ctx1") == {"ok": True}',
    'assert cache.get("c2", "ctx2") is None',
    'tracker = LatencyTracker(window_size=50)',
    'tracker.record("embed", 12.5)',
    'tracker.record("embed", 27.5)',
    'mon = DisagreementMonitor(window_size=50)',
    'mon.observe(',
    '    Signal(node_id="n1", level="paragraph", kind="move", value="claim", confidence=0.8, method_ref="m@1", layer="provisional", computed_at="2026-12-26T00:00:00Z"),',
    '    Signal(node_id="n1", level="paragraph", kind="move", value="evidence", confidence=0.9, method_ref="m@1", layer="confirmed", computed_at="2026-12-26T00:00:00Z"),',
    '    content_hash="h1",',
    ')',
    'mon.observe(',
    '    Signal(node_id="n2", level="paragraph", kind="move", value="claim", confidence=0.8, method_ref="m@1", layer="provisional", computed_at="2026-12-26T00:00:00Z"),',
    '    Signal(node_id="n2", level="paragraph", kind="move", value="claim", confidence=0.9, method_ref="m@1", layer="confirmed", computed_at="2026-12-26T00:00:00Z"),',
    '    content_hash="h2",',
    ')',
    'panel = build_debug_panel(',
    '    caches={"slow_layer": cache},',
    '    latency=tracker,',
    '    disagreement=mon,',
    '    results_dir=Path("experiments/results"),',
    ')',
    'print(panel_to_json(panel), end="")',
  ].join('\n');

  const res = spawnSync(PYTHON_BIN, ['-c', pyCode], {
    cwd: REPO_DIR,
    encoding: 'utf8',
    timeout: 20_000,
  });
  assert.equal(res.status, 0, `Python producer failed (${PYTHON_BIN}): ${res.stderr}`);
  const payload = JSON.parse(res.stdout);

  assert.doesNotThrow(() => validateDebugPanel(payload));
  const el = renderDebugPanel(payload, { document });

  // Real experiments/results/: G-03 and G-04 are passed, 0 violations
  const g03 = el.querySelector('[data-gate-id="G-03"]');
  const g04 = el.querySelector('[data-gate-id="G-04"]');
  assert.equal(g03?.getAttribute('data-gate-status'), 'passed');
  assert.equal(g04?.getAttribute('data-gate-status'), 'passed');
  const gatesSec = el.querySelector('section[data-debug-section="gates"]');
  assert.ok(gatesSec.textContent.includes('2/12 gates passed'));
  assert.ok(gatesSec.textContent.includes('0 violation(s)'));

  // Exact cache telemetry from SlowLayerCache: 1 hit, 1 miss, 50.0%
  const cachesSec = el.querySelector('section[data-debug-section="caches"]');
  assert.ok(cachesSec.textContent.includes('slow_layer'));
  assert.ok(cachesSec.textContent.includes('50.0%'));

  // Exact latency telemetry from LatencyTracker: 2/2, min 12.50, max 27.50, mean 20.00
  const latencySec = el.querySelector('section[data-debug-section="latency"]');
  assert.ok(latencySec.textContent.includes('embed'));
  assert.ok(latencySec.textContent.includes('2/2'));
  assert.ok(latencySec.textContent.includes('12.50'));
  assert.ok(latencySec.textContent.includes('27.50'));
  assert.ok(latencySec.textContent.includes('20.00'));

  // Exact disagreement telemetry from DisagreementMonitor: move 1/2, 50.0%
  const disagreeSec = el.querySelector('section[data-debug-section="disagreement"]');
  assert.ok(disagreeSec.textContent.includes('move'));
  assert.ok(disagreeSec.textContent.includes('1/2'));
  assert.ok(disagreeSec.textContent.includes('50.0%'));
});
