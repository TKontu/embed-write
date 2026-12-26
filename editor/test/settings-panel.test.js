// AP-04: Browser-safe Stage-1 settings panel UI component tests (invariants I6/I8/I9, D-197).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { resolve } from 'node:path';
import { setupDom } from './dom.js';

setupDom();

const {
  SETTINGS_SCHEMA_VERSION,
  VALID_THEMES,
  VALID_PERFORMANCE_TIERS,
  VALID_GRANULARITIES,
  validateSettings,
  renderSettingsPanel,
  mountCollapsibleSettingsPanel,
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

/** @returns {any} Valid default settings matching service.settings.default_settings().to_dict() */
function makeValidSettings() {
  return {
    schema_version: 1,
    models: {
      embedding_model: 'local-default',
      fast_classifier: null,
      slow_llm_model: 'local-default',
      local_endpoint: 'http://127.0.0.1:8000',
      remote_endpoint: null,
    },
    overlay_defaults: {
      enabled: true,
      granularity: 'sentence',
      signals: {
        claim_support: false,
        cohesion: false,
        move: false,
        redundancy: false,
        section_order: false,
      },
    },
    theme: 'system',
    performance_tier: 'balanced',
    remote_model_opt_in: false,
    remote_allowed_hosts: [],
  };
}

/** Recursively freeze an object tree to assert non-mutation. */
function deepFreeze(obj) {
  if (obj && typeof obj === 'object' && !Object.isFrozen(obj)) {
    Object.freeze(obj);
    for (const value of Object.values(obj)) deepFreeze(value);
  }
  return obj;
}

test('exported schema constants are frozen and match service/settings.py', () => {
  assert.equal(SETTINGS_SCHEMA_VERSION, 1);
  assert.deepEqual(VALID_THEMES, ['light', 'dark', 'system']);
  assert.deepEqual(VALID_PERFORMANCE_TIERS, ['fast', 'balanced', 'thorough']);
  assert.deepEqual(VALID_GRANULARITIES, ['sentence', 'paragraph', 'section']);
  assert.equal(Object.isFrozen(VALID_THEMES), true);
  assert.equal(Object.isFrozen(VALID_PERFORMANCE_TIERS), true);
  assert.equal(Object.isFrozen(VALID_GRANULARITIES), true);
});

test('validateSettings accepts valid defaults, does not mutate frozen inputs, and returns defensive copy', () => {
  const input = deepFreeze(makeValidSettings());
  const validated = validateSettings(input);
  assert.deepEqual(validated, input);
  assert.notEqual(validated, input);
  assert.notEqual(validated.models, input.models);
  assert.notEqual(validated.overlay_defaults, input.overlay_defaults);
  assert.notEqual(validated.overlay_defaults.signals, input.overlay_defaults.signals);
  assert.notEqual(validated.remote_allowed_hosts, input.remote_allowed_hosts);
});

test('validateSettings rejects non-objects, unknown keys, missing keys, wrong schema_version, bad enums, and non-booleans', () => {
  for (const bad of [null, undefined, 'str', 123, [], true]) {
    assert.throws(() => validateSettings(bad), TypeError);
  }

  // Unknown key at top level, models, and overlay_defaults
  const extraTop = { ...makeValidSettings(), extra_key: true };
  assert.throws(() => validateSettings(extraTop), /unknown/i);

  const extraModel = makeValidSettings();
  extraModel.models.unknown_model = 'x';
  assert.throws(() => validateSettings(extraModel), /unknown/i);

  const extraOverlay = makeValidSettings();
  extraOverlay.overlay_defaults.extra = 1;
  assert.throws(() => validateSettings(extraOverlay), /unknown/i);

  // Missing key
  const missingTheme = makeValidSettings();
  delete missingTheme.theme;
  assert.throws(() => validateSettings(missingTheme), /missing/i);

  const missingEndpoint = makeValidSettings();
  delete missingEndpoint.models.local_endpoint;
  assert.throws(() => validateSettings(missingEndpoint), /missing/i);

  const missingSignals = makeValidSettings();
  delete missingSignals.overlay_defaults.signals;
  assert.throws(() => validateSettings(missingSignals), /missing/i);

  // Wrong schema_version
  for (const badVer of [0, 2, 1.5, '1', true, null]) {
    const s = makeValidSettings();
    s.schema_version = badVer;
    assert.throws(() => validateSettings(s), /schema_version/i);
  }

  // Invalid enums
  const badTheme = makeValidSettings();
  badTheme.theme = 'solarized';
  assert.throws(() => validateSettings(badTheme), /theme/i);

  const badTier = makeValidSettings();
  badTier.performance_tier = 'turbo';
  assert.throws(() => validateSettings(badTier), /performance_tier/i);

  const badGranularity = makeValidSettings();
  badGranularity.overlay_defaults.granularity = 'document';
  assert.throws(() => validateSettings(badGranularity), /granularity/i);

  // Non-boolean flags
  const badEnabled = makeValidSettings();
  badEnabled.overlay_defaults.enabled = 'yes';
  assert.throws(() => validateSettings(badEnabled), TypeError);

  const badOptIn = makeValidSettings();
  badOptIn.remote_model_opt_in = 1;
  assert.throws(() => validateSettings(badOptIn), TypeError);

  const badSignalVal = makeValidSettings();
  badSignalVal.overlay_defaults.signals.move = 'true';
  assert.throws(() => validateSettings(badSignalVal), TypeError);

  // Empty required strings
  const emptyEmbed = makeValidSettings();
  emptyEmbed.models.embedding_model = '   ';
  assert.throws(() => validateSettings(emptyEmbed), /embedding_model/i);

  const emptyFast = makeValidSettings();
  emptyFast.models.fast_classifier = '';
  assert.throws(() => validateSettings(emptyFast), /fast_classifier/i);
});

test('validateSettings enforces Invariant I8 by recursively rejecting aggregate/score keys case-insensitively', () => {
  const forbidden = [
    'quality_score',
    'OVERALL_SCORE',
    'Combined_Score',
    'aggregate_score',
    'overall_disagreement',
    'composite_score',
    'writing_score',
  ];

  for (const key of forbidden) {
    const top = makeValidSettings();
    top[key] = 0.8;
    assert.throws(
      () => validateSettings(top),
      (err) => err instanceof RangeError && err.message.includes('I8') && err.message.includes(key),
    );

    const nested = makeValidSettings();
    nested.overlay_defaults.signals[key] = false;
    assert.throws(
      () => validateSettings(nested),
      (err) => err instanceof RangeError && err.message.includes('I8') && err.message.includes(key),
    );
  }
});

test('validateSettings enforces Invariant I9 offline-first loopback and remote opt-in rules', () => {
  // Valid loopback local endpoints
  for (const ep of [
    'http://127.0.0.1:8000',
    'https://localhost:8443/api',
    'http://[::1]:9292',
    'http://LOCALHOST.:8000',
  ]) {
    const s = makeValidSettings();
    s.models.local_endpoint = ep;
    assert.doesNotThrow(() => validateSettings(s), `expected loopback endpoint ${ep} to pass`);
  }

  // Rejected non-loopback or mapped loopback local endpoints
  for (const badEp of [
    'http://[::ffff:127.0.0.1]:8000',
    'https://api.example.com/v1',
    'http://192.168.1.10:8000',
    'ftp://127.0.0.1:8000',
    'not-a-url',
  ]) {
    const s = makeValidSettings();
    s.models.local_endpoint = badEp;
    assert.throws(() => validateSettings(s), /local_endpoint|I9|loopback|scheme/i, `expected ${badEp} to fail`);
  }

  // remote_model_opt_in = false rejects non-null remote_endpoint or non-empty remote_allowed_hosts
  const remoteEpWithoutOptIn = makeValidSettings();
  remoteEpWithoutOptIn.models.remote_endpoint = 'https://api.example.com/v1';
  assert.throws(() => validateSettings(remoteEpWithoutOptIn), /I9|remote_endpoint/i);

  const remoteHostsWithoutOptIn = makeValidSettings();
  remoteHostsWithoutOptIn.remote_allowed_hosts = ['api.example.com'];
  assert.throws(() => validateSettings(remoteHostsWithoutOptIn), /I9|remote_allowed_hosts/i);

  // remote_model_opt_in = true requires non-empty remote_allowed_hosts
  const optInNoHosts = makeValidSettings();
  optInNoHosts.remote_model_opt_in = true;
  assert.throws(() => validateSettings(optInNoHosts), /I9|remote_allowed_hosts/i);

  // remote_model_opt_in = true with non-empty remote_allowed_hosts but remote_endpoint = null -> rejected (PR #1929 parity with service/settings.py:318-322)
  const optInNullEndpoint = makeValidSettings();
  optInNullEndpoint.remote_model_opt_in = true;
  optInNullEndpoint.remote_allowed_hosts = ['api.example.com'];
  optInNullEndpoint.models.remote_endpoint = null;
  assert.throws(
    () => validateSettings(optInNullEndpoint),
    (err) => err instanceof RangeError && /remote_endpoint/i.test(err.message) && /I9/i.test(err.message),
  );

  // Valid remote_model_opt_in = true with normalized/deduplicated hosts and matching endpoint
  const optInValid = makeValidSettings();
  optInValid.remote_model_opt_in = true;
  optInValid.remote_allowed_hosts = [' API.Example.COM. ', 'api.example.com', '[2001:db8::1]'];
  optInValid.models.remote_endpoint = 'https://api.example.com/v1';
  const normalized = validateSettings(optInValid);
  assert.deepEqual(normalized.remote_allowed_hosts, ['api.example.com', '2001:db8::1']);
  assert.equal(normalized.models.remote_endpoint, 'https://api.example.com/v1');

  // remote_endpoint host not in remote_allowed_hosts -> rejected
  const optInHostMismatch = makeValidSettings();
  optInHostMismatch.remote_model_opt_in = true;
  optInHostMismatch.remote_allowed_hosts = ['api.example.com'];
  optInHostMismatch.models.remote_endpoint = 'https://other.example.com/v1';
  assert.throws(() => validateSettings(optInHostMismatch), /I9|remote_endpoint|allowed/i);

  // Invalid host syntax in remote_allowed_hosts
  for (const badHost of ['', '   ', 'api.example.com/path', 'user@host', 'host?q=1', 'host#frag', 'a b']) {
    const s = makeValidSettings();
    s.remote_model_opt_in = true;
    s.remote_allowed_hosts = [badHost];
    assert.throws(() => validateSettings(s), /remote_allowed_hosts/i);
  }
});

test('validateSettings and renderSettingsPanel enforce Invariant I6 gate locks', () => {
  const signalGates = {
    move: ['G-01', 'G-04'],
    redundancy: ['G-04'],
    cohesion: ['G-05'],
  };
  const passedGates = ['G-03', 'G-04'];

  // Enabling signal with unpassed gate throws RangeError naming signal and unpassed gate
  const blocked = makeValidSettings();
  blocked.overlay_defaults.signals.move = true;
  assert.throws(
    () => validateSettings(blocked, { signalGates, passedGates }),
    (err) => err instanceof RangeError && err.message.includes('move') && err.message.includes('G-01'),
  );

  // Enabling signal whose gates all passed succeeds
  const allowed = makeValidSettings();
  allowed.overlay_defaults.signals.redundancy = true;
  assert.doesNotThrow(() => validateSettings(allowed, { signalGates, passedGates }));

  // Rendered panel locks unpassed-gate signals with disabled=true and data-gate-locked="true"
  const el = renderSettingsPanel(allowed, { document, signalGates, passedGates });
  const moveCb = el.querySelector('input[data-setting-signal="move"]');
  const cohesionCb = el.querySelector('input[data-setting-signal="cohesion"]');
  const redundancyCb = el.querySelector('input[data-setting-signal="redundancy"]');

  assert.ok(moveCb && cohesionCb && redundancyCb);
  assert.equal(moveCb.disabled, true);
  assert.equal(moveCb.getAttribute('data-gate-locked'), 'true');
  assert.ok(moveCb.closest('label, .settings-signal-item')?.textContent.includes('G-01'));

  assert.equal(cohesionCb.disabled, true);
  assert.equal(cohesionCb.getAttribute('data-gate-locked'), 'true');
  assert.ok(cohesionCb.closest('label, .settings-signal-item')?.textContent.includes('G-05'));

  assert.equal(redundancyCb.disabled, false);
  assert.equal(redundancyCb.getAttribute('data-gate-locked'), 'false');
  assert.equal(redundancyCb.checked, true);
});

test('renderSettingsPanel renders XSS payloads strictly as inert text (zero injected elements)', () => {
  const xss = makeValidSettings();
  xss.models.embedding_model = '<script>window.__xss=1</script>';
  xss.models.fast_classifier = '<img src=x onerror=alert(1)>';
  xss.models.slow_llm_model = '<svg onload=alert(2)>';
  xss.remote_model_opt_in = true;
  xss.remote_allowed_hosts = ['api.example.com'];
  xss.models.remote_endpoint = 'https://api.example.com/?q=<img%20onerror=alert(3)>';

  const el = renderSettingsPanel(xss, { document });
  assert.equal(el.querySelectorAll('script, img, svg, iframe').length, 0);

  const embedInput = el.querySelector('input[data-setting-field="models.embedding_model"]');
  const fastInput = el.querySelector('input[data-setting-field="models.fast_classifier"]');
  assert.equal(embedInput?.value, '<script>window.__xss=1</script>');
  assert.equal(fastInput?.value, '<img src=x onerror=alert(1)>');
});

test('renderSettingsPanel handles interactive onChange, [role="alert"] validation errors, and readOnly mode', () => {
  const emitted = [];
  const initial = makeValidSettings();
  const el = renderSettingsPanel(initial, {
    document,
    onChange: (next) => emitted.push(next),
  });

  assert.equal(el.tagName, 'SECTION');
  assert.equal(el.className, 'settings-panel');
  assert.equal(el.getAttribute('aria-label'), 'Settings');

  const alertEl = el.querySelector('[role="alert"]');
  assert.ok(alertEl, 'error alert region exists');
  assert.equal(alertEl.hidden, true);
  assert.equal(alertEl.textContent, '');

  // Remote inputs start disabled when remote_model_opt_in is false
  const remoteEp = el.querySelector('input[data-setting-field="models.remote_endpoint"]');
  const remoteHosts = el.querySelector('input[data-setting-field="remote_allowed_hosts"]');
  assert.equal(remoteEp.disabled, true);
  assert.equal(remoteHosts.disabled, true);

  // Valid change emits validated settings via onChange
  const themeSelect = el.querySelector('select[data-setting-field="theme"]');
  themeSelect.value = 'dark';
  themeSelect.dispatchEvent(new window.Event('change', { bubbles: true }));
  assert.equal(emitted.length, 1);
  assert.equal(emitted[0].theme, 'dark');
  assert.equal(alertEl.hidden, true);

  // Invalid change displays message in [role="alert"] and does NOT call onChange
  const localEp = el.querySelector('input[data-setting-field="models.local_endpoint"]');
  localEp.value = 'https://evil.example.com/v1';
  localEp.dispatchEvent(new window.Event('change', { bubbles: true }));
  assert.equal(emitted.length, 1);
  assert.equal(alertEl.hidden, false);
  assert.ok(alertEl.textContent.length > 0);

  // Fixing the input clears [role="alert"] and emits next valid settings
  localEp.value = 'http://localhost:9292';
  localEp.dispatchEvent(new window.Event('change', { bubbles: true }));
  assert.equal(emitted.length, 2);
  assert.equal(emitted[1].models.local_endpoint, 'http://localhost:9292');
  assert.equal(alertEl.hidden, true);

  // Toggling remote_model_opt_in on enables remote controls and alerts until BOTH hosts and remote_endpoint are provided
  const optInCb = el.querySelector('input[data-setting-field="remote_model_opt_in"]');
  optInCb.checked = true;
  optInCb.dispatchEvent(new window.Event('change', { bubbles: true }));
  assert.equal(remoteEp.disabled, false);
  assert.equal(remoteHosts.disabled, false);
  assert.equal(emitted.length, 2);
  assert.equal(alertEl.hidden, false);

  // Providing only remote_allowed_hosts while remote_endpoint is empty keeps alert visible and form usable without firing onChange
  remoteHosts.value = 'api.example.com';
  remoteHosts.dispatchEvent(new window.Event('change', { bubbles: true }));
  assert.equal(emitted.length, 2);
  assert.equal(alertEl.hidden, false);
  assert.match(alertEl.textContent, /remote_endpoint/i);
  assert.equal(remoteEp.disabled, false);
  assert.equal(remoteHosts.disabled, false);

  // Providing matching remote_endpoint clears alert and emits valid settings
  remoteEp.value = 'https://api.example.com/v1';
  remoteEp.dispatchEvent(new window.Event('change', { bubbles: true }));
  assert.equal(emitted.length, 3);
  assert.equal(emitted[2].remote_model_opt_in, true);
  assert.deepEqual(emitted[2].remote_allowed_hosts, ['api.example.com']);
  assert.equal(emitted[2].models.remote_endpoint, 'https://api.example.com/v1');
  assert.equal(alertEl.hidden, true);

  // Toggling remote_model_opt_in off disables and clears remote fields cleanly
  optInCb.checked = false;
  optInCb.dispatchEvent(new window.Event('change', { bubbles: true }));
  assert.equal(remoteEp.disabled, true);
  assert.equal(remoteHosts.disabled, true);
  assert.equal(emitted.length, 4);
  assert.equal(emitted[3].remote_model_opt_in, false);
  assert.deepEqual(emitted[3].remote_allowed_hosts, []);
  assert.equal(emitted[3].models.remote_endpoint, null);

  // readOnly: true disables every input and select
  const ro = renderSettingsPanel(makeValidSettings(), { document, readOnly: true });
  const controls = [...ro.querySelectorAll('input, select')];
  assert.ok(controls.length > 0);
  for (const ctrl of controls) {
    assert.equal(ctrl.disabled, true);
  }
});

test('mountCollapsibleSettingsPanel starts collapsed, supports initialOpen, toggles, updates, and destroys cleanly', () => {
  const container = document.body.appendChild(document.createElement('div'));
  try {
    const handle = mountCollapsibleSettingsPanel(container, makeValidSettings(), { document });
    assert.ok(handle.element);
    assert.ok(handle.toggleButton);
    assert.ok(handle.panelContainer);
    assert.equal(handle.isOpen(), false);
    assert.equal(handle.toggleButton.getAttribute('aria-expanded'), 'false');
    assert.equal(handle.panelContainer.hidden, true);

    // Toggle open
    handle.toggleButton.click();
    assert.equal(handle.isOpen(), true);
    assert.equal(handle.toggleButton.getAttribute('aria-expanded'), 'true');
    assert.equal(handle.panelContainer.hidden, false);

    // Update while open preserves open state
    const updated = makeValidSettings();
    updated.theme = 'dark';
    handle.update(updated);
    assert.equal(handle.isOpen(), true);
    assert.equal(handle.panelContainer.hidden, false);
    assert.equal(
      handle.panelContainer.querySelector('select[data-setting-field="theme"]')?.value,
      'dark',
    );

    // setOpen(false)
    handle.setOpen(false);
    assert.equal(handle.isOpen(), false);
    assert.equal(handle.panelContainer.hidden, true);

    // destroy removes listeners and detaches cleanly; post-destroy update() is a safe no-op
    handle.destroy();
    assert.equal(container.childNodes.length, 0);
    assert.doesNotThrow(() => handle.update(makeValidSettings()));
    assert.doesNotThrow(() => handle.destroy());

    // initialOpen: true starts expanded
    const openHandle = mountCollapsibleSettingsPanel(container, makeValidSettings(), {
      document,
      initialOpen: true,
    });
    assert.equal(openHandle.isOpen(), true);
    assert.equal(openHandle.toggleButton.getAttribute('aria-expanded'), 'true');
    assert.equal(openHandle.panelContainer.hidden, false);
    openHandle.destroy();
  } finally {
    container.remove();
  }
});

test('real Python<->JS contract: service.settings default_settings() and round-trip validate_settings()', () => {
  // 1. Export default settings from Python service.settings
  const dumpPy = [
    'import json',
    'from service.settings import default_settings, settings_to_dict',
    'print(json.dumps(settings_to_dict(default_settings())), end="")',
  ].join('\n');

  const dumpRes = spawnSync(PYTHON_BIN, ['-c', dumpPy], {
    cwd: REPO_DIR,
    encoding: 'utf8',
    timeout: 20_000,
  });
  assert.equal(dumpRes.status, 0, `Python default_settings failed (${PYTHON_BIN}): ${dumpRes.stderr}`);
  const pyDefaults = JSON.parse(dumpRes.stdout);

  const validatedDefaults = validateSettings(pyDefaults);
  assert.equal(validatedDefaults.schema_version, 1);
  const el = renderSettingsPanel(validatedDefaults, { document });
  assert.equal(el.tagName, 'SECTION');

  // 2. Build modified valid settings in JS (redundancy enabled under G-04 + remote opt-in)
  const modified = validateSettings(
    {
      ...validatedDefaults,
      theme: 'dark',
      performance_tier: 'thorough',
      remote_model_opt_in: true,
      remote_allowed_hosts: ['api.example.com'],
      models: {
        ...validatedDefaults.models,
        fast_classifier: 'modernbert-v1',
        remote_endpoint: 'https://api.example.com/v1/chat',
      },
      overlay_defaults: {
        ...validatedDefaults.overlay_defaults,
        granularity: 'paragraph',
        signals: {
          ...validatedDefaults.overlay_defaults.signals,
          redundancy: true,
        },
      },
    },
    {
      signalGates: { redundancy: ['G-04'] },
      passedGates: ['G-03', 'G-04'],
    },
  );

  // 3. Round-trip back into Python service.settings.validate_settings with real experiments/results/
  const verifyPy = [
    'import json, sys',
    'from pathlib import Path',
    'from service.settings import settings_to_dict, validate_settings',
    'raw = json.loads(sys.stdin.read())',
    'validated = validate_settings(raw, results_dir=Path("experiments/results"))',
    'print(json.dumps(settings_to_dict(validated)), end="")',
  ].join('\n');

  const verifyRes = spawnSync(PYTHON_BIN, ['-c', verifyPy], {
    cwd: REPO_DIR,
    input: JSON.stringify(modified),
    encoding: 'utf8',
    timeout: 20_000,
  });
  assert.equal(verifyRes.status, 0, `Python validate_settings failed (${PYTHON_BIN}): ${verifyRes.stderr}`);
  const roundTripped = JSON.parse(verifyRes.stdout);
  assert.deepEqual(roundTripped, modified);

  // 4. Python<->JS parity: remote_model_opt_in === true + remote_endpoint === null rejected by BOTH
  const optInNullEp = {
    ...validatedDefaults,
    remote_model_opt_in: true,
    remote_allowed_hosts: ['api.example.com'],
    models: {
      ...validatedDefaults.models,
      remote_endpoint: null,
    },
  };
  assert.throws(() => validateSettings(optInNullEp), RangeError);

  const rejectPy = [
    'import json, sys',
    'from pathlib import Path',
    'from service.settings import SettingsError, validate_settings',
    'raw = json.loads(sys.stdin.read())',
    'try:',
    '    validate_settings(raw, results_dir=Path("experiments/results"))',
    'except SettingsError as exc:',
    '    print(str(exc), end="")',
    '    sys.exit(0)',
    'sys.exit(1)',
  ].join('\n');

  const rejectRes = spawnSync(PYTHON_BIN, ['-c', rejectPy], {
    cwd: REPO_DIR,
    input: JSON.stringify(optInNullEp),
    encoding: 'utf8',
    timeout: 20_000,
  });
  assert.equal(rejectRes.status, 0, `Python validate_settings should reject remote_endpoint=null: ${rejectRes.stderr}`);
  assert.match(rejectRes.stdout, /remote_endpoint/i);
});
