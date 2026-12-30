// AP-04: Opt-in local settings endpoint (GET/PUT /api/settings) and Python<->Node persistence tests.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { mkdtemp, readFile, rm, stat, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { join, resolve } from 'node:path';
import { createDemoServer, defaultStage1Settings, startServer } from '../demo/server.js';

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

test('GET and PUT /api/settings return 503 when settingsFile is not configured; other methods return 405', async () => {
  const run = await startServer({ port: 0 });
  try {
    const getRes = await fetch(`${run.url}api/settings`);
    assert.equal(getRes.status, 503);
    const getBody = await getRes.json();
    assert.equal(getBody.enabled, false);
    assert.match(getBody.error, /not configured/i);

    const putRes = await fetch(`${run.url}api/settings`, {
      method: 'PUT',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({}),
    });
    assert.equal(putRes.status, 503);
    const putBody = await putRes.json();
    assert.equal(putBody.enabled, false);

    const postRes = await fetch(`${run.url}api/settings`, { method: 'POST' });
    assert.equal(postRes.status, 405);

    const delRes = await fetch(`${run.url}api/settings`, { method: 'DELETE' });
    assert.equal(delRes.status, 405);
  } finally {
    await run.close();
  }
});

test('GET /api/settings returns Stage-1 defaults and real signal_gates/passed_gates when file does not exist yet', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'ew-settings-'));
  const settingsFile = join(dir, 'settings.json');
  const run = await createDemoServer({ port: 0, settingsFile });
  try {
    const res = await fetch(`${run.url}api/settings`);
    assert.equal(res.status, 200);
    const body = await res.json();
    assert.equal(body.enabled, true);
    assert.equal(body.settings.schema_version, 1);
    assert.equal(body.settings.models.embedding_model, 'BAAI/bge-m3');
    assert.equal(body.settings.models.local_endpoint, 'http://127.0.0.1:8123');
    assert.equal(body.settings.models.remote_endpoint, null);
    assert.equal(body.settings.remote_model_opt_in, false);
    assert.deepEqual(body.settings.remote_allowed_hosts, []);
    assert.equal(defaultStage1Settings().overlay_defaults.granularity, 'sentence');
    assert.equal(body.settings.overlay_defaults.granularity, 'sentence');
    for (const [kind, enabled] of Object.entries(body.settings.overlay_defaults.signals)) {
      assert.equal(enabled, false, `signal ${kind} must default to false (I6)`);
    }
    assert.ok(Array.isArray(body.passed_gates));
    assert.ok(body.passed_gates.includes('G-03'), 'G-03 should be passed');
    assert.ok(body.passed_gates.includes('G-04'), 'G-04 should be passed');
    assert.ok(!body.passed_gates.includes('G-01'), 'G-01 should not be passed');
    assert.deepEqual(body.signal_gates.move, ['G-01', 'G-04']);
    assert.deepEqual(body.signal_gates.redundancy, ['G-04']);
  } finally {
    await run.close();
    await rm(dir, { recursive: true, force: true });
  }
});

test('PUT /api/settings enforces validation (JSON, exact keys, I6, I8, I9), refuses symlinks, and persists atomically', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'ew-settings-put-'));
  const settingsFile = join(dir, 'settings.json');
  const run = await startServer({ port: 0, settingsFile });
  try {
    const initial = await (await fetch(`${run.url}api/settings`)).json();

    // 1. Invalid JSON -> 400
    const badJson = await fetch(`${run.url}api/settings`, {
      method: 'PUT',
      headers: { 'content-type': 'application/json' },
      body: '{not-json',
    });
    assert.equal(badJson.status, 400);

    // 2. Unknown key -> 400
    const extraKey = structuredClone(initial.settings);
    extraKey.extra_field = true;
    const resExtra = await fetch(`${run.url}api/settings`, {
      method: 'PUT',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(extraKey),
    });
    assert.equal(resExtra.status, 400);

    // 3. I8 aggregate score key -> 400
    const i8Payload = structuredClone(initial.settings);
    i8Payload.quality_score = 0.9;
    const resI8 = await fetch(`${run.url}api/settings`, {
      method: 'PUT',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(i8Payload),
    });
    assert.equal(resI8.status, 400);
    assert.match((await resI8.json()).error, /I8|quality_score/i);

    // 4. I6 unpassed gate signal -> 400
    const i6Payload = structuredClone(initial.settings);
    i6Payload.overlay_defaults.signals.move = true;
    const resI6 = await fetch(`${run.url}api/settings`, {
      method: 'PUT',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(i6Payload),
    });
    assert.equal(resI6.status, 400);
    assert.match((await resI6.json()).error, /I6|G-01|move/i);

    // 5. I9 non-loopback local_endpoint -> 400
    const i9Loopback = structuredClone(initial.settings);
    i9Loopback.models.local_endpoint = 'https://evil.example.com/v1';
    const resI9Local = await fetch(`${run.url}api/settings`, {
      method: 'PUT',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(i9Loopback),
    });
    assert.equal(resI9Local.status, 400);

    // 6. I9 remote_model_opt_in = true with remote_endpoint = null -> 400
    const i9NullRemote = structuredClone(initial.settings);
    i9NullRemote.remote_model_opt_in = true;
    i9NullRemote.remote_allowed_hosts = ['api.example.com'];
    i9NullRemote.models.remote_endpoint = null;
    const resI9Null = await fetch(`${run.url}api/settings`, {
      method: 'PUT',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(i9NullRemote),
    });
    assert.equal(resI9Null.status, 400);

    // 7. Valid PUT persists atomically with 0o600 permissions and returns 200
    const validUpdate = structuredClone(initial.settings);
    validUpdate.theme = 'dark';
    validUpdate.performance_tier = 'thorough';
    validUpdate.overlay_defaults.granularity = 'paragraph';
    validUpdate.overlay_defaults.signals.redundancy = true; // G-04 is passed
    const putOk = await fetch(`${run.url}api/settings`, {
      method: 'PUT',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(validUpdate),
    });
    assert.equal(putOk.status, 200);
    const putBody = await putOk.json();
    assert.equal(putBody.enabled, true);
    assert.equal(putBody.settings.theme, 'dark');
    assert.equal(putBody.settings.overlay_defaults.signals.redundancy, true);

    const fileStat = await stat(settingsFile);
    assert.equal(fileStat.mode & 0o777, 0o600);

    const persisted = JSON.parse(await readFile(settingsFile, 'utf8'));
    assert.deepEqual(persisted, putBody.settings);

    // 8. Subsequent GET returns persisted settings
    const getAfter = await (await fetch(`${run.url}api/settings`)).json();
    assert.deepEqual(getAfter.settings, putBody.settings);
  } finally {
    await run.close();
    await rm(dir, { recursive: true, force: true });
  }
});

test('GET and PUT /api/settings refuse symlinks and corrupt files without leaking raw contents', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'ew-settings-sec-'));
  const target = join(dir, 'secret.txt');
  const linkPath = join(dir, 'settings-link.json');
  const corruptPath = join(dir, 'settings-corrupt.json');
  await writeFile(target, 'TOP_SECRET_MARKER_DO_NOT_LEAK', 'utf8');
  await symlink(target, linkPath);
  await writeFile(corruptPath, 'CORRUPT_RAW_SECRET_CONTENT {{{', 'utf8');

  const runLink = await startServer({ port: 0, settingsFile: linkPath });
  const runCorrupt = await startServer({ port: 0, settingsFile: corruptPath });
  try {
    const getLink = await fetch(`${runLink.url}api/settings`);
    assert.equal(getLink.status, 500);
    const linkText = await getLink.text();
    assert.ok(!linkText.includes('TOP_SECRET_MARKER_DO_NOT_LEAK'));

    const getCorrupt = await fetch(`${runCorrupt.url}api/settings`);
    assert.equal(getCorrupt.status, 500);
    const corruptText = await getCorrupt.text();
    assert.ok(!corruptText.includes('CORRUPT_RAW_SECRET_CONTENT'));

    const valid = {
      schema_version: 1,
      models: {
        embedding_model: 'BAAI/bge-m3',
        fast_classifier: null,
        slow_llm_model: 'local-default',
        local_endpoint: 'http://127.0.0.1:8123',
        remote_endpoint: null,
      },
      overlay_defaults: {
        enabled: true,
        granularity: 'paragraph',
        signals: {
          move: false,
          sequence_fit: false,
          register_fit: false,
          support: false,
          redundancy: false,
          topic: false,
        },
      },
      theme: 'system',
      performance_tier: 'balanced',
      remote_model_opt_in: false,
      remote_allowed_hosts: [],
    };
    const putLink = await fetch(`${runLink.url}api/settings`, {
      method: 'PUT',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(valid),
    });
    assert.ok(putLink.status === 400 || putLink.status === 500);
    assert.equal(await readFile(target, 'utf8'), 'TOP_SECRET_MARKER_DO_NOT_LEAK');
  } finally {
    await runLink.close();
    await runCorrupt.close();
    await rm(dir, { recursive: true, force: true });
  }
});

test('Python<->Node round-trip: file written by PUT /api/settings loads cleanly via service.settings.SettingsStore.load()', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'ew-settings-py-'));
  const settingsFile = join(dir, 'settings.json');
  const run = await startServer({ port: 0, settingsFile });
  try {
    const initial = await (await fetch(`${run.url}api/settings`)).json();
    const updated = structuredClone(initial.settings);
    updated.theme = 'light';
    updated.performance_tier = 'fast';
    updated.overlay_defaults.granularity = 'section';
    updated.overlay_defaults.signals.redundancy = true;
    updated.remote_model_opt_in = true;
    updated.remote_allowed_hosts = ['api.example.com'];
    updated.models.remote_endpoint = 'https://api.example.com/v1';

    const putRes = await fetch(`${run.url}api/settings`, {
      method: 'PUT',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(updated),
    });
    assert.equal(putRes.status, 200);
    const saved = (await putRes.json()).settings;

    const pyCode = [
      'import json, sys',
      'from pathlib import Path',
      'from service.settings import SettingsStore, settings_to_dict',
      'store = SettingsStore(Path(sys.argv[1]), results_dir=Path("experiments/results"))',
      'loaded = store.load()',
      'print(json.dumps(settings_to_dict(loaded)), end="")',
    ].join('\n');

    const pyRes = spawnSync(PYTHON_BIN, ['-c', pyCode, settingsFile], {
      cwd: REPO_DIR,
      encoding: 'utf8',
      timeout: 20_000,
    });
    assert.equal(pyRes.status, 0, `Python SettingsStore.load() failed (${PYTHON_BIN}): ${pyRes.stderr}`);
    const pyLoaded = JSON.parse(pyRes.stdout);
    assert.deepEqual(pyLoaded, saved);
  } finally {
    await run.close();
    await rm(dir, { recursive: true, force: true });
  }
});
