// @ts-check
// R313/A931 (D-211 M1b, I3, I6, I8, D-197):
// Active-flags status endpoint and quiet non-directive UI notice in editor/demo/.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { setupDom } from './dom.js';
import { startServer } from '../demo/server.js';

const DEMO_DIR = fileURLToPath(new URL('../demo/', import.meta.url));
const DATA_DIR = fileURLToPath(new URL('../../examples/demo/', import.meta.url));
const REPO_DIR = resolve(fileURLToPath(new URL('../..', import.meta.url)));
const SERVER_JS = resolve(REPO_DIR, 'editor', 'demo', 'server.js');
const LEGEND = JSON.parse(readFileSync(join(DATA_DIR, 'legend.json'), 'utf8'));
const GENRE = JSON.parse(readFileSync(join(DATA_DIR, 'genre.json'), 'utf8'));
const REAL_FETCH = globalThis.fetch;

const BANNED_I8_D197_RE = /\b(quality|score|correct|coherence|filler|fluff|cuttable|trim|keep|cut|delete|remove|rewrite|bloat|bloated|verbose|verbosity|wordy|shorten|condense|eliminate|must[_ -]fix)\b/i;

const jsonRes = (body, status = 200) => new Response(JSON.stringify(body), {
  status,
  headers: { 'content-type': 'application/json' },
});
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

function currentBodyHtml() {
  const html = readFileSync(join(DEMO_DIR, 'index.html'), 'utf8');
  return /<body>([\s\S]*)<\/body>/.exec(html)[1].replace(/<script[\s\S]*?<\/script>/g, '');
}

/**
 * Spawn editor/demo/server.js as a child process with given CLI args and return its URL + closer.
 * @param {string[]} args
 */
async function spawnDemoCli(args) {
  const child = spawn(process.execPath, [SERVER_JS, '--port', '0', ...args], {
    cwd: REPO_DIR,
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  let stdout = '';
  let stderr = '';
  const url = await new Promise((resolveUrl, rejectUrl) => {
    const timer = setTimeout(() => {
      rejectUrl(new Error(`timed out waiting for Demo URL; stdout=${stdout}\nstderr=${stderr}`));
    }, 10000);
    child.stdout.on('data', (chunk) => {
      stdout += String(chunk);
      const m = /Demo URL:\s*(http:\/\/[^\s]+)/.exec(stdout);
      if (m) {
        clearTimeout(timer);
        resolveUrl(m[1]);
      }
    });
    child.stderr.on('data', (chunk) => {
      stderr += String(chunk);
    });
    child.on('exit', (code) => {
      clearTimeout(timer);
      rejectUrl(new Error(`server exited early (${code}); stdout=${stdout}\nstderr=${stderr}`));
    });
  });
  return {
    url,
    close: () => new Promise((done) => {
      if (child.exitCode !== null) return done(undefined);
      child.once('exit', () => done(undefined));
      child.kill('SIGTERM');
    }),
  };
}

/**
 * Boot editor/demo/app.js in jsdom with mocked /api/analysis/status payload.
 * @param {string} caseTag
 * @param {{ enabled: boolean, url: string | null, active_flags?: string[] | null }} statusPayload
 */
async function bootDemo(caseTag, statusPayload) {
  setupDom({ url: 'http://localhost/?autosave=0&watch=0' });
  document.head.innerHTML = '<style id="legend-css"></style>';
  document.body.innerHTML = currentBodyHtml();
  const sampleText = '# Synthetic Sample\n\nA short synthetic paragraph for testing.\n';

  globalThis.fetch = async (input) => {
    const rawUrl = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
    const pathname = new URL(rawUrl, 'http://localhost').pathname;
    if (pathname === '/api/legend') return jsonRes(LEGEND);
    if (pathname === '/api/genre') return jsonRes(GENRE);
    if (pathname === '/api/samples') return jsonRes({ samples: ['sample.md'] });
    if (pathname === '/api/analysis/status') return jsonRes(statusPayload);
    if (pathname === '/api/analysis/debug') return jsonRes({ error: 'disabled' }, 503);
    if (pathname === '/api/analysis/batch') return jsonRes({ results: [] });
    if (pathname === '/api/sample/sample.md') return new Response(sampleText, { status: 200 });
    if (pathname.startsWith('/api/sidecar/')) return new Response(null, { status: 204 });
    if (pathname.startsWith('/api/moves/')) return jsonRes([]);
    if (pathname.startsWith('/api/corrections/')) return jsonRes([]);
    if (pathname === '/api/edit-log') return jsonRes({ enabled: false }, 503);
    if (pathname === '/api/settings') return jsonRes({ enabled: false }, 503);
    if (pathname === '/api/genres') return jsonRes({ enabled: false }, 503);
    return jsonRes({ error: 'not found' }, 404);
  };

  const { demoState } = await import(`../demo/app.js?${caseTag}`);
  for (let i = 0; i < 300 && !(demoState.editor && /^(Loaded|Live analysis)/.test(document.getElementById('status')?.textContent ?? '')); i += 1) {
    await wait(10);
  }
  await wait(30);
  assert.ok(demoState.editor, `editor should mount (${caseTag})`);
  return {
    demoState,
    restore: () => {
      globalThis.fetch = REAL_FETCH;
    },
  };
}

test('GET /api/analysis/status keeps activeFlags null and omits active_flags when --active-flags is omitted', async () => {
  const run = await startServer({ port: 0, analysisUrl: 'http://127.0.0.1:9999' });
  try {
    assert.equal(run.activeFlags, null);
    const res = await fetch(`${run.url}api/analysis/status`);
    assert.equal(res.status, 200);
    const body = await res.json();
    assert.deepEqual(body, { enabled: true, url: 'http://127.0.0.1:9999' });
  } finally {
    await run.close();
  }
});

test('CLI --active-flags "" returns [] and --active-flags "provisional_moves,marks" returns ["provisional_moves","marks"]', async () => {
  const emptyRun = await spawnDemoCli(['--analysis-url', 'http://127.0.0.1:9999', '--active-flags', '']);
  try {
    const res = await fetch(`${emptyRun.url}api/analysis/status`);
    assert.equal(res.status, 200);
    const body = await res.json();
    assert.equal(body.enabled, true);
    assert.deepEqual(body.active_flags, []);
  } finally {
    await emptyRun.close();
  }

  const activeRun = await spawnDemoCli([
    '--analysis-url',
    'http://127.0.0.1:9999',
    '--active-flags',
    'provisional_moves, marks',
  ]);
  try {
    const res = await fetch(`${activeRun.url}api/analysis/status`);
    assert.equal(res.status, 200);
    const body = await res.json();
    assert.equal(body.enabled, true);
    assert.deepEqual(body.active_flags, ['provisional_moves', 'marks']);
  } finally {
    await activeRun.close();
  }
});

test('#analysis-flags-notice stays hidden when live analysis is disabled or active_flags is null', async () => {
  const disabled = await bootDemo('flags-disabled', { enabled: false, url: null, active_flags: null });
  try {
    const el = document.getElementById('analysis-flags-notice');
    assert.ok(el, '#analysis-flags-notice must exist in index.html');
    assert.equal(el.hidden, true);
    assert.equal(el.getAttribute('style'), null);
  } finally {
    disabled.restore();
  }

  const omitted = await bootDemo('flags-null', { enabled: true, url: 'http://127.0.0.1:9999', active_flags: null });
  try {
    const el = document.getElementById('analysis-flags-notice');
    assert.ok(el);
    assert.equal(el.hidden, true);
    assert.equal(el.getAttribute('style'), null);
  } finally {
    omitted.restore();
  }
});

test('#analysis-flags-notice shows non-directive empty hint when live enabled with active_flags: []', async () => {
  const booted = await bootDemo('flags-empty', {
    enabled: true,
    url: 'http://127.0.0.1:9999',
    active_flags: [],
  });
  try {
    const el = document.getElementById('analysis-flags-notice');
    assert.ok(el);
    assert.equal(el.hidden, false);
    assert.equal(el.classList.contains('analysis-flags-notice'), true);
    assert.equal(el.classList.contains('is-empty'), true);
    assert.equal(el.classList.contains('is-active'), false);
    assert.match(el.textContent ?? '', /--preset stage1-live/);
    assert.equal(BANNED_I8_D197_RE.test(el.textContent ?? ''), false, `banned word in: ${el.textContent}`);
    assert.equal(el.getAttribute('style'), null, 'zero inline styles (I3)');
  } finally {
    booted.restore();
  }
});

test('#analysis-flags-notice lists active flags when live enabled with non-empty active_flags', async () => {
  const booted = await bootDemo('flags-active', {
    enabled: true,
    url: 'http://127.0.0.1:9999',
    active_flags: [
      'provisional_moves',
      'marks',
      'contextual_density',
      'section_pacing',
      'cross_section_consistency',
    ],
  });
  try {
    const el = document.getElementById('analysis-flags-notice');
    assert.ok(el);
    assert.equal(el.hidden, false);
    assert.equal(el.classList.contains('analysis-flags-notice'), true);
    assert.equal(el.classList.contains('is-active'), true);
    assert.equal(el.classList.contains('is-empty'), false);
    const text = el.textContent ?? '';
    assert.match(text, /provisional moves/i);
    assert.match(text, /marks/i);
    assert.match(text, /contextual density/i);
    assert.match(text, /section pacing/i);
    assert.match(text, /cross-section consistency/i);
    assert.equal(BANNED_I8_D197_RE.test(text), false, `banned word in: ${text}`);
    assert.equal(el.getAttribute('style'), null, 'zero inline styles (I3)');
  } finally {
    booted.restore();
  }
});
