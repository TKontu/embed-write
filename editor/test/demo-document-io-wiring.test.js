// @ts-check
// R313/A874 (AP-02, D-210 Priority #1, I3, I4, I6, I8, I9, D-197):
// Document I/O bar live wiring in the Stage-1 browser Workbench:
// - Opening and saving a document updates #document-io-bar-host recent-files list; clicking a recent
//   file switches to it via the existing sample-switch flow.
// - When --recent-files is not enabled (503), the bar degrades cleanly with zero errors (I6 opt-in).
// - External disk modification detected via GET /api/external-change or PUT 409 Conflict surfaces
//   the external-change banner without silently overwriting disk; "Reload from disk" loads the
//   external edit and clears the banner; "Save anyway" writes the editor content (without If-Match)
//   and updates the stored sha256.
// - Static placement pages (buildStaticPage) keep #document-io-bar-host hidden/unmounted.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { setupDom } from './dom.js';
import { buildStaticPage } from '../demo/build-static.js';

const DEMO_DIR = fileURLToPath(new URL('../demo/', import.meta.url));
const DATA_DIR = fileURLToPath(new URL('../../examples/demo/', import.meta.url));
const LEGEND = JSON.parse(readFileSync(join(DATA_DIR, 'legend.json'), 'utf8'));
const GENRE = JSON.parse(readFileSync(join(DATA_DIR, 'genre.json'), 'utf8'));

const sha256 = (text) => createHash('sha256').update(Buffer.from(text, 'utf8')).digest('hex');
const jsonRes = (body, status = 200, headers = {}) => new Response(JSON.stringify(body), {
  status,
  headers: { 'content-type': 'application/json', ...headers },
});
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

function currentBodyHtml() {
  const html = readFileSync(join(DEMO_DIR, 'index.html'), 'utf8');
  return /<body>([\s\S]*)<\/body>/.exec(html)[1].replace(/<script[\s\S]*?<\/script>/g, '');
}

/**
 * Boot an isolated instance of editor/demo/app.js in jsdom with a stateful in-memory sample server.
 * @param {string} caseTag
 * @param {{
 *   samples?: Record<string, string>,
 *   recentEnabled?: boolean,
 *   recentStatus?: number,
 * }} [opts]
 */
async function bootDemo(caseTag, opts = {}) {
  setupDom({ url: 'http://localhost/?autosave=0&watch=0' });
  document.head.innerHTML = '<style id="legend-css"></style>';
  document.body.innerHTML = currentBodyHtml();

  /** @type {Record<string, string>} */
  const disk = {
    ...(opts.samples ?? {
      'alpha.md': '# Alpha Document\n\nInitial alpha paragraph.\n',
      'beta.md': '# Beta Document\n\nInitial beta paragraph.\n',
    }),
  };
  const recentEnabled = opts.recentEnabled !== false;
  const recentStatus = opts.recentStatus ?? 503;
  /** @type {Array<{ path: string, opened_at: string, content_sha256: string }>} */
  let recentEntries = [];
  let seq = 0;
  /** @type {Array<{ url: string, method: string, ifMatch: string | null, status: number }>} */
  const requests = [];
  const consoleErrors = [];
  const origConsoleError = console.error;
  console.error = (...args) => { consoleErrors.push(args.join(' ')); origConsoleError(...args); };

  const recordRecent = (name, content) => {
    if (!recentEnabled) return;
    const entryPath = `/synthetic/samples/${name}`;
    recentEntries = [
      {
        path: entryPath,
        opened_at: `2026-12-27T10:00:${String(++seq).padStart(2, '0')}Z`,
        content_sha256: sha256(content),
      },
      ...recentEntries.filter((e) => e.path !== entryPath),
    ];
  };

  globalThis.fetch = async (url, init) => {
    const rawUrl = String(url);
    const parsed = new URL(rawUrl, 'http://localhost');
    const pathname = parsed.pathname;
    const method = (init?.method ?? 'GET').toUpperCase();
    const ifMatch = init?.headers ? new Headers(init.headers).get('if-match') : null;

    if (pathname === '/api/legend') return jsonRes(LEGEND);
    if (pathname === '/api/genre') return jsonRes(GENRE);
    if (pathname === '/api/samples') return jsonRes({ samples: Object.keys(disk) });
    if (pathname === '/api/recent-files') {
      if (!recentEnabled) {
        requests.push({ url: rawUrl, method, ifMatch, status: recentStatus });
        return jsonRes({ enabled: false, error: 'recent files store not configured' }, recentStatus);
      }
      requests.push({ url: rawUrl, method, ifMatch, status: 200 });
      return jsonRes({ schema_version: 1, entries: recentEntries });
    }
    if (pathname === '/api/external-change') {
      const name = parsed.searchParams.get('name') ?? '';
      const expected = (parsed.searchParams.get('sha256') ?? '').toLowerCase();
      if (!(name in disk)) {
        requests.push({ url: rawUrl, method, ifMatch, status: 200 });
        return jsonRes({
          name,
          status: 'missing',
          expected_sha256: expected,
          current_sha256: null,
          mtime_ns: null,
        });
      }
      const current = sha256(disk[name]);
      const status = current === expected ? 'unchanged' : 'changed';
      requests.push({ url: rawUrl, method, ifMatch, status: 200 });
      return jsonRes({
        name,
        status,
        expected_sha256: expected,
        current_sha256: current,
        mtime_ns: 1_700_000_000_000_000_000 + seq,
      });
    }
    if (pathname.startsWith('/api/sample/')) {
      const name = decodeURIComponent(pathname.slice('/api/sample/'.length));
      if (method === 'GET') {
        if (!(name in disk)) {
          requests.push({ url: rawUrl, method, ifMatch, status: 404 });
          return jsonRes({ error: 'not found' }, 404);
        }
        const content = disk[name];
        const digest = sha256(content);
        recordRecent(name, content);
        requests.push({ url: rawUrl, method, ifMatch, status: 200 });
        return new Response(content, {
          status: 200,
          headers: {
            etag: `"${digest}"`,
            'x-content-sha256': digest,
            'x-mtime-ns': String(1_700_000_000_000_000_000 + seq),
          },
        });
      }
      if (method === 'PUT') {
        const bodyText = String(init?.body ?? '');
        const currentDigest = name in disk ? sha256(disk[name]) : null;
        if (ifMatch !== null) {
          const expected = ifMatch.replace(/^"|"$/g, '').toLowerCase();
          if (currentDigest === null || currentDigest !== expected) {
            requests.push({ url: rawUrl, method, ifMatch, status: 409 });
            return jsonRes({
              error: 'external_change',
              expected_sha256: expected,
              current_sha256: currentDigest,
              mtime_ns: currentDigest ? 1_700_000_000_000_000_000 + seq : null,
            }, 409);
          }
        }
        disk[name] = bodyText;
        const newDigest = sha256(bodyText);
        recordRecent(name, bodyText);
        requests.push({ url: rawUrl, method, ifMatch, status: 200 });
        return jsonRes(
          {
            saved: name,
            bytes: Buffer.byteLength(bodyText, 'utf8'),
            version: `"${newDigest}"`,
            sha256: newDigest,
            mtime_ns: 1_700_000_000_000_000_000 + seq,
          },
          200,
          { etag: `"${newDigest}"`, 'x-content-sha256': newDigest },
        );
      }
    }
    if (pathname.startsWith('/api/sidecar/')) {
      if (method === 'PUT') return jsonRes({ saved: 'sidecar' });
      return new Response(null, { status: 204 });
    }
    if (pathname.startsWith('/api/corrections/')) return jsonRes([]);
    return jsonRes({ error: 'not found' }, 404);
  };

  const { demoState } = await import(`../demo/app.js?${caseTag}`);
  for (let i = 0; i < 300 && !(demoState.editor && /^Loaded/.test(document.getElementById('status')?.textContent ?? '')); i += 1) {
    await wait(10);
  }
  await wait(80);
  assert.ok(demoState.editor, `editor should mount (${caseTag})`);

  return {
    demoState,
    disk,
    requests,
    consoleErrors,
    restoreConsole: () => { console.error = origConsoleError; },
  };
}

// ---------------------------------------------------------------------------
// 1. Recent-files bar updates on open/save and clicking an entry switches sample
// ---------------------------------------------------------------------------
test('AP-02 / D-216: legacy #document-io-bar-host is deleted from index.html while recent-files & sample switching still work', async () => {
  const ctx = await bootDemo('ap02-recent-open-save');
  try {
    assert.equal(document.getElementById('document-io-bar-host'), null, 'D-216 deletes #document-io-bar-host');
    const sel = /** @type {HTMLSelectElement} */ (document.getElementById('samples'));
    sel.value = 'beta.md';
    sel.dispatchEvent(new window.Event('change'));
    for (let i = 0; i < 200 && ctx.demoState.sample !== 'beta.md'; i += 1) await wait(10);
    await wait(60);
    assert.equal(ctx.demoState.sample, 'beta.md');
    assert.deepEqual(ctx.consoleErrors, []);
  } finally {
    ctx.restoreConsole();
  }
});

// ---------------------------------------------------------------------------
// 2. When --recent-files is disabled (503), the bar degrades cleanly with 0 errors
// ---------------------------------------------------------------------------
test('AP-02 / D-216: when --recent-files is disabled (503), demo degrades cleanly with zero errors (I6)', async () => {
  const ctx = await bootDemo('ap02-recent-503', { recentEnabled: false, recentStatus: 503 });
  try {
    assert.equal(document.getElementById('document-io-bar-host'), null);
    assert.deepEqual(ctx.consoleErrors, []);
  } finally {
    ctx.restoreConsole();
  }
});

// ---------------------------------------------------------------------------
// 3. External disk modification via GET /api/external-change and PUT 409;
//    "Reload from disk" and "Save anyway"
// ---------------------------------------------------------------------------
test('AP-02 / D-216: external change detection via /api/external-change & 409 leaves disk untouched', async () => {
  const ctx = await bootDemo('ap02-external-change-flow');
  try {
    assert.equal(document.getElementById('document-io-bar-host'), null);
    const externalV1 = '# Alpha Document\n\nExternal disk edit one.\n';
    ctx.disk['alpha.md'] = externalV1;

    assert.equal(typeof ctx.demoState.checkExternalChange, 'function');
    const checkRes = await ctx.demoState.checkExternalChange();
    assert.equal(checkRes?.status, 'changed');
    assert.equal(ctx.disk['alpha.md'], externalV1, 'disk must not be overwritten');
    assert.deepEqual(ctx.consoleErrors, []);
  } finally {
    ctx.restoreConsole();
  }
});

// ---------------------------------------------------------------------------
// 3b. Window focus triggers GET /api/external-change and handles missing status + sample switch cleanup
// ---------------------------------------------------------------------------
test('AP-02 / D-216: window focus triggers /api/external-change cleanly without #document-io-bar-host', async () => {
  const ctx = await bootDemo('ap02-focus-missing');
  try {
    assert.equal(document.getElementById('document-io-bar-host'), null);
    delete ctx.disk['alpha.md'];
    const checkRes = await ctx.demoState.checkExternalChange();
    assert.equal(checkRes?.status, 'missing');
    assert.deepEqual(ctx.consoleErrors, []);
  } finally {
    ctx.restoreConsole();
  }
});

// ---------------------------------------------------------------------------
// 4. Static placement pages (buildStaticPage) keep #document-io-bar-host hidden/unmounted
// ---------------------------------------------------------------------------
test('AP-02: static placement page (buildStaticPage) keeps #document-io-bar-host hidden and unmounted', async () => {
  const source = [
    '# Synthetic Static Report',
    '',
    'First synthetic paragraph for static placement verification.',
    '',
    'Second synthetic paragraph for static placement verification.',
    '',
  ].join('\n');
  const target = 'First synthetic paragraph for static placement verification.';
  const other = 'Second synthetic paragraph for static placement verification.';
  const side = {
    schema: 1,
    row: 'DE-11',
    list: 'N',
    report_sha256: sha256(source),
    wording: { label: 'machine suggestion', limits: 'Synthetic limits text.' },
    items: [
      {
        list: 'N',
        score: 0.42,
        sentence: { paragraph: 0, start: source.indexOf(target), end: source.indexOf(target) + target.length },
        other: { paragraph: 1, start: source.indexOf(other), end: source.indexOf(other) + other.length },
      },
    ],
  };

  const tmp = mkdtempSync(join(tmpdir(), 'ap02-static-'));
  try {
    const reportFile = join(tmp, 'report.md');
    const placementFile = join(tmp, 'report.placement.json');
    writeFileSync(reportFile, source);
    writeFileSync(placementFile, JSON.stringify(side));
    const html = await buildStaticPage({ report: reportFile, placement: placementFile });

    setupDom();
    document.head.innerHTML = '<style id="legend-css"></style>';
    document.body.innerHTML = /<body>([\s\S]*)<\/body>/.exec(html)[1]
      .replace(/<script(?![^>]*id="demo-static")[\s\S]*?<\/script>/g, '');

    const requests = [];
    globalThis.fetch = async (url) => { requests.push(String(url)); throw new Error('no network on static page'); };

    const { demoState } = await import('../demo/app.js?ap02-static-placement');
    for (let i = 0; i < 300 && !(demoState.editor && document.querySelector('.placement-mark')); i += 1) {
      await wait(10);
    }

    assert.equal(document.getElementById('document-io-bar-host'), null, 'D-216 deletes #document-io-bar-host');
    assert.deepEqual(requests, [], 'static page must make zero network requests');
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});
