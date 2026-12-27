// @ts-check
// R313/A881 (BH-05, D-210 Priority #1, I3, I6, I8, I9):
// Live docDir wiring and image paste/drop path enforcement in the Stage-1 browser Workbench:
// 1. GET /api/sample/<name> emits X-Doc-Dir: encodeURIComponent(path.dirname(resolvedFilePath))
//    in both --dir and --report modes (including directories with spaces), without altering body,
//    status, or existing headers.
// 2. app.js forwards decoded absolute POSIX docDir to createEditor and exposes demoState.docDir,
//    updating it on sample switch and ignoring malformed or non-POSIX headers.
// 3. Static pages (buildStaticPage) and placement mode omit docDir and make 0 extra network calls.
// 4. Live-loaded editor with docDir rewrites file://, absolute, and sibling-folder image paths
//    relative to docDir; strips data:/blob:/javascript: images from HTML, Markdown, and raw HTML
//    pastes while keeping surrounding text; handles dropped image Files with and without .path.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Slice } from '@milkdown/prose/model';
import { setupDom } from './dom.js';
import { buildStaticPage } from '../demo/build-static.js';
import { DEFAULT_DIR, startDemoServer } from '../demo/server.js';

const DEMO_DIR = fileURLToPath(new URL('../demo/', import.meta.url));
const DATA_DIR = fileURLToPath(new URL('../../examples/demo/', import.meta.url));
const LEGEND = JSON.parse(readFileSync(join(DATA_DIR, 'legend.json'), 'utf8'));
const GENRE = JSON.parse(readFileSync(join(DATA_DIR, 'genre.json'), 'utf8'));

const B64 = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==';
const DATA_URI = `data:image/png;base64,${B64}`;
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

/** @param {any} ed @param {Record<string, string>} data @param {any[]} [files] */
function paste(ed, data, files = []) {
  const ev = {
    clipboardData: {
      getData: (t) => data[t] ?? '',
      types: Object.keys(data),
      files,
    },
    preventDefault() {},
  };
  return ed.view.someProp('handlePaste', (f) => f(ed.view, /** @type {any} */ (ev), Slice.empty)) ?? false;
}

/** @param {any} ed @param {any[]} files */
function drop(ed, files) {
  const ev = {
    dataTransfer: { files, getData: () => '', types: ['Files'] },
    clientX: 0,
    clientY: 0,
    preventDefault() {},
  };
  return ed.view.someProp('handleDrop', (f) => f(ed.view, /** @type {any} */ (ev), Slice.empty, false)) ?? false;
}

/**
 * Boot an isolated instance of editor/demo/app.js in jsdom with a mocked sample server.
 * @param {string} caseTag
 * @param {{
 *   samples?: Record<string, { markdown: string, xDocDir?: string | null }>,
 *   placement?: Record<string, any>,
 *   staticPayload?: Record<string, any> | null,
 * }} [opts]
 */
async function bootDemo(caseTag, opts = {}) {
  setupDom({ url: 'http://localhost/?autosave=0&watch=0' });
  document.head.innerHTML = '<style id="legend-css"></style>';
  document.body.innerHTML = currentBodyHtml();

  if (opts.staticPayload) {
    const script = document.createElement('script');
    script.id = 'demo-static';
    script.type = 'application/json';
    script.textContent = JSON.stringify(opts.staticPayload);
    document.body.appendChild(script);
  }

  const samples = opts.samples ?? {
    'alpha.md': {
      markdown: '# Alpha\n\nAlpha body.\n',
      xDocDir: encodeURIComponent('/tmp/synthetic project/docs'),
    },
    'beta.md': {
      markdown: '# Beta\n\nBeta body.\n',
      xDocDir: encodeURIComponent('/tmp/other folder/reports'),
    },
  };
  const placements = opts.placement ?? {};
  /** @type {Array<{ url: string, method: string }>} */
  const requests = [];
  const origFetch = globalThis.fetch;

  globalThis.fetch = async (url, init) => {
    const rawUrl = String(url);
    const parsed = new URL(rawUrl, 'http://localhost');
    const pathname = parsed.pathname;
    const method = (init?.method ?? 'GET').toUpperCase();
    requests.push({ url: rawUrl, method });

    if (pathname === '/api/legend') return jsonRes(LEGEND);
    if (pathname === '/api/genre') return jsonRes(GENRE);
    if (pathname === '/api/samples') return jsonRes({ samples: Object.keys(samples) });
    if (pathname.startsWith('/api/sample/')) {
      const name = decodeURIComponent(pathname.slice('/api/sample/'.length));
      const entry = samples[name];
      if (!entry) return new Response('not found', { status: 404 });
      /** @type {Record<string, string>} */
      const headers = { 'content-type': 'text/markdown; charset=utf-8' };
      if (entry.xDocDir !== undefined && entry.xDocDir !== null) {
        headers['X-Doc-Dir'] = entry.xDocDir;
      }
      return new Response(entry.markdown, { status: 200, headers });
    }
    if (pathname.startsWith('/api/placement/')) {
      const name = decodeURIComponent(pathname.slice('/api/placement/'.length));
      if (placements[name]) return jsonRes(placements[name]);
      return new Response('not found', { status: 404 });
    }
    if (pathname.startsWith('/api/sidecar/')) return new Response(null, { status: 204 });
    if (pathname.startsWith('/api/corrections/')) return jsonRes([]);
    if (
      pathname === '/api/recent-files'
      || pathname === '/api/edit-log'
      || pathname === '/api/settings'
      || pathname === '/api/genre-selection'
      || pathname === '/api/analysis/status'
    ) {
      return jsonRes({ enabled: false }, 503);
    }
    return new Response('not found', { status: 404 });
  };

  const mod = await import(`../demo/app.js?bh05=${caseTag}-${Date.now()}-${Math.random()}`);
  const deadline = Date.now() + 5000;
  while (Date.now() < deadline) {
    if (mod.demoState?.editor?.view && mod.demoState.sample) break;
    await wait(15);
  }
  assert.ok(mod.demoState?.editor?.view, `demo editor failed to boot for ${caseTag}`);

  return {
    mod,
    requests,
    cleanup: async () => {
      try { await mod.demoState.editor?.destroy(); } catch { /* already destroyed */ }
      globalThis.fetch = origFetch;
    },
  };
}

test('server GET /api/sample/<name> emits X-Doc-Dir in --dir mode including spaces in folder path', async () => {
  const root = mkdtempSync(join(tmpdir(), 'bh05-dir-mode-'));
  const samplesDir = join(root, 'my docs folder', 'reports');
  mkdirSync(samplesDir, { recursive: true });
  const mdText = '# Report\n\nSynthetic text.\n';
  const filePath = join(samplesDir, 'report.md');
  writeFileSync(filePath, mdText, 'utf8');
  copyFileSync(join(DEFAULT_DIR, 'genre.json'), join(samplesDir, 'genre.json'));
  copyFileSync(join(DEFAULT_DIR, 'legend.json'), join(samplesDir, 'legend.json'));

  const server = await startDemoServer({
    dir: samplesDir,
    port: 0,
    correctionsDir: join(root, 'corr'),
    sectionCorrectionsDir: join(root, 'sec'),
  });
  try {
    const res = await fetch(`${server.url}api/sample/report.md`);
    assert.equal(res.status, 200);
    assert.equal(await res.text(), mdText);
    assert.match(res.headers.get('content-type') ?? '', /^text\/markdown\b/i);
    assert.ok(res.headers.get('etag'), 'etag header preserved');
    assert.ok(res.headers.get('x-content-sha256'), 'x-content-sha256 header preserved');

    const rawDocDir = res.headers.get('x-doc-dir');
    assert.ok(rawDocDir, 'X-Doc-Dir header must be present');
    assert.equal(rawDocDir, encodeURIComponent(dirname(resolve(filePath))));
    assert.equal(decodeURIComponent(rawDocDir), dirname(resolve(filePath)));
  } finally {
    await server.close();
    rmSync(root, { recursive: true, force: true });
  }
});

test('server GET /api/sample/<name> emits X-Doc-Dir in --report mode including spaces in folder path', async () => {
  const root = mkdtempSync(join(tmpdir(), 'bh05-report-mode-'));
  const reportDir = join(root, 'report folder with spaces');
  mkdirSync(reportDir, { recursive: true });
  const mdText = '# Single Report\n\nBody.\n';
  const reportFile = join(reportDir, 'single.md');
  writeFileSync(reportFile, mdText, 'utf8');

  const server = await startDemoServer({
    report: reportFile,
    port: 0,
    correctionsDir: join(root, 'corr'),
    sectionCorrectionsDir: join(root, 'sec'),
  });
  try {
    const res = await fetch(`${server.url}api/sample/single.md`);
    assert.equal(res.status, 200);
    assert.equal(await res.text(), mdText);
    assert.match(res.headers.get('content-type') ?? '', /^text\/markdown\b/i);
    assert.ok(res.headers.get('etag'), 'etag header preserved');
    assert.ok(res.headers.get('x-content-sha256'), 'x-content-sha256 header preserved');

    const rawDocDir = res.headers.get('x-doc-dir');
    assert.ok(rawDocDir, 'X-Doc-Dir header must be present in --report mode');
    assert.equal(rawDocDir, encodeURIComponent(dirname(resolve(reportFile))));
    assert.equal(decodeURIComponent(rawDocDir), dirname(resolve(reportFile)));
  } finally {
    await server.close();
    rmSync(root, { recursive: true, force: true });
  }
});

test('app.js forwards docDir to createEditor in live mode, updates on sample switch, and handles malformed headers', async () => {
  const env = await bootDemo('live-switch', {
    samples: {
      'alpha.md': {
        markdown: '# Alpha\n\nAlpha body.\n',
        xDocDir: encodeURIComponent('/tmp/synthetic project/docs'),
      },
      'beta.md': {
        markdown: '# Beta\n\nBeta body.\n',
        xDocDir: encodeURIComponent('/tmp/other folder/reports'),
      },
      'malformed.md': {
        markdown: '# Malformed\n\nMalformed header.\n',
        xDocDir: '%E0%A4%A',
      },
      'relative.md': {
        markdown: '# Relative\n\nRelative header.\n',
        xDocDir: encodeURIComponent('relative/path'),
      },
    },
  });

  try {
    assert.equal(env.mod.demoState.sample, 'alpha.md');
    assert.equal(env.mod.demoState.docDir, '/tmp/synthetic project/docs');

    const select = /** @type {HTMLSelectElement} */ (document.getElementById('samples'));

    // Switch to beta.md -> docDir updates
    select.value = 'beta.md';
    select.dispatchEvent(new window.Event('change'));
    const deadlineBeta = Date.now() + 4000;
    while (Date.now() < deadlineBeta && env.mod.demoState.sample !== 'beta.md') await wait(15);
    assert.equal(env.mod.demoState.sample, 'beta.md');
    assert.equal(env.mod.demoState.docDir, '/tmp/other folder/reports');

    // Switch to malformed.md -> safely ignored (null)
    select.value = 'malformed.md';
    select.dispatchEvent(new window.Event('change'));
    const deadlineMalformed = Date.now() + 4000;
    while (Date.now() < deadlineMalformed && env.mod.demoState.sample !== 'malformed.md') await wait(15);
    assert.equal(env.mod.demoState.sample, 'malformed.md');
    assert.equal(env.mod.demoState.docDir, null);

    // Switch to relative.md -> non-POSIX absolute path ignored (null)
    select.value = 'relative.md';
    select.dispatchEvent(new window.Event('change'));
    const deadlineRelative = Date.now() + 4000;
    while (Date.now() < deadlineRelative && env.mod.demoState.sample !== 'relative.md') await wait(15);
    assert.equal(env.mod.demoState.sample, 'relative.md');
    assert.equal(env.mod.demoState.docDir, null);
  } finally {
    await env.cleanup();
  }
});

test('static page (buildStaticPage) omits docDir and makes zero network requests', async () => {
  const source = [
    '# Static Report',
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
    wording: { label: 'machine suggestion', limits: 'Synthetic test limits.' },
    report_sha256: sha256(source),
    items: [
      {
        list: 'N',
        score: 0.42,
        sentence: { paragraph: 0, start: source.indexOf(target), end: source.indexOf(target) + target.length },
        other: { paragraph: 1, start: source.indexOf(other), end: source.indexOf(other) + other.length },
      },
    ],
  };

  const root = mkdtempSync(join(tmpdir(), 'bh05-static-'));
  try {
    const reportPath = join(root, 'static-report.md');
    const placementPath = join(root, 'static-report.placement.json');
    writeFileSync(reportPath, source, 'utf8');
    writeFileSync(placementPath, JSON.stringify(side), 'utf8');
    const html = await buildStaticPage({
      report: reportPath,
      placement: placementPath,
    });
    setupDom();
    document.head.innerHTML = '<style id="legend-css"></style>';
    document.body.innerHTML = /<body>([\s\S]*)<\/body>/.exec(html)[1]
      .replace(/<script(?![^>]*id="demo-static")[\s\S]*?<\/script>/g, '');

    /** @type {string[]} */
    const requests = [];
    const origFetch = globalThis.fetch;
    globalThis.fetch = async (url) => {
      requests.push(String(url));
      throw new Error('no network on static page');
    };

    const mod = await import(`../demo/app.js?bh05-static-omit-${Date.now()}`);
    try {
      const deadline = Date.now() + 5000;
      while (Date.now() < deadline && !(mod.demoState?.editor?.view && document.querySelector('.placement-mark'))) {
        await wait(15);
      }
      assert.ok(mod.demoState?.editor?.view, 'static page editor mounted');
      assert.equal(mod.demoState.docDir, null);
      assert.equal(requests.length, 0, 'static page must make 0 network requests');
    } finally {
      try { await mod.demoState.editor?.destroy(); } catch { /* already destroyed */ }
      globalThis.fetch = origFetch;
    }
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('live placement mode omits docDir even when server sends X-Doc-Dir', async () => {
  const source = [
    '# Placement Report',
    '',
    'First synthetic paragraph for live placement verification.',
    '',
    'Second synthetic paragraph for live placement verification.',
    '',
  ].join('\n');
  const target = 'First synthetic paragraph for live placement verification.';
  const other = 'Second synthetic paragraph for live placement verification.';
  const side = {
    schema: 1,
    row: 'DE-07',
    list: 'N',
    wording: { label: 'machine suggestion', limits: 'Synthetic test limits.' },
    report_sha256: sha256(source),
    items: [
      {
        list: 'N',
        score: 0.42,
        sentence: { paragraph: 0, start: source.indexOf(target), end: source.indexOf(target) + target.length },
        other: { paragraph: 1, start: source.indexOf(other), end: source.indexOf(other) + other.length },
      },
    ],
  };

  const env = await bootDemo('live-placement-omit', {
    samples: {
      'report.md': {
        markdown: source,
        xDocDir: encodeURIComponent('/tmp/bh05/placement-docs'),
      },
    },
    placement: { 'report.md': side },
  });
  try {
    assert.equal(env.mod.demoState.docDir, null);
  } finally {
    await env.cleanup();
  }
});

test('live-loaded editor with docDir rewrites image paths relative to docDir and strips data/blob/javascript images', async () => {
  const docDir = '/tmp/bh05/docs';
  const env = await bootDemo('live-paste-drop', {
    samples: {
      'report.md': {
        markdown: 'Start.\n',
        xDocDir: encodeURIComponent(docDir),
      },
    },
  });

  try {
    const ed = env.mod.demoState.editor;
    assert.equal(env.mod.demoState.docDir, docDir);

    // 1. HTML paste with file:// inside docDir (with space) and sibling folder
    assert.equal(
      paste(ed, {
        'text/html': `<p>Keep <img src="file://${docDir}/images/fig 1.png" alt="Fig1"> and <img src="file:///tmp/bh05/shared/fig.png" alt="Shared"></p>`,
      }),
      true,
    );
    let md = ed.getMarkdown();
    assert.match(md, /!\[Fig1\]\(images\/fig%201\.png\)/);
    assert.match(md, /!\[Shared\]\(\.\.\/shared\/fig\.png\)/);
    assert.doesNotMatch(md, /data:/i);

    // 2. Markdown paste with absolute path inside docDir
    assert.equal(
      paste(ed, { 'text/plain': `\n![Alt](${docDir}/images/fig.png)\n` }),
      true,
    );
    md = ed.getMarkdown();
    assert.match(md, /!\[Alt\]\(images\/fig\.png\)/);
    assert.doesNotMatch(md, /data:/i);

    // 3. HTML paste with data:, blob:, javascript: -> dropped, surrounding text preserved
    assert.equal(
      paste(ed, {
        'text/html': `<p>Before <img src="${DATA_URI}" alt="D"><img src="blob:http://localhost/123" alt="B"><img src="javascript:alert(1)" alt="J"> After</p>`,
      }),
      true,
    );
    md = ed.getMarkdown();
    assert.match(md, /Before/);
    assert.match(md, /After/);
    assert.doesNotMatch(md, /data:/i);
    assert.doesNotMatch(md, /blob:/i);
    assert.doesNotMatch(md, /javascript:/i);

    // 4. Markdown paste with data: image -> dropped, surrounding text preserved
    assert.equal(
      paste(ed, { 'text/plain': `KeepMd ![x](${DATA_URI}) TailMd` }),
      true,
    );
    md = ed.getMarkdown();
    assert.match(md, /KeepMd/);
    assert.match(md, /TailMd/);
    assert.doesNotMatch(md, /data:/i);

    // 5. Raw HTML <img src="data:..."> paste -> dropped, surrounding text preserved
    assert.equal(
      paste(ed, { 'text/plain': `RawBefore <img src="${DATA_URI}" alt="Raw"> RawAfter` }),
      true,
    );
    md = ed.getMarkdown();
    assert.match(md, /RawBefore/);
    assert.match(md, /RawAfter/);
    assert.doesNotMatch(md, /data:/i);

    // 6. Drop image File with .path inside docDir -> inserts relative path
    const fileWithPath = { name: 'diagram.png', type: 'image/png', path: `${docDir}/assets/diagram.png` };
    assert.equal(drop(ed, [fileWithPath]), true);
    md = ed.getMarkdown();
    assert.match(md, /!\[diagram\.png\]\(assets\/diagram\.png\)/);
    assert.doesNotMatch(md, /data:/i);

    // 7. Drop image File WITHOUT .path (browser memory blob) -> leaves document unchanged, 0 data: URIs
    const beforeNoPathDrop = ed.getMarkdown();
    const fileWithoutPath = { name: 'clipboard.png', type: 'image/png' };
    assert.equal(drop(ed, [fileWithoutPath]), true);
    const afterNoPathDrop = ed.getMarkdown();
    assert.equal(afterNoPathDrop, beforeNoPathDrop);
    assert.doesNotMatch(afterNoPathDrop, /data:/i);
  } finally {
    await env.cleanup();
  }
});
