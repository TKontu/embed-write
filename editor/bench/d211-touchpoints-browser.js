#!/usr/bin/env node
// @ts-check
// R313/A945 D-211 M3 & M4 Touchpoint Review Pages live Headless Chromium verification
// (D-211, D-212, D-199, D-197, D-079, D-080, I8, I9).
//
// Builds both real D-211 touchpoint pages into gitignored /work/embed-write/output/d211-{m3,m4}-touchpoint/
// using `service.review_d211_touchpoints`, serves them over an ephemeral loopback HTTP server,
// and verifies both in real Headless Chromium across 4 viewport/theme combinations (1440x900 &
// 390x844 in light & dark, plus Side by side `b` view on desktop).
// Writes counts/metrics-only JSON to experiments/results/D211-M3-M4-touchpoints-browser.json.
// Developer bench, unwired by design; CI has no browser.

import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { connect, findChrome, removeDir, res, sleep, stopChrome, waitFor } from '../demo/cdp.js';

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO_DIR = resolve(HERE, '..', '..');
const DEFAULT_PYTHON = existsSync('/work/embed-write/.venv/bin/python')
  ? '/work/embed-write/.venv/bin/python'
  : 'python3';
const DEFAULT_SECTIONS = '/work/embed-write/output/public-ood-eval/sections.jsonl';
const DEFAULT_M3_OUT = '/work/embed-write/output/d211-m3-touchpoint';
const DEFAULT_M4_OUT = '/work/embed-write/output/d211-m4-touchpoint';
const DEFAULT_RESULT_OUT = join(REPO_DIR, 'experiments', 'results', 'D211-M3-M4-touchpoints-browser.json');

const VIEWPORTS = [
  { name: 'desktop', width: 1440, height: 900 },
  { name: 'mobile', width: 390, height: 844 },
];
const THEMES = ['light', 'dark'];

const TEMPLATE_FONT_PREFIX = 'https://cdn.jsdelivr.net/npm/@fontsource-variable/';

const FORBIDDEN_DOM_TOKENS = [
  'ground_truth_class',
  'conflict_subtype',
  'scope_shift',
  'causal_shift',
  'qualifier_conflict',
  'direct_contradiction',
  'entailed_paraphrase',
  'condition_a',
  'condition_c',
  'Condition A',
  'Condition C',
  'blind_cross_family_verdict',
  'blind_option_1_source',
  'blind_rationale',
];

/** @param {string} flag @returns {string | undefined} */
function argValue(flag) {
  const idx = process.argv.indexOf(flag);
  return idx >= 0 ? process.argv[idx + 1] : undefined;
}

/** @param {string} pythonBin @param {string[]} args @returns {any} */
function runPythonJson(pythonBin, args) {
  const out = execFileSync(pythonBin, args, {
    cwd: REPO_DIR,
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  return JSON.parse(out.trim());
}

/**
 * Start an ephemeral loopback HTTP server serving the built M3 & M4 HTML pages.
 * @param {string} m3HtmlPath
 * @param {string} m4HtmlPath
 */
async function startStaticServer(m3HtmlPath, m4HtmlPath) {
  const m3Html = readFileSync(m3HtmlPath, 'utf8');
  const m4Html = readFileSync(m4HtmlPath, 'utf8');

  const server = createServer((req, reply) => {
    const pathname = (req.url || '/').split('?')[0];
    if (pathname === '/m3/' || pathname === '/m3/index.html') {
      reply.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      reply.end(m3Html);
      return;
    }
    if (pathname === '/m4/' || pathname === '/m4/index.html') {
      reply.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      reply.end(m4Html);
      return;
    }
    if (pathname.startsWith('/api/answers/')) {
      reply.writeHead(204);
      reply.end();
      return;
    }
    if (pathname.startsWith('/api/submit/')) {
      reply.writeHead(200, { 'Content-Type': 'application/json' });
      reply.end('{}');
      return;
    }
    reply.writeHead(204);
    reply.end();
  });

  await new Promise((resolveListen, rejectListen) => {
    server.once('error', rejectListen);
    server.listen(0, '127.0.0.1', () => resolveListen(undefined));
  });
  const addr = /** @type {import('node:net').AddressInfo} */ (server.address());
  return { server, baseUrl: `http://127.0.0.1:${addr.port}` };
}

async function stopBrowser() {
  const { chrome, profile, ws } = res;
  res.ws = null;
  res.chrome = null;
  res.profile = null;
  try {
    ws?.close();
  } catch {
    // closed
  }
  await stopChrome(chrome);
  if (profile) removeDir(profile);
}

/**
 * Verify one (page, viewport, theme) case in Headless Chromium.
 * @param {import('../demo/cdp.js').Cdp} cdp
 * @param {string[]} errors
 * @param {{ external: string[], fontIntercepted: number }} netLog
 * @param {{ kind: 'm3' | 'm4', path: string, expectedItems: number, pageId: string }} pageSpec
 * @param {string} baseUrl
 * @param {{ name: string, width: number, height: number }} vp
 * @param {string} theme
 */
async function runCase(cdp, errors, netLog, pageSpec, baseUrl, vp, theme) {
  const errStart = errors.length;
  const extStart = netLog.external.length;
  const fontStart = netLog.fontIntercepted;

  await cdp.send('Emulation.setDeviceMetricsOverride', {
    width: vp.width,
    height: vp.height,
    deviceScaleFactor: 1,
    mobile: vp.width <= 480,
  });
  await cdp.send('Emulation.setEmulatedMedia', {
    features: [{ name: 'prefers-color-scheme', value: theme }],
  });

  // Navigate to about:blank first so localStorage can be cleared cleanly for this origin after navigation,
  // then navigate to the page and reset state.
  const url = `${baseUrl}${pageSpec.path}`;
  await cdp.send('Page.navigate', { url });
  await waitFor(
    cdp,
    async () => Boolean(await cdp.eval(`Boolean(document.querySelector('#doc .dtitle') && document.querySelectorAll('[data-u]').length > 0)`)),
    `${pageSpec.kind} ${vp.name} ${theme} initial render`,
    15_000,
  );

  // Clear localStorage and reload so each case tests a fresh undecided state.
  await cdp.eval(`localStorage.clear(); true;`);
  await cdp.send('Page.reload', { ignoreCache: true });
  await waitFor(
    cdp,
    async () => Boolean(await cdp.eval(`Boolean(document.querySelector('#doc .dtitle') && document.querySelectorAll('[data-u]').length > 0)`)),
    `${pageSpec.kind} ${vp.name} ${theme} clean reload`,
    15_000,
  );
  await sleep(150);

  // On desktop, also test switching to Side by side (`b`) view!
  let sbsChecked = false;
  let sbsVisible = false;
  let sbsOverflowPx = 0;
  if (vp.name === 'desktop') {
    sbsChecked = true;
    await cdp.eval(`
      document.dispatchEvent(new KeyboardEvent('keydown', { key: 'b', bubbles: true }));
      true;
    `);
    await waitFor(
      cdp,
      async () => Boolean(await cdp.eval(`Boolean(document.querySelector('#doc .sbs'))`)),
      `${pageSpec.kind} desktop ${theme} side-by-side view`,
      8_000,
    );
    await sleep(150);
    const sbsMetrics = await cdp.eval(`(() => {
      const sbs = document.querySelector('#doc .sbs');
      const colHeads = Array.from(document.querySelectorAll('#doc .sbs .colh')).map((el) => el.textContent?.trim() || '');
      return {
        visible: Boolean(sbs && sbs.getBoundingClientRect().width > 0 && colHeads.length === 2),
        overflow_px: Math.max(0, document.documentElement.scrollWidth - window.innerWidth),
      };
    })()`);
    sbsVisible = Boolean(sbsMetrics.visible);
    sbsOverflowPx = Number(sbsMetrics.overflow_px);
  }

  // Inspect rendered items, margin bubbles, overflow, theme, and DOM leak check.
  const domState = await cdp.eval(`((forbidden) => {
    const unitIds = new Set(Array.from(document.querySelectorAll('#doc [data-u]')).map((el) => el.dataset.u));
    const bubblesRight = document.querySelectorAll('#right .bub').length;
    const bubblesNotes = document.querySelectorAll('#notes .bub').length;
    const bubbleCount = Math.max(bubblesRight, bubblesNotes);
    const bodyText = document.body ? document.body.innerText : '';
    const leaked = forbidden.filter((tok) => bodyText.includes(tok));
    const overflowPx = Math.max(0, document.documentElement.scrollWidth - window.innerWidth);
    const appliedTheme = document.documentElement.dataset.theme || '';
    const mcountBefore = (document.querySelector('#mcount')?.textContent || '').trim();
    return {
      rendered_units: unitIds.size,
      bubble_count: bubbleCount,
      overflow_px: overflowPx,
      applied_theme: appliedTheme,
      leaked_count: leaked.length,
      mcount_before: mcountBefore,
    };
  })(${JSON.stringify(FORBIDDEN_DOM_TOKENS)})`);

  // Click the first decision button ("Accept", data-v="accept") in a margin bubble and verify state updates cleanly.
  const clickResult = await cdp.eval(`((pageId) => {
    const scope = document.querySelector('#right .bub') ? '#right' : '#notes';
    const firstBub = document.querySelector(scope + ' .bub');
    if (!firstBub) return { clicked: false, mcount_after: '', status_after: '', stored_count: 0 };
    const acceptBtn = firstBub.querySelector('button.opt[data-v="accept"]');
    if (!acceptBtn) return { clicked: false, mcount_after: '', status_after: '', stored_count: 0 };
    acceptBtn.click();
    const mcountAfter = (document.querySelector('#mcount')?.textContent || '').trim();
    const statusAfter = (firstBub.querySelector('[data-role="status"]')?.textContent || '').trim();
    let storedCount = 0;
    try {
      const saved = JSON.parse(localStorage.getItem('diff-review:' + pageId) || 'null');
      storedCount = saved && saved.answers ? Object.keys(saved.answers).length : 0;
    } catch {}
    return {
      clicked: true,
      mcount_after: mcountAfter,
      status_after: statusAfter,
      stored_count: storedCount,
    };
  })(${JSON.stringify(pageSpec.pageId)})`);

  const caseErrors = errors.slice(errStart);
  const caseExternal = netLog.external.slice(extStart);
  const caseFontIntercepted = netLog.fontIntercepted - fontStart;

  const decisionUpdated =
    clickResult.clicked
    && clickResult.status_after === 'Accepted'
    && clickResult.stored_count === 1
    && clickResult.mcount_after.startsWith('1/');

  const ok =
    caseErrors.length === 0
    && caseExternal.length === 0
    && domState.overflow_px === 0
    && (!sbsChecked || (sbsVisible && sbsOverflowPx === 0))
    && domState.rendered_units === pageSpec.expectedItems
    && domState.bubble_count === pageSpec.expectedItems
    && domState.applied_theme === theme
    && domState.leaked_count === 0
    && decisionUpdated;

  return {
    page: pageSpec.kind,
    viewport: vp.name,
    width: vp.width,
    height: vp.height,
    theme,
    ok,
    console_page_errors: caseErrors.length,
    external_requests_i9: caseExternal.length,
    template_font_imports_intercepted: caseFontIntercepted,
    horizontal_overflow_px: Math.max(domState.overflow_px, sbsOverflowPx),
    sbs_checked: sbsChecked,
    sbs_visible: sbsVisible,
    expected_items: pageSpec.expectedItems,
    rendered_items: domState.rendered_units,
    margin_bubbles: domState.bubble_count,
    applied_theme: domState.applied_theme,
    leaked_blind_or_gt_tokens: domState.leaked_count,
    decision_click_updated: decisionUpdated,
    mcount_before: domState.mcount_before,
    mcount_after: clickResult.mcount_after,
  };
}

async function main() {
  const pythonBin = argValue('--python') ?? DEFAULT_PYTHON;
  const sectionsPath = argValue('--sections') ?? DEFAULT_SECTIONS;
  const m3OutDir = argValue('--m3-out') ?? DEFAULT_M3_OUT;
  const m4OutDir = argValue('--m4-out') ?? DEFAULT_M4_OUT;
  const resultOut = resolve(argValue('--out') ?? DEFAULT_RESULT_OUT);

  const chromeBin = findChrome();
  if (!chromeBin) {
    throw new Error('Headless Chromium binary not found (set CHROME_BIN or install Playwright Chromium)');
  }

  const startedAt = new Date().toISOString();
  const t0 = Date.now();

  // 1. Build both real pages into gitignored output/d211-{m3,m4}-touchpoint/
  const m3Build = runPythonJson(pythonBin, [
    '-m',
    'service.review_d211_touchpoints',
    'build-m3',
    '--input',
    join(REPO_DIR, 'experiments', 'results', 'D211-M3-touchpoint-15pair.json'),
    '--sections',
    sectionsPath,
    '--out',
    m3OutDir,
  ]);
  const m4Build = runPythonJson(pythonBin, [
    '-m',
    'service.review_d211_touchpoints',
    'build-m4',
    '--input',
    join(REPO_DIR, 'experiments', 'results', 'D211-M4-touchpoint-20pair.json'),
    '--sections',
    sectionsPath,
    '--out',
    m4OutDir,
    '--seed',
    '21104',
  ]);

  const { server, baseUrl } = await startStaticServer(
    join(m3OutDir, 'index.html'),
    join(m4OutDir, 'index.html'),
  );

  const netLog = { external: /** @type {string[]} */ ([]), fontIntercepted: 0 };

  try {
    const { cdp, errors } = await connect(chromeBin, 'd211-touchpoints-chrome-');

    // Enforce offline I9: allow only loopback; fulfill template's pinned font @imports with empty CSS locally.
    await cdp.send('Fetch.enable', {
      patterns: [{ urlPattern: 'http://*' }, { urlPattern: 'https://*' }],
    });
    cdp.listeners.push((method, params) => {
      if (method !== 'Fetch.requestPaused') return;
      const reqId = params.requestId;
      const reqUrl = String(params.request?.url || '');
      if (reqUrl.startsWith('http://127.0.0.1:') || reqUrl.startsWith('http://localhost:')) {
        cdp.send('Fetch.continueRequest', { requestId: reqId }).catch(() => {});
        return;
      }
      if (reqUrl.startsWith(TEMPLATE_FONT_PREFIX)) {
        netLog.fontIntercepted += 1;
        cdp.send('Fetch.fulfillRequest', {
          requestId: reqId,
          responseCode: 200,
          responseHeaders: [{ name: 'Content-Type', value: 'text/css; charset=utf-8' }],
          body: '',
        }).catch(() => {});
        return;
      }
      netLog.external.push(reqUrl);
      cdp.send('Fetch.failRequest', { requestId: reqId, errorReason: 'BlockedByClient' }).catch(() => {});
    });

    const pages = [
      { kind: /** @type {const} */ ('m3'), path: '/m3/', expectedItems: 15, pageId: m3Build.page },
      { kind: /** @type {const} */ ('m4'), path: '/m4/', expectedItems: 20, pageId: m4Build.page },
    ];

    const cases = [];
    for (const pageSpec of pages) {
      for (const vp of VIEWPORTS) {
        for (const theme of THEMES) {
          const c = await runCase(cdp, errors, netLog, pageSpec, baseUrl, vp, theme);
          cases.push(c);
          console.log(
            `[${c.ok ? 'PASS' : 'FAIL'}] ${c.page} ${c.viewport} (${c.width}x${c.height}) ${c.theme}: `
            + `errors=${c.console_page_errors} ext=${c.external_requests_i9} `
            + `overflow=${c.horizontal_overflow_px}px sbs=${c.sbs_checked ? c.sbs_visible : 'n/a'} `
            + `items=${c.rendered_items}/${c.expected_items} bubbles=${c.margin_bubbles} `
            + `leaked=${c.leaked_blind_or_gt_tokens} click=${c.decision_click_updated} (${c.mcount_after})`,
          );
        }
      }
    }

    const overallOk = cases.every((c) => c.ok);
    const summary = {
      schema_version: 'd211-touchpoints-browser-v1',
      timestamp_utc: startedAt,
      elapsed_ms: Date.now() - t0,
      basis: 'LLM-built / Headless Chromium verification of D-211 M3 & M4 diff-review pages (provisional)',
      expert_count: 0,
      cost_usd: 0.0,
      offline_i9: true,
      overall_ok: overallOk,
      cases_total: cases.length,
      cases_passed: cases.filter((c) => c.ok).length,
      builds: {
        m3: {
          page: m3Build.page,
          pair_count: m3Build.pair_count,
          documents: m3Build.documents,
          anchor_a_context_matched: m3Build.anchor_a_context_matched,
          anchor_b_context_matched: m3Build.anchor_b_context_matched,
          template_sha256: m3Build.template_sha256,
          page_sha256: m3Build.page_sha256,
        },
        m4: {
          page: m4Build.page,
          seed: m4Build.seed,
          pair_count: m4Build.pair_count,
          documents: m4Build.documents,
          context_matched: m4Build.context_matched,
          option_x_counts: m4Build.option_x_counts,
          template_sha256: m4Build.template_sha256,
          page_sha256: m4Build.page_sha256,
        },
      },
      cases,
    };

    mkdirSync(dirname(resultOut), { recursive: true });
    const tmpOut = `${resultOut}.tmp.${process.pid}`;
    writeFileSync(tmpOut, JSON.stringify(summary, null, 2) + '\n', 'utf8');
    renameSync(tmpOut, resultOut);
    console.log(`Wrote counts-only browser verification result to ${resultOut} (overall_ok=${overallOk})`);

    if (!overallOk) {
      process.exitCode = 1;
    }
  } finally {
    await stopBrowser();
    server.close();
  }
}

main().catch((err) => {
  console.error(err instanceof Error ? err.stack ?? err.message : String(err));
  process.exit(1);
});
