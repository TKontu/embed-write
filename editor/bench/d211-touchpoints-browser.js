#!/usr/bin/env node
// @ts-check
// R313/A948 D-213 & D-211 M4 Touchpoint Review Page live Headless Chromium verification
// (D-213, D-211 M4, D-212, D-199, D-197, D-079, D-080, I8, I9).
//
// Verifies that M3 is refused per D-213, builds the D-211 M4 page into gitignored
// /work/embed-write/output/d211-m4-touchpoint/ with m4_key.json written outside the
// public directory to /work/embed-write/output/d211-touchpoint-keys/m4_key.json, serves
// M4 over an ephemeral loopback HTTP server, and verifies M4 in real Headless Chromium
// across 4 viewport/theme combinations (1440x900 & 390x844 in light & dark) with the
// hardened D-213 visual-premise check and desktop first-load PNG screenshot capture.
// Writes counts/metrics-only JSON to experiments/results/D211-M3-M4-touchpoints-browser.json.
// Developer bench, unwired by design; CI has no browser.

import { execFileSync, spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, renameSync, statSync, writeFileSync } from 'node:fs';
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
const DEFAULT_M4_OUT = '/work/embed-write/output/d211-m4-touchpoint';
const DEFAULT_M4_KEY_OUT = '/work/embed-write/output/d211-touchpoint-keys/m4_key.json';
const DEFAULT_SHOT_OUT = '/work/embed-write/output/d211-m4-touchpoint/shots/desktop-first-load.png';
const DEFAULT_RESULT_OUT = join(REPO_DIR, 'experiments', 'results', 'D211-M3-M4-touchpoints-browser.json');

const VIEWPORTS = [
  { name: 'desktop', width: 1440, height: 900 },
  { name: 'mobile', width: 390, height: 844 },
];
const THEMES = ['light', 'dark'];

const TEMPLATE_FONT_PREFIX = 'https://cdn.jsdelivr.net/npm/@fontsource-variable/';
const MAX_SINGLE_DEL_PARAGRAPH_RATIO = 0.85;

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
 * Confirm M3 build is refused per D-213.
 * @param {string} pythonBin
 * @returns {boolean}
 */
function verifyM3RefusedPerD213(pythonBin) {
  const proc = spawnSync(
    pythonBin,
    [
      '-m',
      'service.review_d211_touchpoints',
      '--m3',
      '--input',
      join(REPO_DIR, 'experiments', 'results', 'D211-M3-touchpoint-15pair.json'),
      '--out',
      '/tmp/d213-m3-refusal-check',
    ],
    { cwd: REPO_DIR, encoding: 'utf8' },
  );
  return proc.status !== 0 && String(proc.stderr || '').includes('D-213');
}

/**
 * Start an ephemeral loopback HTTP server serving the built M4 HTML page.
 * @param {string} m4HtmlPath
 */
async function startStaticServer(m4HtmlPath) {
  const m4Html = readFileSync(m4HtmlPath, 'utf8');

  const server = createServer((req, reply) => {
    const pathname = (req.url || '/').split('?')[0];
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
 * Verify one (M4, viewport, theme) case in Headless Chromium.
 * @param {import('../demo/cdp.js').Cdp} cdp
 * @param {string[]} errors
 * @param {{ external: string[], fontIntercepted: number }} netLog
 * @param {{ kind: 'm4', path: string, expectedItems: number, pageId: string }} pageSpec
 * @param {string} baseUrl
 * @param {{ name: string, width: number, height: number }} vp
 * @param {string} theme
 * @param {string | null} screenshotPath
 */
async function runCase(cdp, errors, netLog, pageSpec, baseUrl, vp, theme, screenshotPath) {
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

  const url = `${baseUrl}${pageSpec.path}`;
  await cdp.send('Page.navigate', { url });
  await waitFor(
    cdp,
    async () => Boolean(await cdp.eval(`Boolean(document.querySelector('#doc .dtitle') && document.querySelectorAll('[data-u]').length > 0)`)),
    `${pageSpec.kind} ${vp.name} ${theme} initial render`,
    15_000,
  );

  // Clear localStorage and reload so each case tests a fresh first-load undecided state.
  await cdp.eval(`localStorage.clear(); true;`);
  await cdp.send('Page.reload', { ignoreCache: true });
  await waitFor(
    cdp,
    async () => Boolean(await cdp.eval(`Boolean(document.querySelector('#doc .dtitle') && document.querySelectorAll('[data-u]').length > 0)`)),
    `${pageSpec.kind} ${vp.name} ${theme} clean reload`,
    15_000,
  );
  await sleep(200);

  // Hardened D-213 visual-premise check on FIRST LOAD (inline view):
  // - Inspect all rendered <del> and .chg.del spans inside #doc paragraphs; assert NO paragraph
  //   has a single deleted span covering >= 85% of the paragraph's text.
  // - Assert both "Option X (edit to original):" and "Option Y (edit to original):" are visibly
  //   rendered on first load.
  const firstLoadCheck = await cdp.eval(`(() => {
    const paras = Array.from(document.querySelectorAll('#doc p'));
    let maxDelRatio = 0;
    let delElementsInspected = 0;
    let fullParagraphDelCount = 0;
    let optXVisible = 0;
    let optYVisible = 0;
    for (const p of paras) {
      const pText = (p.textContent || '').trim();
      const pLen = pText.length;
      const rect = p.getBoundingClientRect();
      const isVisible = rect.width > 0 && rect.height > 0 && getComputedStyle(p).display !== 'none';
      if (isVisible && pText.includes('Option X (edit to original):')) optXVisible += 1;
      if (isVisible && pText.includes('Option Y (edit to original):')) optYVisible += 1;
      if (pLen === 0) continue;
      const dels = Array.from(p.querySelectorAll('del, .chg.del'));
      for (const d of dels) {
        delElementsInspected += 1;
        const ratio = (d.textContent || '').trim().length / pLen;
        if (ratio > maxDelRatio) maxDelRatio = ratio;
        if (ratio >= 0.85) fullParagraphDelCount += 1;
      }
    }
    const overflowPx = Math.max(0, document.documentElement.scrollWidth - window.innerWidth);
    return {
      max_del_paragraph_ratio: Number(maxDelRatio.toFixed(4)),
      del_elements_inspected: delElementsInspected,
      full_paragraph_del_count: fullParagraphDelCount,
      option_x_visible_count: optXVisible,
      option_y_visible_count: optYVisible,
      first_load_overflow_px: overflowPx,
    };
  })()`);

  // Capture desktop (1440x900) light-mode first-load PNG screenshot for loop-manager inspection.
  let screenshotBytes = 0;
  if (screenshotPath) {
    const shot = await cdp.send('Page.captureScreenshot', { format: 'png' });
    mkdirSync(dirname(screenshotPath), { recursive: true });
    writeFileSync(screenshotPath, Buffer.from(shot.data, 'base64'));
    screenshotBytes = statSync(screenshotPath).size;
  }

  // On desktop, also test switching to Side by side (`b`) view.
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

  const d213PremiseOk =
    firstLoadCheck.del_elements_inspected > 0
    && firstLoadCheck.full_paragraph_del_count === 0
    && firstLoadCheck.max_del_paragraph_ratio < MAX_SINGLE_DEL_PARAGRAPH_RATIO
    && firstLoadCheck.option_x_visible_count === pageSpec.expectedItems
    && firstLoadCheck.option_y_visible_count === pageSpec.expectedItems;

  const screenshotOk = !screenshotPath || screenshotBytes > 0;
  const maxOverflowPx = Math.max(
    firstLoadCheck.first_load_overflow_px,
    domState.overflow_px,
    sbsOverflowPx,
  );

  const ok =
    caseErrors.length === 0
    && caseExternal.length === 0
    && maxOverflowPx === 0
    && (!sbsChecked || (sbsVisible && sbsOverflowPx === 0))
    && domState.rendered_units === pageSpec.expectedItems
    && domState.bubble_count === pageSpec.expectedItems
    && domState.applied_theme === theme
    && domState.leaked_count === 0
    && decisionUpdated
    && d213PremiseOk
    && screenshotOk;

  return {
    page: pageSpec.kind,
    viewport: vp.name,
    width: vp.width,
    height: vp.height,
    theme,
    ok,
    d213_premise_ok: d213PremiseOk,
    max_del_paragraph_ratio: firstLoadCheck.max_del_paragraph_ratio,
    del_elements_inspected: firstLoadCheck.del_elements_inspected,
    full_paragraph_del_count: firstLoadCheck.full_paragraph_del_count,
    option_x_visible_count: firstLoadCheck.option_x_visible_count,
    option_y_visible_count: firstLoadCheck.option_y_visible_count,
    screenshot_bytes: screenshotBytes,
    console_page_errors: caseErrors.length,
    external_requests_i9: caseExternal.length,
    template_font_imports_intercepted: caseFontIntercepted,
    horizontal_overflow_px: maxOverflowPx,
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
  const m4OutDir = argValue('--m4-out') ?? DEFAULT_M4_OUT;
  const m4KeyOut = argValue('--key-out') ?? DEFAULT_M4_KEY_OUT;
  const shotOut = argValue('--shot-out') ?? DEFAULT_SHOT_OUT;
  const resultOut = resolve(argValue('--out') ?? DEFAULT_RESULT_OUT);
  const gqLeaseId = argValue('--gq-lease-id') ?? process.env.GQ_LEASE_ID ?? process.env.GQ_LEASE ?? 'unrecorded';

  const chromeBin = findChrome();
  if (!chromeBin) {
    throw new Error('Headless Chromium binary not found (set CHROME_BIN or install Playwright Chromium)');
  }

  const startedAt = new Date().toISOString();
  const t0 = Date.now();

  // 1. Confirm M3 is refused per D-213.
  const m3RefusedPerD213 = verifyM3RefusedPerD213(pythonBin);
  if (!m3RefusedPerD213) {
    throw new Error('D-213 guard failed: --m3 was not refused with D-213');
  }

  // 2. Build M4 into gitignored output/d211-m4-touchpoint/ with key written outside public dir.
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
    '--key-out',
    m4KeyOut,
    '--seed',
    '21104',
  ]);
  const keySeparatedFromPublicDir = !existsSync(join(m4OutDir, 'm4_key.json')) && existsSync(m4KeyOut);
  if (!keySeparatedFromPublicDir) {
    throw new Error('m4_key.json must not exist inside public d211-m4-touchpoint directory');
  }

  const { server, baseUrl } = await startStaticServer(join(m4OutDir, 'index.html'));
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

    const pageSpec = {
      kind: /** @type {const} */ ('m4'),
      path: '/m4/',
      expectedItems: 20,
      pageId: m4Build.page,
    };

    const cases = [];
    for (const vp of VIEWPORTS) {
      for (const theme of THEMES) {
        const takeShot = vp.name === 'desktop' && theme === 'light' ? shotOut : null;
        const c = await runCase(cdp, errors, netLog, pageSpec, baseUrl, vp, theme, takeShot);
        cases.push(c);
        console.log(
          `[${c.ok ? 'PASS' : 'FAIL'}] ${c.page} ${c.viewport} (${c.width}x${c.height}) ${c.theme}: `
          + `d213=${c.d213_premise_ok} maxDel=${c.max_del_paragraph_ratio} `
          + `optX=${c.option_x_visible_count} optY=${c.option_y_visible_count} `
          + `errors=${c.console_page_errors} ext=${c.external_requests_i9} `
          + `overflow=${c.horizontal_overflow_px}px sbs=${c.sbs_checked ? c.sbs_visible : 'n/a'} `
          + `items=${c.rendered_items}/${c.expected_items} bubbles=${c.margin_bubbles} `
          + `leaked=${c.leaked_blind_or_gt_tokens} click=${c.decision_click_updated} (${c.mcount_after})`
          + (c.screenshot_bytes > 0 ? ` shot=${c.screenshot_bytes}B` : ''),
        );
      }
    }

    const maxDelParagraphRatio = Math.max(...cases.map((c) => c.max_del_paragraph_ratio));
    const desktopShotBytes = cases.find((c) => c.viewport === 'desktop' && c.theme === 'light')?.screenshot_bytes ?? 0;
    const d213Compliant =
      m3RefusedPerD213
      && keySeparatedFromPublicDir
      && desktopShotBytes > 0
      && cases.every((c) => c.d213_premise_ok);
    const overallOk = d213Compliant && cases.every((c) => c.ok);

    const summary = {
      schema_version: 'd211-touchpoints-browser-v2',
      timestamp_utc: startedAt,
      elapsed_ms: Date.now() - t0,
      basis: 'LLM-built / public arXiv D-213 M4 touchpoint & synthetic browser verification (provisional)',
      expert_count: 0,
      cost_usd: 0.0,
      offline_i9: true,
      d213_compliant: d213Compliant,
      m3_refused_per_d213: m3RefusedPerD213,
      key_separated_from_public_dir: keySeparatedFromPublicDir,
      max_del_paragraph_ratio: maxDelParagraphRatio,
      desktop_first_load_screenshot_bytes: desktopShotBytes,
      gq_lease_id: gqLeaseId,
      overall_ok: overallOk,
      cases_total: cases.length,
      cases_passed: cases.filter((c) => c.ok).length,
      builds: {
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
