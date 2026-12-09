#!/usr/bin/env node
// @ts-check
// ED-04 / FM-01 / FM-02 thin-demo residual: drive the demo's keyboard paths in a real headless
// Chromium over the DevTools protocol (Node's built-in WebSocket; no new dependency) and print
// one PASS/FAIL line per step. Developer tool, run by `npm run smoke:browser`; NOT part of
// `npm test` (CI has no browser). Local only (I9): the page and DevTools are on 127.0.0.1.
// Markdown is read the way the page exposes it: app.js's exported `demoState.editor.getMarkdown()`
// (the same call its Save button sends). Samples are a temp copy of examples/demo.
// DE-07: `npm run smoke:browser -- --report <file.md> --placement <json>` instead runs the
// placement checks on that report (two temp copies in the system temp folder, removed after):
// the page loads with 0 exceptions, the margin marks equal the sidecar's items, the action selects
// and outlines a block, and a no-edit save equals the same save without --placement. It prints
// counts only, never the report's text. DE-08 adds, at 1280 by 900: the list entries equal the
// sidecar's items, no move control or legend is shown, every entry selects its sentence and after
// the action the outline's top lies below the sticky header and in view, and the limits text is in
// view after scrolling to the last item. DE-09 runs these at 1280 by 900 and 1366 by 768 and adds
// P9 per viewport: for every entry (choice, previous, next) the action button is in view without
// scrolling the panel, the current entry is in view in the list, at most one scroll area besides the
// document; the limits text is whole or opens whole, word for word; the marks' labels use the list's numbers.
// DE-10 adds P10 per viewport, for every item: a choice leaves an empty selection, one typed key leaves
// the sentence, Ctrl+Z gives the loaded text back (Ctrl+Shift+Z redoes), the current entry is wholly in
// the list at window scroll 0 and after a resize to the other viewport, and a click on a dotted sentence
// shuts the opened limits text. Nothing is saved there; P4/P5 load the page anew.
// DE-11: `--static [ROOT]` runs P1 to P3 and P6 to P10 on the static page (build-static.js) registered as
// page demo-placement-r313 in a temp copy of the review-server root ROOT, served by a throwaway
// `service.review_server serve` on 127.0.0.1; P1 also counts requests (only the page itself), S2 checks
// no Save control and previous/next through every item; no saves (P4/P5 are not run). P2 checks the one-line banner.
// DE-12: `--characterisation C` inlines the zone and score sidecar in that static page and adds P11 per viewport,
// right after the load and the page's own scroll to the first suggestion (no other scroll): the bounding
// rectangles of at least one zone band, one epistemic highlight, both legends and the first suggestion's ◆ lie
// inside innerWidth by innerHeight (bands, highlights and the ◆ also below the sticky header and legend strip); any outside is a
// FAIL. `--shots DIR` saves that first screen as a PNG per viewport (DIR private, under output/).
import { spawn } from 'node:child_process';
import { copyFileSync, cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { basename, dirname, join, resolve } from 'node:path';
import { parseMarkdown } from 'docmodel';
import { DEFAULT_DIR, REPO_DIR, startServer } from './server.js';
import { BANNER_LINE, BANNER_MORE } from './banner.js';
import { buildStaticPage } from './build-static.js';

const OVERALL_MS = 480_000;
const SAMPLE = 'synthetic-sample-1.md';

function findChrome() {
  if (process.env.CHROME_BIN) return existsSync(process.env.CHROME_BIN) ? process.env.CHROME_BIN : null;
  const base = join(homedir(), '.cache', 'ms-playwright');
  if (!existsSync(base)) return null;
  const revs = readdirSync(base)
    .map((d) => /^chromium-(\d+)$/.exec(d))
    .filter((m) => m !== null)
    .map((m) => ({ rev: Number(m[1]), bin: join(base, m[0], 'chrome-linux', 'chrome') }))
    .filter((c) => existsSync(c.bin))
    .sort((a, b) => b.rev - a.rev);
  return revs[0]?.bin ?? null;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** @type {{ chrome: import('node:child_process').ChildProcess | null, profile: string | null, samples: string | null, server: any, ws: WebSocket | null }} */
const res = { chrome: null, profile: null, samples: null, server: null, ws: null };
let cleaned = false;
async function cleanup() {
  if (cleaned) return;
  cleaned = true;
  try { res.ws?.close(); } catch { /* closed */ }
  const chrome = res.chrome;
  if (chrome?.pid) {
    // Chromium runs in its own process group (spawned detached). Its helper processes (zygote,
    // renderers, GPU, utility) outlive the browser process and keep writing to the profile, so
    // signal and wait for the whole group, not only the browser pid.
    const pgid = chrome.pid;
    /** @param {NodeJS.Signals | 0} sig @returns {boolean} true while the group has a process */
    const group = (sig) => { try { process.kill(-pgid, sig); return true; } catch { return false; } };
    /** @param {number} ms */
    const gone = async (ms) => {
      for (const end = Date.now() + ms; Date.now() < end;) { if (!group(0)) return true; await sleep(50); }
      return !group(0);
    };
    group('SIGTERM');
    if (!(await gone(3000))) { group('SIGKILL'); await gone(2000); }
  }
  try { await res.server?.close(); } catch { /* closed */ }
  for (const dir of [res.profile, res.samples]) {
    // Retry in case a process outside the group (e.g. the crash handler) still races a write
    // (ENOTEMPTY/EBUSY); a dir that still cannot be removed is reported, not hidden.
    if (dir) try { rmSync(dir, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 }); } catch (err) { console.log(`NOTE: could not remove ${dir}: ${err instanceof Error ? err.message : String(err)}`); }
  }
}

/**
 * The sandboxed launch first; `--no-sandbox` only when Chromium says it has no usable sandbox
 * (e.g. AppArmor-restricted user namespaces), and the run says so.
 * @param {string} bin @param {string} profile
 */
async function launchChrome(bin, profile) {
  try {
    return await launch(bin, profile, false);
  } catch (err) {
    if (!/No usable sandbox/.test(String(err))) throw err;
    console.log('NOTE: Chromium has no usable sandbox on this host; relaunching with --no-sandbox');
    return launch(bin, profile, true);
  }
}

/** @param {string} bin @param {string} profile @param {boolean} noSandbox @returns {Promise<{ port: number, version: string }>} */
function launch(bin, profile, noSandbox) {
  const args = ['--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profile}`,
    '--remote-debugging-address=127.0.0.1', '--no-first-run', '--no-default-browser-check',
    '--disable-extensions', '--disable-background-networking', '--disable-sync',
    '--disable-component-update', '--window-size=1280,900', 'about:blank'];
  if (noSandbox) args.unshift('--no-sandbox');
  const chrome = spawn(bin, args, { stdio: ['ignore', 'ignore', 'pipe'], detached: true });
  res.chrome = chrome;
  return new Promise((resolveLaunch, reject) => {
    let err = '';
    chrome.stderr?.on('data', (d) => {
      err += d.toString();
      const m = /DevTools listening on ws:\/\/127\.0\.0\.1:(\d+)\//.exec(err);
      if (m) resolveLaunch({ port: Number(m[1]), version: '' });
    });
    chrome.once('exit', (code) => reject(new Error(`Chromium exited (${code}) before DevTools was ready:\n${err.slice(-2000)}`)));
  });
}

/** Minimal CDP session over one page target. */
class Cdp {
  /** @param {WebSocket} ws */
  constructor(ws) {
    this.ws = ws;
    this.id = 0;
    /** @type {Map<number, { resolve: (v: any) => void, reject: (e: Error) => void }>} */
    this.pending = new Map();
    /** @type {((method: string, params: any) => void)[]} */
    this.listeners = [];
    ws.addEventListener('message', (ev) => {
      const msg = JSON.parse(String(ev.data));
      if (msg.id !== undefined) {
        const p = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) p?.reject(new Error(`${msg.error.message}`)); else p?.resolve(msg.result);
      } else for (const l of this.listeners) l(msg.method, msg.params);
    });
  }
  /** @param {string} method @param {any} [params] @returns {Promise<any>} */
  send(method, params = {}) {
    const id = ++this.id;
    return new Promise((resolveSend, reject) => {
      this.pending.set(id, { resolve: resolveSend, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }
  /** @param {string} expression */
  async eval(expression) {
    const r = await this.send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    if (r.exceptionDetails) throw new Error(`page eval failed: ${r.exceptionDetails.exception?.description ?? r.exceptionDetails.text}`);
    return r.result.value;
  }
}

const KEYS = {
  Enter: { code: 'Enter', vk: 13, text: '\r' },
  Tab: { code: 'Tab', vk: 9 },
  Escape: { code: 'Escape', vk: 27 },
  Backspace: { code: 'Backspace', vk: 8 },
  End: { code: 'End', vk: 35 },
  ArrowLeft: { code: 'ArrowLeft', vk: 37 },
  ArrowRight: { code: 'ArrowRight', vk: 39 },
  ' ': { code: 'Space', vk: 32, text: ' ' },
};
const CTRL = 2;
const SHIFT = 8;

/** @param {Cdp} cdp @param {string} key @param {number} [modifiers] */
async function press(cdp, key, modifiers = 0) {
  /** @type {any} */
  let info = /** @type {any} */ (KEYS)[key];
  if (!info) {
    const upper = key.toUpperCase();
    if (/^[a-z]$/i.test(key)) info = { code: `Key${upper}`, vk: upper.charCodeAt(0), text: key };
    else if (/^[0-9]$/.test(key)) info = { code: `Digit${key}`, vk: key.charCodeAt(0), text: key };
    else info = { code: '', vk: 0, text: key };
  }
  const shifted = (modifiers & SHIFT) && /^[a-z]$/.test(key);
  const keyName = shifted ? key.toUpperCase() : key;
  const text = (modifiers & CTRL) ? undefined : info.text && (shifted ? info.text.toUpperCase() : info.text);
  await cdp.send('Input.dispatchKeyEvent', {
    type: text ? 'keyDown' : 'rawKeyDown', key: keyName, code: info.code,
    windowsVirtualKeyCode: info.vk, nativeVirtualKeyCode: info.vk, modifiers,
    ...(text ? { text, unmodifiedText: text } : {}),
  });
  await cdp.send('Input.dispatchKeyEvent', { type: 'keyUp', key: keyName, code: info.code,
    windowsVirtualKeyCode: info.vk, nativeVirtualKeyCode: info.vk, modifiers });
}

/** @param {Cdp} cdp @param {string} text */
async function type(cdp, text) {
  for (const ch of text) await press(cdp, ch);
}

/** @param {Cdp} cdp @param {number} x @param {number} y @param {number} [clicks] */
async function click(cdp, x, y, clicks = 1) {
  await cdp.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x, y });
  for (let n = 1; n <= clicks; n += 1) {
    await cdp.send('Input.dispatchMouseEvent', { type: 'mousePressed', x, y, button: 'left', clickCount: n });
    await cdp.send('Input.dispatchMouseEvent', { type: 'mouseReleased', x, y, button: 'left', clickCount: n });
  }
}

/** The page's app module: served by the demo server, or (DE-11) the static page's import-map key. */
let APP = '/@app/demo/app.js';

/** @param {Cdp} cdp */
async function markdown(cdp) { return /** @type {string} */ (await cdp.eval(`(async () => (await import('${APP}')).demoState.editor.getMarkdown())()`)); }

/** @param {Cdp} cdp @param {() => Promise<boolean>} cond @param {string} what @param {number} [ms] */
async function waitFor(cdp, cond, what, ms = 15000) {
  const end = Date.now() + ms;
  while (Date.now() < end) {
    if (await cond().catch(() => false)) return;
    await sleep(50);
  }
  throw new Error(`timed out waiting for ${what}`);
}

/** Reload and wait until the sample is loaded in the editor. @param {Cdp} cdp @param {string} url */
async function loadPage(cdp, url) {
  await cdp.send('Page.navigate', { url });
  await waitFor(cdp, () => cdp.eval(`(document.getElementById('status')?.textContent ?? '').startsWith('Loaded ')
    && !!document.querySelector('#editor .ProseMirror')`), 'the sample to load');
}

/** Double-click a word inside the editor; returns the selected text. @param {Cdp} cdp @param {string} word */
async function selectWord(cdp, word) {
  const rect = await cdp.eval(`(() => {
    const root = document.querySelector('#editor .ProseMirror');
    const walk = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    for (let n = walk.nextNode(); n; n = walk.nextNode()) {
      const i = n.data.search(new RegExp('\\\\b${word}\\\\b'));
      if (i < 0) continue;
      const r = document.createRange(); r.setStart(n, i); r.setEnd(n, i + ${word.length});
      r.startContainer.parentElement.scrollIntoView({ block: 'center' });
      const b = r.getBoundingClientRect();
      return { x: b.left + b.width / 2, y: b.top + b.height / 2 };
    }
    return null;
  })()`);
  if (!rect) throw new Error(`word ${word} not found in the editor`);
  // A double-click right after an earlier one on the same spot counts as a triple-click
  // (paragraph selection) in Chromium; wait out the multi-click interval first.
  await sleep(700);
  await click(cdp, rect.x, rect.y, 2);
  await sleep(150);
  return /** @type {string} */ (await cdp.eval(`window.getSelection().toString()`));
}

/** Put the caret at the end of the block whose text starts with `prefix`. @param {Cdp} cdp @param {string} prefix */
async function caretAtEnd(cdp, prefix) {
  const rect = await cdp.eval(`(() => {
    const el = [...document.querySelectorAll('#editor .ProseMirror > *')].find((e) => e.textContent.startsWith(${JSON.stringify(prefix)}));
    if (!el) return null;
    el.scrollIntoView({ block: 'center' });
    const walk = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
    let last = null; for (let n = walk.nextNode(); n; n = walk.nextNode()) last = n;
    const r = document.createRange(); r.setStart(last, last.data.length - 1); r.setEnd(last, last.data.length);
    const b = r.getBoundingClientRect();
    return { x: b.right + 1, y: b.top + b.height / 2 };
  })()`);
  if (!rect) throw new Error(`no block starts with ${prefix}`);
  await click(cdp, rect.x, rect.y);
  await press(cdp, 'End');
  await sleep(100);
}

const quote = (s) => JSON.stringify(s);
/** First differing line between two Markdown strings, for a FAIL message. */
function diffLine(before, after) {
  const a = before.split('\n'); const b = after.split('\n');
  for (let i = 0; i < Math.max(a.length, b.length); i += 1) {
    if (a[i] !== b[i]) return `line ${i + 1}: ${quote(a[i] ?? '')} -> ${quote(b[i] ?? '')}`;
  }
  return 'no change';
}

/**
 * Launch Chromium on a fresh profile and attach to its page; collect uncaught exceptions,
 * console.error/assert and error log entries into `errors`.
 * @param {string} bin @returns {Promise<{ cdp: Cdp, errors: string[] }>}
 */
async function connect(bin) {
  res.profile = mkdtempSync(join(tmpdir(), 'smoke-chrome-'));
  const { port } = await launchChrome(bin, res.profile);
  const version = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json();
  console.log(`Chromium: ${version.Browser} (${bin})`);
  const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
  const page = targets.find((t) => t.type === 'page');
  if (!page) throw new Error('no page target');
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  res.ws = ws;
  await new Promise((r, j) => { ws.addEventListener('open', r, { once: true }); ws.addEventListener('error', () => j(new Error('DevTools socket error')), { once: true }); });
  const cdp = new Cdp(ws);
  /** @type {string[]} */
  const errors = [];
  cdp.listeners.push((method, params) => {
    if (method === 'Runtime.exceptionThrown') errors.push(`exception: ${params.exceptionDetails.exception?.description ?? params.exceptionDetails.text}`);
    if (method === 'Runtime.consoleAPICalled' && (params.type === 'error' || params.type === 'assert')) {
      errors.push(`console.${params.type}: ${params.args.map((a) => a.value ?? a.description).join(' ')}`);
    }
    if (method === 'Log.entryAdded' && params.entry.level === 'error') errors.push(`log: ${params.entry.text} ${params.entry.url ?? ''}`);
  });
  await cdp.send('Runtime.enable');
  await cdp.send('Log.enable');
  await cdp.send('Page.enable');
  return { cdp, errors };
}

/** @param {string} flag @returns {string | undefined} */
function argValue(flag) {
  const index = process.argv.indexOf(flag);
  return index >= 0 ? process.argv[index + 1] : undefined;
}

/**
 * DE-07: the real-report placement run. Counts only; no text of the report is printed.
 * @param {string} bin @param {string} reportArg @param {string} placementArg
 */
async function placementRun(bin, reportArg, placementArg, staticRoot) {
  const placement = resolve(placementArg);
  const side = JSON.parse(readFileSync(placement, 'utf8'));
  const n = side.items.length;
  const isStatic = staticRoot !== undefined;
  // DE-11: the temp copies live in the system temp folder, never beside the sidecar.
  res.samples = mkdtempSync(join(tmpdir(), 'smoke-placement-'));
  const name = basename(reportArg);
  const copies = { with: join(res.samples, 'with', name), without: join(res.samples, 'without', name) };
  for (const f of Object.values(copies)) { mkdirSync(dirname(f)); copyFileSync(resolve(reportArg), f); }
  const built = readFileSync(resolve(reportArg), 'utf8');
  const serve = (report, withPlacement) => startServer({ report, port: 0, ...(withPlacement ? { placement } : {}),
    correctionsDir: join(res.samples, '.corrections'), sectionCorrectionsDir: join(res.samples, '.section-corrections') });
  const { cdp, errors } = await connect(bin);
  await cdp.send('Network.enable');
  await cdp.send('Network.setCacheDisabled', { cacheDisabled: true });
  // Report mode serves no corrections/support/register/moves/sections routes; app.js treats their 404 as "none".
  const optional = /Failed to load resource: .*404.* http:\/\/127\.0\.0\.1:\d+\/api\/(sections|moves|support|register|placement|corrections)\//;
  let passed = 0;
  let failed = 0;
  /** @param {string} label @param {() => Promise<string | null>} body */
  const step = async (label, body) => {
    errors.length = 0;
    let problem;
    try { problem = await body(); } catch (err) { problem = `error: ${err instanceof Error ? err.message : String(err)}`; }
    await sleep(50);
    const real = errors.filter((e) => !optional.test(e));
    if (real.length && problem === null) problem = `${real.length} exception(s)/console error(s): ${real.join(' | ')}`;
    if (problem === null) { passed += 1; console.log(`PASS ${label}`); } else { failed += 1; console.log(`FAIL ${label} — ${problem}`); }
  };
  /** Click Save and wait for the status; returns the saved file. @param {string} file */
  const saveNoEdit = async (file) => {
    await cdp.eval(`document.getElementById('save-btn').click()`);
    await waitFor(cdp, () => cdp.eval(`/^(Saved|Text of|Save failed)/.test(document.getElementById('status').textContent)`), 'the save');
    const status = /** @type {string} */ (await cdp.eval(`document.getElementById('status').textContent`));
    if (!status.startsWith('Saved')) throw new Error(`save status: ${status.split(' ')[0]}`);
    return readFileSync(file, 'utf8');
  };

  /** DE-11 (--static): non-data requests the page made since the last load. @type {string[]} */
  const requests = [];
  cdp.listeners.push((method, params) => {
    if (method === 'Network.requestWillBeSent' && !params.request.url.startsWith('data:')) requests.push(params.request.url);
  });
  let url;
  if (isStatic) {
    APP = '@static/0';
    const car = argValue('--characterisation');
    url = await registerStatic(resolve(reportArg), placement, staticRoot, car === undefined ? undefined : resolve(car));
  } else {
    res.server = await serve(copies.with, true);
    url = res.server.url;
  }
  let savedWith = '';
  // DE-08: the audit's viewport; DE-09 adds 1366 by 768. Every load-time check runs at each.
  for (const [vw, vh] of [[1280, 900], [1366, 768]]) {
    const at = `${vw}x${vh}`;
    await cdp.send('Emulation.setDeviceMetricsOverride', { width: vw, height: vh, deviceScaleFactor: 1, mobile: false });
    console.log(`NOTE viewport ${vw}x${vh}`);
    await step(`${at} P1 load with --placement: page loads with 0 exceptions`, async () => {
      requests.length = 0;
      await loadPage(cdp, url);
      await sleep(500);
      // DE-11: the static page asks for nothing but itself.
      if (isStatic && (requests.length !== 1 || requests[0] !== url)) return `${requests.length} request(s) besides data: URLs, want only the page`;
      if (isStatic) console.log(`NOTE S1 ${at}: requests other than data: URLs ${requests.length} (the page itself)`);
      return null;
    });
    if (isStatic && argValue('--characterisation') !== undefined) {
      await step(`${at} P11 first screen: a band, a highlight, both legends and the first ◆ in view`, async () => {
        await sleep(300);
        const shots = argValue('--shots');
        if (shots) {
          mkdirSync(resolve(shots), { recursive: true });
          const png = await cdp.send('Page.captureScreenshot', { format: 'png' });
          const file = join(resolve(shots), `first-screen-${at}.png`);
          writeFileSync(file, Buffer.from(png.data, 'base64'));
          console.log(`NOTE P11 ${at}: screenshot ${file}`);
        }
        const r = await cdp.eval(`(() => {
          const W = innerWidth, H = innerHeight;
          // Bands, highlights and the ◆ must lie below the sticky header and the sticky legend strip (not covered).
          const head = Math.max(document.querySelector('.bar').getBoundingClientRect().bottom,
            document.querySelector('.char-legends')?.getBoundingClientRect().bottom ?? 0);
          const inside = (e, below) => { const b = e.getBoundingClientRect();
            return b.width > 0 && b.height > 0 && b.left >= 0 && b.right <= W && b.bottom <= H && b.top >= (below ? head : 0); };
          const all = (sel) => [...document.querySelectorAll(sel)];
          const marks = all('#editor .placement-mark');
          const first = marks.find((m) => / 1 of /.test(m.getAttribute('aria-label') ?? ''));
          const legends = all('.char-legend');
          return { scrollY: Math.round(scrollY), W, H, head: Math.round(head),
            bands: all('#editor .ProseMirror .zone-band').filter((e) => inside(e, true)).length,
            agreed: all('#editor .ProseMirror .zone-band.zone-src-agreed').filter((e) => inside(e, true)).length,
            highlights: all('#editor .ProseMirror .ep-hl').filter((e) => inside(e, true)).length,
            legends: legends.length, legendsIn: legends.filter((e) => inside(e, false)).length,
            mark: !!first && inside(first, true),
            markRect: first ? (({ top, bottom, left, right }) => ({ top: Math.round(top), bottom: Math.round(bottom), left: Math.round(left), right: Math.round(right) }))(first.getBoundingClientRect()) : null,
            selectionEmpty: getSelection()?.isCollapsed ?? true };
        })()`);
        console.log(`NOTE P11 ${at}: scrollY ${r.scrollY}, bands in view ${r.bands} (agreed ${r.agreed}), highlights in view ${r.highlights}, legends in view ${r.legendsIn} of ${r.legends}, first ◆ in view ${r.mark} ${JSON.stringify(r.markRect)}`);
        const out = [];
        if (r.bands < 1) out.push('no zone band wholly in view');
        if (r.highlights < 1) out.push('no epistemic highlight wholly in view');
        if (r.legends !== 2 || r.legendsIn !== 2) out.push(`legends in view ${r.legendsIn} of ${r.legends}`);
        if (!r.mark) out.push('the first ◆ is not in view');
        if (r.scrollY <= 0) out.push('the page did not scroll to the first suggestion');
        return out.length ? out.join('; ') : null;
      });
    }
    await step(`${at} P2 margin marks equal the sidecar's items (${n})`, async () => {
      const got = await cdp.eval(`({ marks: document.querySelectorAll('#editor .placement-mark').length,
        lines: document.querySelectorAll('#editor .placement-suggestion').length,
        // DE-11: one line above the text, the limits text folded word for word behind a closed control.
        limits: !document.getElementById('placement-limits').hidden
          && document.querySelector('#placement-limits .placement-banner-line')?.textContent === ${JSON.stringify(BANNER_LINE)}
          && document.querySelector('#placement-limits details > summary')?.textContent === ${JSON.stringify(BANNER_MORE)}
          && document.querySelector('#placement-limits details')?.open === false
          && document.querySelector('#placement-limits .placement-banner-more')?.textContent === ${JSON.stringify(side.wording.limits)}
          && document.getElementById('placement-limits').textContent === ${JSON.stringify(BANNER_LINE + BANNER_MORE + side.wording.limits)},
        warning: !document.getElementById('doc-warning').hidden })`);
      console.log(`NOTE P2: marks ${got.marks}, underlines ${got.lines}, sidecar items ${n}, limits line shown ${got.limits}`);
      if (got.marks !== n || got.lines !== n) return `marks ${got.marks}, underlines ${got.lines}, sidecar ${n}`;
      return got.limits ? null : 'limits line missing or not the sidecar\'s text';
    });
    await step(`${at} P3 a mark opens the inspector; the action selects and outlines the other block`, async () => {
      const r = await cdp.eval(`(() => {
        const m = document.querySelector('#editor .placement-mark');
        m.scrollIntoView({ block: 'center' });
        const b = m.getBoundingClientRect();
        return { x: b.left + b.width / 2, y: b.top + b.height / 2 };
      })()`);
      await click(cdp, r.x, r.y);
      await sleep(200);
      const panel = await cdp.eval(`(() => {
        const p = document.querySelector('.placement-inspector');
        if (!p) return null;
        const t = p.textContent;
        p.querySelector('button').click();
        return { label: t.startsWith('machine suggestion'), forbidden: /misplaced|error|should/i.test(t) };
      })()`);
      if (!panel) return 'no inspector panel after clicking a mark';
      await sleep(300);
      const sel = await cdp.eval(`(async () => {
        const { demoState } = await import('${APP}');
        const kids = [...document.querySelectorAll('#editor .ProseMirror > *')];
        const out = document.querySelectorAll('#editor .placement-other');
        return { outlined: out.length, outlinedAt: kids.indexOf(out[0]), selected: demoState.editor.view.state.selection.$from.index(0) };
      })()`);
      console.log(`NOTE P3: label ${panel.label}, forbidden words ${panel.forbidden}, outlined ${sel.outlined}, selected block = outlined block ${sel.selected === sel.outlinedAt}`);
      if (!panel.label || panel.forbidden) return 'inspector wording';
      return sel.outlined === 1 && sel.selected === sel.outlinedAt ? null : 'selection or outline';
    });
    // DE-08: the list, the distance texts, the scroll after the action and the limits text in view.
    await step(`${at} P6 list entries equal the sidecar's items (${n}); move controls and legend not shown`, async () => {
      const got = await cdp.eval(`(() => {
        const entries = [...document.querySelectorAll('.placement-list .placement-entry')];
        const shown = (el) => !!el && el.getClientRects().length > 0;
        const limits = ${JSON.stringify(side.wording.limits)};
        // The page's own wording: everything shown outside the editor (the report's text is not the page's).
        const copy = document.body.cloneNode(true);
        copy.querySelector('#editor')?.remove();
        for (const el of copy.querySelectorAll('[hidden], script, style')) el.remove();
        const own = copy.textContent.split(limits).join('');
        const kinds = { adjacent: 0, apart: 0, heading: 0, none: 0 };
        for (const e of entries) {
          const d = e.querySelector('.entry-distance')?.textContent ?? '';
          if (d.startsWith('the paragraph directly')) kinds.adjacent += 1;
          else if (d.startsWith('in another section')) kinds.heading += 1;
          else if (/^\\d+ blocks? between/.test(d)) kinds.apart += 1;
          else kinds.none += 1;
        }
        return { entries: entries.length,
          numbered: entries.every((e, k) => e.querySelector('.entry-label').textContent === 'machine suggestion ' + (k + 1) + ' of ' + entries.length),
          words: entries.every((e) => e.querySelector('.entry-words').textContent.replace(/…$/, '').split(/\\s+/).filter(Boolean).length <= 8),
          kinds,
          controls: ['overlay-btn', 'granularity-select', 'overlay-select', 'legend-panel'].filter((id) => shown(document.getElementById(id))),
          status: /provisional|overlay/i.test(document.getElementById('status').textContent),
          neighbour: /neighbour/i.test(own), forbidden: /misplaced|error|should/i.test(own) };
      })()`);
      console.log(`NOTE P6: entries ${got.entries}, sidecar items ${n}, numbered ${got.numbered}, at most 8 words ${got.words}, `
        + `adjacent ${got.kinds.adjacent}, apart ${got.kinds.apart}, across a heading ${got.kinds.heading}, no distance ${got.kinds.none}, `
        + `move controls shown ${got.controls.length}, provisional status ${got.status}, "neighbour" in own wording ${got.neighbour}`);
      if (got.entries !== n || !got.numbered || !got.words) return 'list entries';
      if (got.controls.length || got.status) return `shown: ${got.controls.join(', ')}${got.status ? ' status' : ''}`;
      return got.neighbour || got.forbidden ? 'page wording' : null;
    });
    await step(`${at} P7 every entry puts a collapsed cursor at its sentence's start; after the action the outline's top is below the header and in view (${n})`, async () => {
      let bad = 0;
      for (let k = 0; k < n; k += 1) {
        const chose = await cdp.eval(`(async () => {
          const { demoState } = await import('${APP}');
          document.querySelectorAll('.placement-list .placement-entry')[${k}].click();
          await new Promise((r) => setTimeout(r, 150));
          const v = demoState.editor.view;
          // DE-10: a collapsed cursor at the start of the chosen sentence's underline, never a range.
          const { empty, head } = v.state.selection;
          const label = document.querySelector('.placement-inspector .placement-label')?.textContent;
          const starts = [...document.querySelectorAll('#editor .placement-suggestion')].some((e) => v.posAtDOM(e, 0) === head);
          return { selected: empty && starts, label };
        })()`);
        await cdp.eval(`document.querySelector('.placement-inspector button.placement-show').click()`);
        await sleep(250);
        const m = await cdp.eval(`(() => {
          const o = document.querySelector('#editor .placement-other');
          const head = document.querySelector('header.bar').getBoundingClientRect().bottom;
          if (!o) return null;
          const r = o.getBoundingClientRect();
          const room = window.innerHeight - head;
          return { top: r.top, bottom: r.bottom, head, vh: window.innerHeight, fits: r.height <= room,
            label: document.querySelector('.placement-inspector .placement-label')?.textContent };
        })()`);
        const want = `machine suggestion ${k + 1} of ${n}`;
        const ok = m && chose.selected && chose.label === want && m.label === want && m.top >= m.head && m.top < m.vh
          && (!m.fits || m.bottom <= m.vh);
        if (!ok) bad += 1;
        console.log(`NOTE P7 ${k + 1}: collapsed cursor at the sentence ${chose.selected}, inspector before/after ${chose.label === want}/${m?.label === want}, `
          + `outline top ${m ? Math.round(m.top) : '-'} (header bottom ${m ? Math.round(m.head) : '-'}, viewport ${m?.vh}), fits ${m?.fits}, whole in view ${m ? m.bottom <= m.vh : '-'}`);
      }
      return bad ? `${bad} of ${n} entries failed` : null;
    });
    await step(`${at} P8 the limits text is in view after scrolling to the last item`, async () => {
      const got = await cdp.eval(`(async () => {
        const entries = document.querySelectorAll('.placement-list .placement-entry');
        entries[entries.length - 1].click();
        await new Promise((r) => setTimeout(r, 200));
        const el = document.querySelector('.placement-side-limits');
        const r = el.getBoundingClientRect();
        return { scrollY: Math.round(window.scrollY), top: r.top, bottom: r.bottom, vh: window.innerHeight,
          text: el.textContent === ${JSON.stringify(side.wording.limits)} };
      })()`);
      const inView = got.top >= 0 && got.top < got.vh && got.bottom > 0;
      console.log(`NOTE P8: window scrolled ${got.scrollY}px, limits text top ${Math.round(got.top)} bottom ${Math.round(got.bottom)} of ${got.vh}, sidecar's text ${got.text}`);
      return inView && got.text && got.scrollY > 0 ? null : 'limits text not in view';
    });
    if (isStatic) await step(`${at} S2 no Save control; previous and next step through all ${n} suggestions`, async () => {
      const got = await cdp.eval(`(async () => {
        const label = () => document.querySelector('.placement-inspector .placement-label')?.textContent;
        const tick = () => new Promise((r) => setTimeout(r, 120));
        document.querySelectorAll('.placement-list .placement-entry')[0].click(); await tick();
        const seen = [label()];
        for (let k = 1; k < ${n}; k += 1) { document.querySelector('.placement-next').click(); await tick(); seen.push(label()); }
        const back = [];
        for (let k = ${n} - 2; k >= 0; k -= 1) { document.querySelector('.placement-prev').click(); await tick(); back.push(label()); }
        return { save: !!document.getElementById('save-btn') || [...document.querySelectorAll('button')].some((b) => /^Save/.test(b.textContent)), seen, back };
      })()`);
      const want = Array.from({ length: n }, (_, k) => `machine suggestion ${k + 1} of ${n}`);
      const fwd = got.seen.filter((l, k) => l === want[k]).length;
      const bwd = got.back.filter((l, k) => l === want[n - 2 - k]).length;
      console.log(`NOTE S2 ${at}: Save control present ${got.save}, next shows ${fwd} of ${n}, previous shows ${bwd} of ${n - 1}`);
      return !got.save && fwd === n && bwd === n - 1 ? null : 'Save present or previous/next';
    });
    await step(`${at} P9 side panel in view for every entry (${n}): action button not covered and in the viewport without panel scroll (also at window scroll 0), current entry in view, limits whole or openable word for word and never over the inspector, at most one scroll area besides the document, mark labels use list numbers`, async () => {
      await loadPage(cdp, url);
      await sleep(500);
      const limitsText = JSON.stringify(side.wording.limits);
      // Page-side helpers shared by the probes below.
      const lib = `
        const aside = document.querySelector('aside.legend');
        const head = () => document.querySelector('header.bar').getBoundingClientRect().bottom;
        // Not covered: the element at the centre of el is el or inside it.
        const hit = (el) => { if (!el) return false; const r = el.getBoundingClientRect();
          const top = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
          return !!top && (top === el || el.contains(top)); };
        // The action button: wholly inside the viewport and the panel, below the header, and not covered.
        const buttonOk = () => { const btn = document.querySelector('.placement-inspector button.placement-show');
          if (!btn) return false; const b = btn.getBoundingClientRect(), a = aside.getBoundingClientRect();
          return b.height > 0 && b.top >= Math.max(a.top, head()) && b.bottom <= Math.min(a.bottom, window.innerHeight) && hit(btn); };
        // Scroll areas besides the document: shown, visible elements whose overflow lets a user scroll them.
        const areas = () => [...document.querySelectorAll('body *')].filter((el) => {
          if (el.getClientRects().length === 0) return false;
          const st = getComputedStyle(el);
          return st.visibility === 'visible' && /(auto|scroll)/.test(st.overflowY + ' ' + st.overflowX);
        }).map((e) => String(e.className || e.tagName));
        const panelScrolled = () => [...aside.querySelectorAll('*'), aside]
          .filter((el) => !el.matches('.placement-list, .placement-side-limits') && el.scrollTop > 0).length;
      `;
      const probe = `(() => { ${lib}
        const list = document.querySelector('.placement-list');
        const l = list.getBoundingClientRect();
        const c = document.querySelector('.placement-entry[aria-current="true"]')?.getBoundingClientRect();
        const names = areas();
        return {
          button: buttonOk(), asideScroll: aside.scrollTop, scrolled: panelScrolled(),
          current: !!c && c.top >= l.top - 0.5 && c.bottom <= l.bottom + 0.5,
          listInView: l.top >= head() && l.bottom <= window.innerHeight,
          areas: names.length, areaNames: names.join(','), onlyList: names.length === 1 && names[0] === 'placement-list',
          label: document.querySelector('.placement-inspector .placement-label')?.textContent ?? null,
          scrollY: Math.round(window.scrollY),
        };
      })()`;
      let bad = 0;
      /** @param {string} how @param {number} k */
      const check = async (how, k) => {
        await sleep(250);
        const g = await cdp.eval(probe);
        const want = `machine suggestion ${k + 1} of ${n}`;
        const ok = g.button && g.asideScroll === 0 && g.scrolled === 0 && g.current && g.listInView && g.areas <= 1 && g.onlyList && g.label === want;
        if (!ok) bad += 1;
        console.log(`NOTE P9 ${at} ${how} ${k + 1}: window scroll ${g.scrollY}, button in view and not covered ${g.button}, panel scrolled ${g.asideScroll}/${g.scrolled}, `
          + `current entry in view ${g.current}, list in view ${g.listInView}, scroll areas ${g.areas} (${g.areaNames}), label ${g.label === want}`);
      };
      /** K2: the same item at window scroll 0 (and on the way there): the button stays inside the viewport. @param {number} k */
      const atTop = async (k) => {
        const g = await cdp.eval(`(async () => { ${lib}
          const wait = () => new Promise((r) => setTimeout(r, 60));
          const from = window.scrollY;
          let sweep = 0, sweepOk = 0;
          for (const y of [from * 0.75, from * 0.5, from * 0.25, 240, 160, 120, 80, 40, 20]) {
            window.scrollTo(0, y); await wait(); sweep += 1; if (buttonOk() && panelScrolled() === 0 && aside.scrollTop === 0) sweepOk += 1;
          }
          window.scrollTo(0, 0); await wait(); await wait();
          const a = aside.getBoundingClientRect();
          return { scrollY: window.scrollY, button: buttonOk(), scrolled: panelScrolled() + aside.scrollTop, sweep, sweepOk,
            panelTop: Math.round(a.top), panelBottom: Math.round(a.bottom), vh: window.innerHeight,
            label: document.querySelector('.placement-inspector .placement-label')?.textContent ?? null };
        })()`);
        const want = `machine suggestion ${k + 1} of ${n}`;
        const ok = g.scrollY === 0 && g.button && g.scrolled === 0 && g.sweepOk === g.sweep && g.label === want && g.panelBottom <= g.vh;
        if (!ok) bad += 1;
        console.log(`NOTE P9 ${at} scroll 0 with item ${k + 1} selected: window scroll ${g.scrollY}, button in view and not covered ${g.button}, `
          + `panel top ${g.panelTop} bottom ${g.panelBottom} of ${g.vh}, panel scrolled ${g.scrolled}, on the way ${g.sweepOk} of ${g.sweep} positions, label ${g.label === want}`);
      };
      /**
       * The limits text: whole as shown, or a control that opens it; open, it is word for word, stays off the
       * inspector (first line and action button not covered), is the one scroll area, keeps the controls it
       * covers out of Tab's reach, and Escape shuts it. @param {string} where
       */
      const limitsCheck = async (where) => {
        const shut = await cdp.eval(`(() => { ${lib}
          const el = document.querySelector('.placement-side-limits');
          const t = document.querySelector('.placement-limits-toggle');
          const st = getComputedStyle(el);
          const lines = el.clientHeight / parseFloat(st.lineHeight);
          return { whole: el.scrollHeight <= el.clientHeight + 1, toggle: !!t && t.getClientRects().length > 0 && hit(t),
            expanded: t?.getAttribute('aria-expanded'), controls: t?.getAttribute('aria-controls') === el.id,
            lines: Math.round(lines * 100) / 100, padding: st.paddingTop + '/' + st.paddingBottom, button: buttonOk(), areas: areas().join(',') };
        })()`);
        // F1: the clamped line is exactly its two lines high, with no padding for a third to show through.
        const clampOk = shut.whole || (Math.abs(shut.lines - 2) < 0.05 && shut.padding === '0px/0px');
        if (!shut.whole && shut.toggle) {
          await cdp.eval(`document.querySelector('.placement-limits-toggle').focus(); document.querySelector('.placement-limits-toggle').click()`);
          await sleep(150);
        }
        const open = await cdp.eval(`(() => { ${lib}
          const el = document.querySelector('.placement-side-limits');
          const t = document.querySelector('.placement-limits-toggle');
          const layer = document.querySelector('.placement-limits-inner').getBoundingClientRect();
          const upper = document.querySelector('.placement-upper').getBoundingClientRect();
          const box = document.querySelector('.placement-box').getBoundingClientRect();
          const first = document.querySelector('.placement-inspector .placement-label');
          const a = aside.getBoundingClientRect();
          const names = areas();
          return { isOpen: el.classList.contains('open'), expanded: t.getAttribute('aria-expanded'),
            whole: el.scrollHeight <= el.clientHeight + 1, scrolls: el.scrollHeight > el.clientHeight + 1 && /(auto|scroll)/.test(getComputedStyle(el).overflowY),
            inPanel: layer.top >= Math.max(a.top, head()) - 0.5 && layer.bottom <= Math.min(a.bottom, window.innerHeight) + 0.5,
            inArea: layer.top >= upper.top - 0.5 && layer.bottom <= upper.bottom + 0.5 && layer.bottom <= box.top + 0.5,
            layerHeight: Math.round(layer.height),
            same: el.innerText.replace(/\\s+/g, ' ').trim() === ${JSON.stringify(side.wording.limits.replace(/\s+/g, ' ').trim())} && el.textContent === ${limitsText},
            firstLine: hit(first), button: buttonOk(), toggle: hit(t),
            covered: [...document.querySelectorAll('.placement-nav button, .placement-list button')]
              .filter((b) => !b.closest('[inert]') || getComputedStyle(b).visibility !== 'hidden').length,
            areas: names.join(','), oneArea: names.length === 0 || (names.length === 1 && names[0].split(' ').includes('placement-side-limits')) };
        })()`);
        // Tab from the control: focus never lands on a covered control (previous/next or a list entry).
        let tabbed = 'not open';
        if (open.isOpen) {
          const seen = [];
          for (let i = 0; i < 3; i += 1) {
            await press(cdp, 'Tab');
            await sleep(60);
            seen.push(await cdp.eval(`(() => { const e = document.activeElement; return e?.closest('.placement-nav, .placement-list') ? 'COVERED' : (e?.className || e?.tagName || 'none'); })()`));
          }
          tabbed = seen.join(' > ');
          await press(cdp, 'Escape');
          await sleep(150);
        }
        const after = await cdp.eval(`(() => { ${lib}
          const el = document.querySelector('.placement-side-limits');
          const t = document.querySelector('.placement-limits-toggle');
          const names = areas();
          return { isOpen: el.classList.contains('open') || document.querySelector('.placement-upper').classList.contains('open'),
            expanded: t.getAttribute('aria-expanded'), inert: document.querySelectorAll('.placement-mount [inert]').length,
            button: buttonOk(), onlyList: names.length === 1 && names[0] === 'placement-list', areas: names.join(',') };
        })()`);
        console.log(`NOTE P9 ${at} limits ${where}, shut: whole ${shut.whole}, control ${shut.toggle} (aria-expanded ${shut.expanded}, aria-controls ${shut.controls}), `
          + `lines shown ${shut.lines}, padding ${shut.padding}, button in view and not covered ${shut.button}, scroll areas (${shut.areas})`);
        console.log(`NOTE P9 ${at} limits ${where}, open: ${open.isOpen} (aria-expanded ${open.expanded}), whole ${open.whole}, scrolls inside itself ${open.scrolls}, `
          + `layer ${open.layerHeight}px inside the panel ${open.inPanel} and inside the list's area ${open.inArea}, word for word ${open.same}, `
          + `inspector's first line not covered ${open.firstLine}, button in view and not covered ${open.button}, covered controls reachable ${open.covered}, `
          + `scroll areas (${open.areas}), Tab from the control: ${tabbed}`);
        console.log(`NOTE P9 ${at} limits ${where}, after Escape: open ${after.isOpen} (aria-expanded ${after.expanded}), inert left ${after.inert}, `
          + `button in view and not covered ${after.button}, scroll areas (${after.areas})`);
        const shutOk = clampOk && shut.button && shut.controls && shut.expanded === 'false' && shut.areas === 'placement-list';
        const openOk = shut.whole || (shut.toggle && open.isOpen && open.expanded === 'true' && (open.whole || open.scrolls) && open.inPanel && open.inArea
          && open.firstLine && open.button && open.toggle && open.covered === 0 && open.oneArea && !tabbed.includes('COVERED'));
        const afterOk = !after.isOpen && after.expanded === 'false' && after.inert === 0 && after.button && after.onlyList;
        if (!shutOk || !openOk || !open.same || !afterOk) bad += 1;
      };
      for (let k = 0; k < n; k += 1) {
        await cdp.eval(`document.querySelectorAll('.placement-list .placement-entry')[${k}].click()`);
        await check('choice', k);
        if (k === 0 || k === n - 1) await limitsCheck(`with item ${k + 1} selected`);
        await atTop(k);
        if (k === 0 || k === n - 1) await limitsCheck(`at window scroll 0 with item ${k + 1} selected`);
      }
      for (let k = n - 2; k >= 0; k -= 1) { await cdp.eval(`document.querySelector('.placement-prev').click()`); await check('previous', k); }
      for (let k = 1; k < n; k += 1) { await cdp.eval(`document.querySelector('.placement-next').click()`); await check('next', k); }
      // K3: a list scrolled by hand stays where it is on cursor moves and keystrokes in the document. The
      // typed letter is taken out again and nothing is saved here; P4 loads the page anew.
      const hand = await cdp.eval(`(async () => {
        const { demoState } = await import('${APP}');
        const list = document.querySelector('.placement-list');
        const room = list.scrollHeight - list.clientHeight;
        const to = list.scrollTop > room / 2 ? 0 : room;
        list.scrollTop = to;
        demoState.editor.view.focus();
        return { room, to: list.scrollTop, md: demoState.editor.getMarkdown() };
      })()`);
      for (let i = 0; i < 3; i += 1) {
        for (const kind of ['rawKeyDown', 'keyUp']) await cdp.send('Input.dispatchKeyEvent', { type: kind, key: 'ArrowRight', code: 'ArrowRight', windowsVirtualKeyCode: 39, nativeVirtualKeyCode: 39 });
      }
      await type(cdp, 'x');
      await sleep(100);
      const typed = (await markdown(cdp)) !== hand.md;
      const mid = await cdp.eval(`document.querySelector('.placement-list').scrollTop`);
      await press(cdp, 'Backspace');
      await sleep(150);
      const stayed = await cdp.eval(`document.querySelector('.placement-list').scrollTop`);
      const restored = (await markdown(cdp)) === hand.md;
      console.log(`NOTE P9 ${at} list scrolled by hand (room ${hand.room}px): at ${hand.to} before, ${mid} after 3 cursor moves and a typed letter (text changed ${typed}), `
        + `${stayed} after taking it out again (text as before ${restored})`);
      if (hand.room <= 0) console.log(`NOTE P9 ${at} FAILED: the list has no scroll room, so the hand-scroll check shows nothing`);
      if (!typed || !restored || hand.room <= 0 || mid !== hand.to || stayed !== hand.to) bad += 1;
      // M: at maximum window scroll the panel does not creep up under the header, however often its top is read:
      // scroll events, cursor moves, a typed letter and its removal (nothing saved).
      const end = `(() => { ${lib}
        const a = aside.getBoundingClientRect();
        return { top: Math.round(a.top * 10) / 10, bottom: Math.round(a.bottom * 10) / 10, head: Math.round(head() * 10) / 10, vh: window.innerHeight,
          atEnd: Math.abs(window.scrollY + window.innerHeight - document.documentElement.scrollHeight) <= 1,
          v: aside.style.getPropertyValue('--placement-side-top'), sticky: getComputedStyle(aside).top,
          limits: hit(document.querySelector('.placement-side-limits')), toggle: hit(document.querySelector('.placement-limits-toggle')), button: buttonOk() };
      })()`;
      await cdp.eval(`(async () => { document.querySelectorAll('.placement-list .placement-entry')[${n - 1}].click();
        await new Promise((r) => setTimeout(r, 200));
        window.scrollTo(0, document.documentElement.scrollHeight); await new Promise((r) => setTimeout(r, 200)); })()`);
      const e0 = await cdp.eval(end);
      for (let i = 0; i < 20; i += 1) {
        await cdp.eval(`window.dispatchEvent(new Event('scroll')); window.scrollBy(0, -1); window.scrollBy(0, 5)`);
        // Left, right, left, ...: the cursor stays in the chosen sentence, so its inspector stays open.
        const [key, vk] = i % 2 === 0 ? ['ArrowLeft', 37] : ['ArrowRight', 39];
        for (const kind of ['rawKeyDown', 'keyUp']) await cdp.send('Input.dispatchKeyEvent', { type: kind, key, code: key, windowsVirtualKeyCode: vk, nativeVirtualKeyCode: vk });
        if (i === 5 || i === 15) { await type(cdp, 'x'); await press(cdp, 'Backspace'); }
        await sleep(40);
      }
      await cdp.eval(`(async () => { window.scrollTo(0, document.documentElement.scrollHeight); await new Promise((r) => setTimeout(r, 200)); })()`);
      const e1 = await cdp.eval(end);
      const back = (await markdown(cdp)) === hand.md;
      console.log(`NOTE P9 ${at} at maximum window scroll (${e0.atEnd}/${e1.atEnd}): panel top ${e0.top} then ${e1.top} after 20 rounds of scroll events, cursor moves and keystrokes `
        + `(header bottom ${e1.head}, sticky top ${e1.sticky}, variable ${e0.v} then ${e1.v}), panel bottom ${e1.bottom} of ${e1.vh}, `
        + `limits line not covered ${e1.limits}, control not covered ${e1.toggle}, button in view and not covered ${e1.button}, text as before ${back}`);
      if (!e0.atEnd || !e1.atEnd || e1.top !== e0.top || e1.v !== e0.v || e1.top < e1.head || e1.bottom > e1.vh || !e1.limits || !e1.toggle || !e1.button || !back
        || !e0.limits || !e0.button) bad += 1;
      // The marks' labels use the list's numbers.
      const marks = await cdp.eval(`(() => {
        const entries = [...document.querySelectorAll('.placement-list .placement-entry')].map((e) => e.querySelector('.entry-label').textContent);
        const v = [...document.querySelectorAll('#editor .placement-suggestion')];
        // The list's order is the document order of the underlines; the mark of item i labels it like the entry of its underline.
        const order = [];
        for (const e of v) { const i = e.dataset.placement; if (!order.includes(i)) order.push(i); }
        let same = 0;
        order.forEach((i, k) => { const m = document.querySelector('#editor .placement-mark[data-placement="' + i + '"]'); if (m && m.getAttribute('aria-label') === entries[k]) same += 1; });
        return { same, total: entries.length };
      })()`);
      console.log(`NOTE P9 ${at} mark labels equal the list's: ${marks.same} of ${marks.total}`);
      if (marks.same !== n) bad += 1;
      return bad ? `${bad} check(s) failed` : null;
    });
    await step(`${at} P10 a choice never puts the text at risk, for every item (${n}): the selection is empty, one typed key leaves the sentence, Ctrl+Z gives the loaded text back, the current entry is wholly in the list at window scroll 0 and after a resize, a click on a dotted sentence shuts the opened limits text`, async () => {
      await loadPage(cdp, url);
      await sleep(500);
      const loaded = await markdown(cdp);
      const other = vw === 1280 ? [1366, 768] : [1280, 900];
      const size = async (w, h) => { await cdp.send('Emulation.setDeviceMetricsOverride', { width: w, height: h, deviceScaleFactor: 1, mobile: false }); await sleep(300); };
      const inList = `(() => { const l = document.querySelector('.placement-list').getBoundingClientRect();
        const c = document.querySelector('.placement-entry[aria-current="true"]')?.getBoundingClientRect();
        return !!c && c.top >= l.top - 0.5 && c.bottom <= l.bottom + 0.5; })()`;
      const counts = { empty: 0, kept: 0, undone: 0, top: 0, resized: 0, shut: 0, redo: 'not run' };
      for (let k = 0; k < n; k += 1) {
        // A choice; the page keeps the chosen sentence's text (never printed) to look for after a key.
        const chose = await cdp.eval(`(async () => {
          const { demoState } = await import('${APP}');
          document.querySelectorAll('.placement-list .placement-entry')[${k}].click();
          await new Promise((r) => setTimeout(r, 150));
          const v = demoState.editor.view;
          const e = [...document.querySelectorAll('#editor .placement-suggestion')].find((x) => v.posAtDOM(x, 0) === v.state.selection.head);
          const index = e?.dataset.placement;
          window.__de10 = [...document.querySelectorAll('#editor .placement-suggestion[data-placement="' + index + '"]')].map((x) => x.textContent).join('');
          return { empty: v.state.selection.empty && window.getSelection().isCollapsed, has: window.__de10.length > 0,
            label: document.querySelector('.placement-inspector .placement-label')?.textContent };
        })()`);
        const want = `machine suggestion ${k + 1} of ${n}`;
        if (chose.empty && chose.has && chose.label === want) counts.empty += 1;
        await press(cdp, 'q');
        await sleep(100);
        const kept = await cdp.eval(`(async () => { const { demoState } = await import('${APP}');
          return demoState.editor.view.state.doc.textContent.includes(window.__de10); })()`);
        const typed = (await markdown(cdp)) !== loaded;
        if (kept && typed) counts.kept += 1;
        if (k === 0) {
          await press(cdp, 'z', CTRL);
          await sleep(100);
          const back = (await markdown(cdp)) === loaded;
          await press(cdp, 'z', CTRL | SHIFT);
          await sleep(100);
          const again = (await markdown(cdp)) !== loaded;
          counts.redo = `${back && again}`;
        }
        await press(cdp, 'z', CTRL);
        await sleep(150);
        if ((await markdown(cdp)) === loaded) counts.undone += 1;
        // Window scroll 0 with the item chosen, then a resize to the other viewport and back.
        await cdp.eval(`(async () => { window.scrollTo(0, 0); await new Promise((r) => setTimeout(r, 200)); })()`);
        const top = await cdp.eval(inList);
        await size(other[0], other[1]);
        const there = await cdp.eval(inList);
        await size(vw, vh);
        const home = await cdp.eval(inList);
        if (top) counts.top += 1;
        if (there && home) counts.resized += 1;
        // The limits text opened, then a real click on the chosen item's dotted sentence.
        const spot = await cdp.eval(`(async () => {
          const t = document.querySelector('.placement-limits-toggle');
          if (!document.querySelector('.placement-upper').classList.contains('open')) t.click();
          const { demoState } = await import('${APP}');
          const v = demoState.editor.view;
          const e = [...document.querySelectorAll('#editor .placement-suggestion')].find((x) => v.posAtDOM(x, 0) === v.state.selection.head);
          if (!e) return null;
          e.scrollIntoView({ block: 'center' });
          await new Promise((r) => setTimeout(r, 150));
          const r = e.getClientRects()[0];
          return { x: r.left + Math.min(r.width / 2, 20), y: r.top + r.height / 2, open: document.querySelector('.placement-upper').classList.contains('open') };
        })()`);
        if (spot?.open) {
          await sleep(600); // never a double-click with the last click
          await click(cdp, spot.x, spot.y);
          await sleep(150);
          if (!(await cdp.eval(`document.querySelector('.placement-upper').classList.contains('open')`))) counts.shut += 1;
        }
      }
      const same = (await markdown(cdp)) === loaded;
      console.log(`NOTE P10 ${at}: selection empty after a choice ${counts.empty} of ${n}, sentence present after one typed key ${counts.kept} of ${n}, `
        + `Ctrl+Z gives the loaded text back ${counts.undone} of ${n}, Ctrl+Shift+Z redoes (item 1) ${counts.redo}, current entry wholly in the list at window scroll 0 ${counts.top} of ${n}, `
        + `after a resize to ${other[0]}x${other[1]} and back ${counts.resized} of ${n}, dotted-sentence click shuts the limits text ${counts.shut} of ${n}, text as loaded at the end ${same}`);
      const ok = [counts.empty, counts.kept, counts.undone, counts.top, counts.resized, counts.shut].every((c) => c === n) && counts.redo === 'true' && same;
      return ok ? null : 'P10 counts';
    });
  }
  if (isStatic) {
    console.log(`${passed} passed, ${failed} failed`);
    return failed === 0 ? 0 : 1;
  }
  await step('P4 no-edit save with --placement', async () => {
    await loadPage(cdp, res.server.url);
    savedWith = await saveNoEdit(copies.with);
    return null;
  });
  await res.server.close();
  res.server = await serve(copies.without, false);
  await step('P5 no-edit save without --placement equals the save with it', async () => {
    await loadPage(cdp, res.server.url);
    const marks = await cdp.eval(`document.querySelectorAll('#editor .placement-mark').length`);
    if (marks !== 0) return `${marks} marks without --placement`;
    const savedWithout = await saveNoEdit(copies.without);
    console.log(`NOTE P5: saves equal ${savedWith === savedWithout}; the save equals the file as built ${savedWithout === built}; bytes ${Buffer.byteLength(savedWith)} / ${Buffer.byteLength(savedWithout)}`);
    return savedWith === savedWithout ? null : 'the two saves differ';
  });
  console.log(`${passed} passed, ${failed} failed`);
  return failed === 0 ? 0 : 1;
}

/**
 * DE-11: build the static page and register it as page demo-placement-r313 in a temp copy of a
 * review-server root (pid and lock files not copied; an empty root when none is given), served by a
 * throwaway `python3 -m service.review_server serve` on 127.0.0.1. Returns the page's URL.
 * @param {string} report @param {string} placement @param {string} root @param {string} [characterisation]
 */
async function registerStatic(report, placement, root, characterisation) {
  const copy = join(/** @type {string} */ (res.samples), 'review-root');
  if (root) cpSync(resolve(root), copy, { recursive: true, filter: (src) => !/\.review_server\.(pid|lock)$/.test(src) });
  else mkdirSync(copy);
  mkdirSync(join(copy, 'pages'), { recursive: true });
  writeFileSync(join(copy, 'pages', 'demo-placement-r313.html'), await buildStaticPage({ report, placement, characterisation }));
  const pagesFile = join(copy, 'pages.json');
  const pages = existsSync(pagesFile) ? JSON.parse(readFileSync(pagesFile, 'utf8')) : {};
  pages['demo-placement-r313'] = 'Machine suggestions in the margin (thin demo)';
  writeFileSync(pagesFile, JSON.stringify(pages, null, 2) + '\n');
  const proc = spawn('python3', ['-m', 'service.review_server', 'serve', '--root', copy, '--host', '127.0.0.1', '--port', '0'],
    { cwd: REPO_DIR, stdio: ['ignore', 'pipe', 'pipe'] });
  res.server = { close: async () => { proc.kill('SIGTERM'); await new Promise((r) => { if (proc.exitCode !== null) r(null); else proc.once('exit', r); }); } };
  const base = await new Promise((ok, fail) => {
    let out = '';
    proc.stdout.on('data', (d) => { out += d; const m = /on (http:\/\/127\.0\.0\.1:\d+\/)/.exec(out); if (m) ok(m[1]); });
    proc.once('exit', (c) => fail(new Error(`review server exited ${c}`)));
  });
  console.log(`NOTE review server (throwaway, temp root copy) at ${base}`);
  return `${base}p/demo-placement-r313`;
}

async function main() {
  const bin = findChrome();
  if (!bin) {
    console.log('SKIPPED: no Chromium found');
    return 2;
  }
  const reportArg = argValue('--report');
  const placementArg = argValue('--placement');
  if (reportArg !== undefined || placementArg !== undefined) {
    if (reportArg === undefined || placementArg === undefined) {
      console.log('usage: npm run smoke:browser -- --report <file.md> --placement <placement.json>');
      return 2;
    }
    // DE-11: `--static [ROOT]` runs the checks on the static page registered in a copy of ROOT.
    const k = process.argv.indexOf('--static');
    const root = k < 0 ? undefined : (process.argv[k + 1] && !process.argv[k + 1].startsWith('--') ? process.argv[k + 1] : '');
    return placementRun(bin, reportArg, placementArg, root);
  }
  res.samples = mkdtempSync(join(tmpdir(), 'smoke-samples-'));
  cpSync(DEFAULT_DIR, res.samples, { recursive: true });
  const corrections = join(res.samples, '.corrections');
  res.server = await startServer({ dir: res.samples, port: 0, correctionsDir: corrections,
    sectionCorrectionsDir: join(res.samples, '.section-corrections') });
  const pageUrl = res.server.url;

  const { cdp, errors } = await connect(bin);

  let passed = 0;
  let failed = 0;
  let skipped = 0;
  // app.js probes optional per-sample files and treats 404 as "none" (load()); Chromium logs
  // each such 404 as a network error. Those are allowed (and listed in step 1); anything else
  // logged during a step fails that step.
  const optional = /Failed to load resource: .*404.* http:\/\/127\.0\.0\.1:\d+\/api\/(sections|moves|support|register|placement)\//;
  // AP-11/AP-12: steps 14 and 15's refused autosave (409 on the sample) is logged by Chromium too; expected there.
  const refused409 = /Failed to load resource: .*409.* http:\/\/127\.0\.0\.1:\d+\/api\/sample\//;
  // BH-08: steps 18f, 18h and 19f insert a figure naming an image that does not exist; Chromium logs its 404.
  const figure404 = /Failed to load resource: .*404.* http:\/\/127\.0\.0\.1:\d+\/figures\/synthetic\.png/;
  /**
   * @param {string} name
   * @param {() => Promise<string | null | { skip: string }>} body  null = pass, string = observed, {skip} = skipped
   */
  const step = async (name, body) => {
    errors.length = 0;
    /** @type {string | null | { skip: string }} */
    let problem;
    try { problem = await body(); } catch (err) { problem = `error: ${err instanceof Error ? err.message : String(err)}`; }
    await sleep(50);
    const real = errors.filter((e) => !optional.test(e) && !((name.startsWith('14 ') || name.startsWith('15 ')) && refused409.test(e)) && !((name.startsWith('18f ') || name.startsWith('18h ') || name.startsWith('19f ')) && figure404.test(e)));
    if (real.length && (problem === null || typeof problem === 'object')) problem = `console/exception during step: ${real.join(' | ')}`;
    if (problem === null) { passed += 1; console.log(`PASS ${name}`); }
    else if (typeof problem === 'object') { skipped += 1; console.log(`SKIP ${name} — ${problem.skip}`); }
    else { failed += 1; console.log(`FAIL ${name} — observed: ${problem}`); }
  };
  // ED-05: autosave off for the editing steps (they must not change the samples); step 13 turns it on.
  const url = `${pageUrl}?autosave=0`;
  const fresh = async () => { await loadPage(cdp, url); return markdown(cdp); };

  await step('1 load: sample loads with no console error', async () => {
    const md = await fresh();
    await sleep(300);
    const probes = errors.filter((e) => optional.test(e));
    const real = errors.filter((e) => !optional.test(e));
    if (probes.length) console.log(`NOTE step 1: expected 404 probes logged by Chromium: ${probes.map((e) => e.replace(/^.* (http\S+)\s*$/, '$1')).join(', ')}`);
    if (real.length) return real.join(' | ');
    return md.startsWith('# Synthetic sample 1') ? null : `markdown starts ${quote(md.slice(0, 40))}`;
  });

  await step('2a Ctrl+B on a selected word gives **word**', async () => {
    const base = await fresh();
    const sel = await selectWord(cdp, 'weekly');
    if (sel !== 'weekly') return `selection ${quote(sel)}`;
    await press(cdp, 'b', CTRL);
    const md = await markdown(cdp);
    return md.includes('short **weekly** report') ? null : diffLine(base, md);
  });

  await step('2b Ctrl+I on a selected word gives em with the document marker (*word*)', async () => {
    const base = await fresh();
    const sel = await selectWord(cdp, 'weekly');
    if (sel !== 'weekly') return `selection ${quote(sel)}`;
    await press(cdp, 'i', CTRL);
    const md = await markdown(cdp);
    return md.includes('short *weekly* report') ? null : diffLine(base, md);
  });

  await step('3 Ctrl+K opens #link-dialog; href + Enter gives [word](href)', async () => {
    const base = await fresh();
    const sel = await selectWord(cdp, 'team');
    if (sel !== 'team') return `selection ${quote(sel)}`;
    await press(cdp, 'k', CTRL);
    await waitFor(cdp, () => cdp.eval(`!document.getElementById('link-dialog').hidden`), 'the link dialog', 3000);
    const focused = await cdp.eval(`document.activeElement?.id`);
    if (focused !== 'link-href') return `dialog open but focus on ${quote(focused)}`;
    await type(cdp, 'https://example.test/notes');
    await press(cdp, 'Enter');
    await sleep(150);
    const hidden = await cdp.eval(`document.getElementById('link-dialog').hidden`);
    const md = await markdown(cdp);
    if (!hidden) return 'dialog still open after Enter';
    return md.includes('A [team](https://example.test/notes) keeps') ? null : diffLine(base, md);
  });

  await step('4 link dialog: Tab/Shift+Tab stay inside, Escape and outside press cancel unchanged', async () => {
    const base = await fresh();
    const open = async () => {
      const sel = await selectWord(cdp, 'team');
      if (sel !== 'team') throw new Error(`selection ${quote(sel)}`);
      await press(cdp, 'k', CTRL);
      await waitFor(cdp, () => cdp.eval(`!document.getElementById('link-dialog').hidden`), 'the link dialog', 3000);
    };
    await open();
    await type(cdp, 'x');
    /** @type {string[]} */
    const seen = [];
    const focusId = async () => cdp.eval(`document.getElementById('link-dialog').contains(document.activeElement) ? document.activeElement.id : 'OUTSIDE:' + (document.activeElement?.tagName ?? '')`);
    for (const [key, mods] of [['Tab', 0], ['Tab', 0], ['Tab', 0], ['Tab', SHIFT], ['Tab', SHIFT], ['Tab', SHIFT]]) {
      await press(cdp, /** @type {string} */ (key), /** @type {number} */ (mods));
      seen.push(await focusId());
    }
    const want = ['link-ok', 'link-cancel', 'link-href', 'link-cancel', 'link-ok', 'link-href'];
    if (seen.join() !== want.join()) return `focus order ${seen.join(' ')} (want ${want.join(' ')})`;
    await press(cdp, 'Escape');
    await sleep(150);
    if (!(await cdp.eval(`document.getElementById('link-dialog').hidden`))) return 'Escape left the dialog open';
    let md = await markdown(cdp);
    if (md !== base) return `after Escape ${diffLine(base, md)}`;
    await open();
    await type(cdp, 'y');
    const out = await cdp.eval(`(() => { const b = document.getElementById('status').getBoundingClientRect(); return { x: b.left + 2, y: b.top + b.height / 2 }; })()`);
    await click(cdp, out.x, out.y);
    await sleep(150);
    if (!(await cdp.eval(`document.getElementById('link-dialog').hidden`))) return 'outside press left the dialog open';
    md = await markdown(cdp);
    return md === base ? null : `after outside press ${diffLine(base, md)}`;
  });

  // BH-04 (A188): Ctrl+K with the caret inside an existing link edits it in the same dialog.
  await step('4b link dialog edits a link: current href shown; new href + Enter; Escape unchanged; Remove link; one Ctrl+Z restores', async () => {
    const base = await fresh();
    const isOpen = () => cdp.eval(`!document.getElementById('link-dialog').hidden`);
    const sel = await selectWord(cdp, 'team');
    if (sel !== 'team') return `selection ${quote(sel)}`;
    await press(cdp, 'k', CTRL);
    await waitFor(cdp, isOpen, 'the link dialog', 3000);
    await type(cdp, 'https://example.test/old');
    await press(cdp, 'Enter');
    await sleep(150);
    const linked = await markdown(cdp);
    if (!linked.includes('A [team](https://example.test/old) keeps')) return `setup ${diffLine(base, linked)}`;
    const openInLink = async () => {
      const s = await selectWord(cdp, 'team');
      if (s !== 'team') throw new Error(`selection ${quote(s)}`);
      await press(cdp, 'ArrowLeft');
      await press(cdp, 'ArrowRight');
      await press(cdp, 'k', CTRL);
      await waitFor(cdp, isOpen, 'the link dialog', 3000);
    };
    await openInLink();
    const field = await cdp.eval(`(() => { const i = document.getElementById('link-href'); return { v: i.value, f: document.activeElement === i, s: i.selectionStart, e: i.selectionEnd, r: !document.getElementById('link-remove').hidden }; })()`);
    if (field.v !== 'https://example.test/old' || !field.f || field.s !== 0 || field.e !== field.v.length) return `edit field ${quote(field)}`;
    if (!field.r) return 'Remove link not shown while editing';
    await type(cdp, 'https://example.test/new');
    await press(cdp, 'Enter');
    await sleep(150);
    let md = await markdown(cdp);
    const changed = linked.replace('(https://example.test/old)', '(https://example.test/new)');
    if (md !== changed) return `after new href ${diffLine(changed, md)}`;
    await openInLink();
    await type(cdp, 'zzz');
    await press(cdp, 'Escape');
    await sleep(150);
    if (await isOpen()) return 'Escape left the dialog open';
    md = await markdown(cdp);
    if (md !== changed) return `after Escape ${diffLine(changed, md)}`;
    await openInLink();
    const btn = await cdp.eval(`(() => { const b = document.getElementById('link-remove').getBoundingClientRect(); return { x: b.left + b.width / 2, y: b.top + b.height / 2 }; })()`);
    await click(cdp, btn.x, btn.y);
    await sleep(150);
    if (await isOpen()) return 'Remove link left the dialog open';
    md = await markdown(cdp);
    if (md !== base) return `after Remove link ${diffLine(base, md)}`;
    await press(cdp, 'z', CTRL);
    await sleep(150);
    md = await markdown(cdp);
    return md === changed ? null : `after one Ctrl+Z ${diffLine(changed, md)}`;
  });

  await step('5 Ctrl+Shift+M switches rich -> source -> rich', async () => {
    const base = await fresh();
    const isSource = () => cdp.eval(`(async () => (await import('${APP}')).demoState.editor.isSourceView())()`);
    await caretAtEnd(cdp, 'A team keeps');
    await press(cdp, 'm', CTRL | SHIFT);
    await sleep(150);
    if (!(await isSource())) return 'still in rich view after first Ctrl+Shift+M';
    const btn1 = await cdp.eval(`document.getElementById('source-btn').textContent`);
    await press(cdp, 'm', CTRL | SHIFT);
    await sleep(150);
    if (await isSource()) return 'still in source view after second Ctrl+Shift+M';
    const md = await markdown(cdp);
    if (btn1 !== 'Rich view') return `source-view button read ${quote(btn1)}`;
    return md === base ? null : `round trip changed ${diffLine(base, md)}`;
  });

  await step('6a Ctrl+2 turns a paragraph into a ## heading', async () => {
    const base = await fresh();
    await caretAtEnd(cdp, 'A team keeps');
    await press(cdp, '2', CTRL);
    await sleep(100);
    const md = await markdown(cdp);
    return md.includes('\n## A team keeps a short weekly report.') ? null : diffLine(base, md);
  });

  await step('6b "# " + text at an empty paragraph start gives a level-1 heading', async () => {
    const base = await fresh();
    await caretAtEnd(cdp, 'The provisional overlay');
    await press(cdp, 'Enter');
    await type(cdp, '# Smoke title');
    await sleep(100);
    const md = await markdown(cdp);
    return /\n# Smoke title\n?$/.test(md) ? null : diffLine(base, md);
  });

  const LAST = 'The provisional overlay';
  const END = 'This paragraph is the finding.';
  /** Fresh page, caret on a new empty paragraph after the sample's last one. */
  const freshEmptyLine = async () => {
    const base = await fresh();
    await caretAtEnd(cdp, LAST);
    await press(cdp, 'Enter');
    return base;
  };
  /** Markdown after the sample's last paragraph (what the step typed). @param {string} md */
  const tail = (md) => md.slice(md.indexOf(END) + END.length);
  /** Top-level blocks the Markdown reparses to, from the last sample paragraph on. @param {string} md */
  const reparsedTail = (md) => {
    /** @type {{ type: string, text: string }[]} */
    const blocks = [];
    parseMarkdown(md).forEach((n) => { blocks.push({ type: n.type.name, text: n.textContent }); });
    return blocks.slice(blocks.findIndex((b) => b.text.startsWith(LAST)));
  };

  await step('7 Ctrl+E on a selected word gives `word`', async () => {
    const base = await fresh();
    const sel = await selectWord(cdp, 'weekly');
    if (sel !== 'weekly') return `selection ${quote(sel)}`;
    await press(cdp, 'e', CTRL);
    const md = await markdown(cdp);
    return md.includes('short `weekly` report') ? null : diffLine(base, md);
  });

  await step('8 Ctrl+1 / Ctrl+3 set # and ### headings; Ctrl+3 again returns a paragraph', async () => {
    const base = await fresh();
    const para = 'A team keeps a short weekly report.';
    await caretAtEnd(cdp, 'A team keeps');
    await press(cdp, '1', CTRL);
    await sleep(100);
    let md = await markdown(cdp);
    if (!md.includes(`\n# ${para}`)) return `after Ctrl+1 ${diffLine(base, md)}`;
    await press(cdp, '3', CTRL);
    await sleep(100);
    md = await markdown(cdp);
    if (!md.includes(`\n### ${para}`)) return `after Ctrl+3 ${diffLine(base, md)}`;
    await press(cdp, '3', CTRL);
    await sleep(100);
    md = await markdown(cdp);
    return md === base ? null : `after second Ctrl+3 ${diffLine(base, md)}`;
  });

  // ED-04 residual (R268/A1): each remaining level in a real browser, as heading.test.js toggles them.
  for (const [n, sub] of [[2, 'a'], [4, 'b'], [5, 'c'], [6, 'd']]) {
    await step(`8${sub} Ctrl+${n} sets a ${'#'.repeat(n)} heading; Ctrl+${n} again returns a paragraph`, async () => {
      const base = await fresh();
      const para = 'A team keeps a short weekly report.';
      await caretAtEnd(cdp, 'A team keeps');
      await press(cdp, String(n), CTRL);
      await sleep(100);
      let md = await markdown(cdp);
      if (!md.includes(`\n${'#'.repeat(n)} ${para}`)) return `after Ctrl+${n} ${diffLine(base, md)}`;
      await press(cdp, String(n), CTRL);
      await sleep(100);
      md = await markdown(cdp);
      return md === base ? null : `after second Ctrl+${n} ${diffLine(base, md)}`;
    });
  }

  /**
   * FM-03 sub-step on a fresh empty line: strings are typed, `key:X` entries pressed.
   * Expected tails are blockrules.test.js's Markdown. @param {string} name @param {string[]} keys @param {string} want
   */
  const blockRule = (name, keys, want) => step(name, async () => {
    await freshEmptyLine();
    for (const k of keys) {
      if (k.startsWith('key:')) await press(cdp, k.slice(4)); else await type(cdp, k);
    }
    await sleep(100);
    const t = tail(await markdown(cdp));
    return t === want ? null : `tail ${quote(t)} (want ${quote(want)})`;
  });
  await blockRule('9a "- " + text gives a bullet item with the - marker', ['- item'], '\n\n- item\n');
  await blockRule('9b "1. " + text gives an ordered item', ['1. item'], '\n\n1. item\n');
  await blockRule('9c "> " + text gives a blockquote', ['> quote'], '\n\n> quote\n');
  await blockRule('9d "[ ] " at a bullet item start gives a task item', ['- [ ] todo'], '\n\n- [ ] todo\n');
  await blockRule('9e "```" + Enter gives a code block', ['```', 'key:Enter', 'z'], '\n\n```\nz\n```\n');
  await blockRule('9f "---" on an empty paragraph gives a thematic break written ---', ['---', 'next'], '\n\n---\n\nnext\n');

  /** FM-04 sub-step: type at the end of the last paragraph (inlinerules.test.js). @param {string} name @param {string} typed */
  const inlineRule = (name, typed) => step(name, async () => {
    await fresh();
    await caretAtEnd(cdp, LAST);
    await type(cdp, typed);
    await sleep(100);
    const t = tail(await markdown(cdp));
    return t === `${typed}\n` ? null : `tail ${quote(t)} (want ${quote(`${typed}\n`)})`;
  });
  await inlineRule('10a typing *x* gives em', ' *x*');
  await inlineRule('10b typing **x** gives strong', ' **x**');
  await inlineRule('10c typing `x` gives inline code', ' `x`');
  await step('10d intraword a_b_c stays literal', async () => {
    await fresh();
    await caretAtEnd(cdp, LAST);
    await type(cdp, ' a_b_c');
    await sleep(100);
    const md = await markdown(cdp);
    const marked = await cdp.eval(`[...document.querySelectorAll('#editor .ProseMirror > *')].at(-1).querySelectorAll('em, strong').length`);
    const last = reparsedTail(md).at(-1);
    if (marked) return `marked text in the DOM; tail ${quote(tail(md))}`;
    return last?.text.endsWith(`${END} a_b_c`) ? null : `tail ${quote(tail(md))} reparses to ${quote(last?.text ?? '')}`;
  });

  /** FM-06: Backspace right after a block rule restores the literal (escape.test.js). @param {string} name @param {string} typed @param {string} text */
  const undoRule = (name, typed, text) => step(name, async () => {
    await freshEmptyLine();
    await type(cdp, typed);
    await press(cdp, 'Backspace');
    await type(cdp, 'x');
    await sleep(100);
    const md = await markdown(cdp);
    const last = reparsedTail(md).at(-1);
    return last?.type === 'paragraph' && last.text === text ? null
      : `tail ${quote(tail(md))} reparses to ${last?.type} ${quote(last?.text ?? '')}`;
  });
  await undoRule('11a Backspace after the "# " rule restores literal "# x"', '# ', '# x');
  await undoRule('11b Backspace after the "- " rule restores literal "- x"', '- ', '- x');
  await step('11c a lone literal * survives save and reparses to the same text', async () => {
    await fresh();
    await caretAtEnd(cdp, LAST);
    await type(cdp, ' a * b');
    await sleep(100);
    const md = await markdown(cdp);
    const last = reparsedTail(md).at(-1);
    return last?.type === 'paragraph' && last.text.endsWith(`${END} a * b`) ? null
      : `tail ${quote(tail(md))} reparses to ${last?.type} ${quote(last?.text ?? '')}`;
  });

  // FM-05 paste through the browser's own clipboard: grant clipboard permissions to the page
  // origin, write it with navigator.clipboard.write, then a real Ctrl+V key event carrying the
  // editing command "paste"; if that fires no paste event, a dispatched ClipboardEvent (below).
  const origin = new URL(pageUrl).origin;
  await cdp.send('Browser.grantPermissions', { origin, permissions: ['clipboardReadWrite', 'clipboardSanitizedWrite'] }).catch(() => {});
  await cdp.send('Emulation.setFocusEmulationEnabled', { enabled: true }).catch(() => {});
  /** @param {Record<string, string>} items @param {boolean} [fresh] false: paste at the current caret (A187) @returns {Promise<string | null>} */
  const pasteVia = async (items, fresh = true) => {
    if (fresh) await freshEmptyLine();
    const wrote = await cdp.eval(`(async () => {
      try {
        const blobs = {};
        for (const [t, v] of Object.entries(${JSON.stringify(items)})) blobs[t] = new Blob([v], { type: t });
        await navigator.clipboard.write([new ClipboardItem(blobs)]);
        return 'ok';
      } catch (e) { return String(e); }
    })()`);
    if (wrote !== 'ok') return `clipboard write failed: ${wrote}`;
    await cdp.eval(`window.__smokePastes = 0; document.addEventListener('paste', () => { window.__smokePastes += 1; }, { capture: true, once: true }); 1`);
    const v = { key: 'v', code: 'KeyV', windowsVirtualKeyCode: 86, nativeVirtualKeyCode: 86, modifiers: CTRL };
    await cdp.send('Input.dispatchKeyEvent', { type: 'rawKeyDown', ...v, commands: ['paste'] });
    await cdp.send('Input.dispatchKeyEvent', { type: 'keyUp', ...v });
    await sleep(200);
    if (await cdp.eval(`window.__smokePastes`)) { pastePaths.add('Ctrl+V key event'); return null; }
    // On Linux, CDP's `commands` field is honoured only on macOS and headless Chromium has no OS
    // Ctrl+V binding, so no paste event fires. Fall back to the browser's own ClipboardEvent with
    // a DataTransfer holding the same items, dispatched at the focused editor.
    const ok = await cdp.eval(`(() => {
      const dt = new DataTransfer();
      for (const [t, v] of Object.entries(${JSON.stringify(items)})) dt.setData(t, v);
      const target = document.activeElement;
      if (!target?.classList.contains('ProseMirror')) return 'focus not in the editor: ' + (target?.tagName ?? '');
      target.dispatchEvent(new ClipboardEvent('paste', { clipboardData: dt, bubbles: true, cancelable: true }));
      return 'ok';
    })()`);
    if (ok !== 'ok') return ok;
    pastePaths.add('dispatched ClipboardEvent(paste) + DataTransfer (Ctrl+V fired no paste event)');
    await sleep(200);
    return null;
  };
  /** @type {Set<string>} */
  const pastePaths = new Set();
  await step('12a paste of text/plain Markdown arrives formatted', async () => {
    const err = await pasteVia({ 'text/plain': '**bold** and [a](https://example.test/x)' });
    if (err) return err;
    const t = tail(await markdown(cdp));
    return t === '\n\n**bold** and [a](https://example.test/x)\n' ? null : `tail ${quote(t)}`;
  });
  await step('12b paste of text/html <h2>T</h2><ul><li>one</li></ul> arrives as ## T and a list item', async () => {
    const err = await pasteVia({ 'text/html': '<h2>T</h2><ul><li>one</li></ul>', 'text/plain': 'T\none' });
    if (err) return err;
    const t = tail(await markdown(cdp));
    return /^\n\n## T\n\n- one\n$/.test(t) ? null : `tail ${quote(t)}`;
  });
  if (pastePaths.size) console.log(`NOTE step 12: paste delivered via ${[...pastePaths].join('; ')}`);

  await step('13 autosave: typed text reaches the file on disk (temp copy) after the pause, no Save click', async () => {
    await loadPage(cdp, pageUrl);
    const name = /** @type {string} */ (await cdp.eval(`(async () => (await import('${APP}')).demoState.sample)()`));
    const file = join(res.samples, name);
    const before = readFileSync(file, 'utf8');
    await caretAtEnd(cdp, 'Synthetic sample 1');
    await type(cdp, ' autosaved');
    const early = readFileSync(file, 'utf8');
    if (early !== before) return 'file changed before the pause';
    await waitFor(cdp, () => cdp.eval(`/^Saved/.test(document.getElementById('status').textContent)`), 'the autosave', 5000);
    const after = readFileSync(file, 'utf8');
    const md = await markdown(cdp);
    return after === md && after.split('\n')[0].endsWith(' autosaved') && before.split('\n')[0] + ' autosaved' === after.split('\n')[0] ? null : `file starts ${quote(after.slice(0, 40))}`;
  });

  await step('14 external change: a file changed on disk after load is not overwritten by the autosave; the status names it', async () => {
    await loadPage(cdp, pageUrl);
    const name = /** @type {string} */ (await cdp.eval(`(async () => (await import('${APP}')).demoState.sample)()`));
    const file = join(res.samples, name);
    const outside = readFileSync(file, 'utf8').replace(/\n*$/, '\n\nA synthetic line written by another program.\n');
    writeFileSync(file, outside);
    await caretAtEnd(cdp, 'Synthetic sample 1');
    await type(cdp, ' typed');
    await waitFor(cdp, () => cdp.eval(`/changed on disk/.test(document.getElementById('status').textContent)`), 'the refusal', 5000);
    await sleep(300);
    const now = readFileSync(file, 'utf8');
    const md = await markdown(cdp);
    if (now !== outside) return `file on disk lost the outside change: starts ${quote(now.slice(0, 40))}`;
    return md.split('\n')[0].endsWith(' typed') ? null : `page text starts ${quote(md.slice(0, 40))}`;
  });

  await step('15 after a refusal: Reload shows the outside text; after another outside change, Overwrite puts the typed text on disk', async () => {
    await loadPage(cdp, pageUrl);
    const name = /** @type {string} */ (await cdp.eval(`(async () => (await import('${APP}')).demoState.sample)()`));
    const file = join(res.samples, name);
    const pick = (label) => `[...document.querySelectorAll('button')].find((b) => b.textContent.startsWith('${label}'))`;
    const outside = readFileSync(file, 'utf8').replace(/\n*$/, '\n\nA synthetic line from another program, once.\n');
    writeFileSync(file, outside);
    await caretAtEnd(cdp, 'Synthetic sample 1');
    await type(cdp, ' typed');
    await waitFor(cdp, () => cdp.eval(`Boolean(${pick('Reload from disk')})`), 'the refusal and its choices', 5000);
    await cdp.eval(`${pick('Reload from disk')}.click()`);
    await waitFor(cdp, () => cdp.eval(`/^Loaded/.test(document.getElementById('status').textContent) && !${pick('Reload from disk')}`), 'the reload', 5000);
    const md = await markdown(cdp);
    if (md !== outside) return `after Reload the page starts ${quote(md.slice(0, 40))}, not the outside text`;
    const outside2 = outside.replace(/\n*$/, '\n\nA second synthetic line from another program.\n');
    writeFileSync(file, outside2);
    await caretAtEnd(cdp, 'Synthetic sample 1');
    await type(cdp, ' mine');
    await waitFor(cdp, () => cdp.eval(`Boolean(${pick('Overwrite with my text')})`), 'the second refusal', 5000);
    await cdp.eval(`${pick('Overwrite with my text')}.click()`);
    await waitFor(cdp, () => cdp.eval(`/^Saved/.test(document.getElementById('status').textContent) && !${pick('Overwrite with my text')}`), 'the overwrite', 5000);
    const typed = await markdown(cdp);
    const now = readFileSync(file, 'utf8');
    return now === typed && typed.split('\n')[0].endsWith(' mine') ? null : `file on disk starts ${quote(now.slice(0, 40))}`;
  });

  await step('16 watch: a file changed on disk while the page is idle shows "Changed on disk" within the interval; Reload shows the outside text', async () => {
    await loadPage(cdp, `${pageUrl}?autosave=0&watch=300`);
    const name = /** @type {string} */ (await cdp.eval(`(async () => (await import('${APP}')).demoState.sample)()`));
    const file = join(res.samples, name);
    const pick = (label) => `[...document.querySelectorAll('button')].find((b) => b.textContent.startsWith('${label}'))`;
    const outside = readFileSync(file, 'utf8').replace(/\n*$/, '\n\nA synthetic line from another program, while idle.\n');
    writeFileSync(file, outside);
    await waitFor(cdp, () => cdp.eval(`document.getElementById('status').textContent === 'Changed on disk' && Boolean(${pick('Reload from disk')})`), 'the notice', 3000);
    await cdp.eval(`${pick('Reload from disk')}.click()`);
    await waitFor(cdp, () => cdp.eval(`/^Loaded/.test(document.getElementById('status').textContent) && !${pick('Reload from disk')}`), 'the reload', 5000);
    const md = await markdown(cdp);
    return md === outside && readFileSync(file, 'utf8') === outside ? null : `after Reload the page starts ${quote(md.slice(0, 40))}`;
  });

  // AP-14: run last, so steps 1-16 start on the first sample (an empty record).
  await step('17 recent documents: open the second sample, reload, the second is open', async () => {
    await loadPage(cdp, url);
    const names = /** @type {string[]} */ (await cdp.eval(`[...document.getElementById('samples').options].map((o) => o.value)`));
    const second = names[1];
    if (!second) return { skip: 'only one sample' };
    await cdp.eval(`(() => { const s = document.getElementById('samples'); s.value = ${JSON.stringify(second)}; s.dispatchEvent(new Event('change')); })()`);
    const sample = () => cdp.eval(`(async () => (await import('${APP}')).demoState.sample)()`);
    await waitFor(cdp, async () => (await sample()) === second && await cdp.eval(`/^Loaded/.test(document.getElementById('status').textContent)`), 'the second sample', 5000);
    await loadPage(cdp, url);
    const open = await sample();
    return open === second ? null : `after reload ${quote(String(open))} is open, not ${quote(second)}`;
  });

  // BH-08 slice 1 (A181): one step per insert-bar button. Each presses the button with the mouse in
  // headless Chromium and asserts the Markdown the demo would save (getMarkdown, what Save writes)
  // equals what the button's command from src/index.js gives at that cursor, that the focus is back
  // in the editor and that one Ctrl+Z gives the text from before the press back.
  /** Cursor at the end of the first paragraph; with `table`, first insert a table there and go to its first body cell. */
  const barCursor = (table) => cdp.eval(`(async () => {
    const { demoState } = await import('${APP}');
    const { TextSelection } = await import('@milkdown/prose/state');
    const view = demoState.editor.view;
    let pos = -1;
    view.state.doc.descendants((n, p) => { if (pos < 0 && n.type.name === 'paragraph' && n.textContent.length > 5) pos = p + 1 + n.content.size; });
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, pos)));
    if (${table ? 'true' : 'false'}) {
      const { insertTable } = await import('/@app/src/index.js');
      insertTable(2, 3)(view.state, view.dispatch);
      let at = -1;
      view.state.doc.descendants((n, p) => { if (at < 0 && n.type.name === 'table') at = p + n.child(0).nodeSize + 3; });
      view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, at)));
    }
    view.focus();
    return true;
  })()`);
  /** Markdown the named command gives at the cursor, on a copy of the state. */
  const barExpected = (expr) => cdp.eval(`(async () => {
    const { demoState } = await import('${APP}');
    const m = await import('/@app/src/index.js');
    const { serializeMarkdown } = await import('docmodel');
    const view = demoState.editor.view;
    let next = null;
    const ok = (${expr})(view.state, (tr) => { next = view.state.apply(tr); });
    return ok && next ? serializeMarkdown(next.doc) : null;
  })()`);
  const barState = (id) => cdp.eval(`(async () => {
    const { demoState } = await import('${APP}');
    const b = document.getElementById('${id}');
    return { disabled: b ? b.disabled : null, focus: document.activeElement === demoState.editor.view.dom };
  })()`);
  const barPress = async (id) => {
    const r = await cdp.eval(`(() => { const b = document.getElementById('${id}'); b.scrollIntoView({ block: 'nearest' }); const r = b.getBoundingClientRect(); return { x: r.x + r.width / 2, y: r.y + r.height / 2 }; })()`);
    await click(cdp, r.x, r.y);
    await sleep(100);
  };
  for (const [n, id, table, expr, shape] of /** @type {const} */ ([
    ['18a', 'insert-table', false, 'm.insertTable(2, 3)', /\n\|[ :-]+\|[ :-]+\|[ :-]+\|\n/],
    ['18b', 'add-row', true, 'm.addRowAfter', null],
    ['18c', 'add-column', true, 'm.addColumnAfter', null],
    ['18d', 'delete-row', true, 'm.deleteRow', null],
    ['18e', 'delete-column', true, 'm.deleteColumn', null],
    ['18f', 'insert-figure', false, "m.insertFigure('figures/synthetic.png', 'A synthetic caption')", /!\[\]\(figures\/synthetic\.png "A synthetic caption"\)/],
    ['18g', 'insert-footnote', false, 'm.insertFootnote()', /\[\^\d+\]:/],
  ])) {
    await step(`${n} insert bar: #${id} gives the Markdown its command gives, focus back in the editor, one Ctrl+Z undoes it`, async () => {
      await loadPage(cdp, url);
      await barCursor(table);
      const before = await markdown(cdp);
      const want = await barExpected(expr);
      if (want === null) return `the command refuses at the cursor`;
      const st = await barState(id);
      if (st.disabled !== false) return `button disabled=${st.disabled} where its command applies`;
      await barPress(id);
      if (id === 'insert-figure') {
        if (!(await cdp.eval(`!document.getElementById('figure-dialog').hidden && document.activeElement === document.getElementById('figure-path')`))) return 'the figure dialog did not open with the path focused';
        await cdp.send('Input.insertText', { text: 'figures/synthetic.png' });
        await cdp.eval(`document.getElementById('figure-caption').focus()`);
        await cdp.send('Input.insertText', { text: 'A synthetic caption' });
        await press(cdp, 'Enter');
        await sleep(100);
      }
      const md = await markdown(cdp);
      if (md !== want) return `saved Markdown differs from the command's: ${diffLine(want, md)}`;
      if (shape && !shape.test(md)) return `Markdown lacks ${shape}`;
      if (!(await barState(id)).focus) return 'focus is not in the editor after the press';
      await press(cdp, 'z', CTRL);
      const back = await markdown(cdp);
      return back === before ? null : `Ctrl+Z did not restore the text: ${diffLine(before, back)}`;
    });
  }

  // BH-08 slice 2 (A182): name a figure, a table and a section with the mouse through "Name…", then
  // insert a reference to each from the "Reference…" list, asserting the Markdown the demo would save
  // equals what setFigureName / setTableName / setSectionName and insertFigureRef / insertTableRef /
  // insertSectionRef give at that cursor, with the focus back in the editor.
  /** Put the cursor on a figure, in a table or in the "Method" heading (inserting the figure or table first). */
  const xrefCursor = (kind) => cdp.eval(`(async () => {
    const { demoState } = await import('${APP}');
    const { TextSelection } = await import('@milkdown/prose/state');
    const m = await import('/@app/src/index.js');
    const view = demoState.editor.view;
    const to = (p) => view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, p)));
    let pos = -1;
    view.state.doc.descendants((n, p) => { if (pos < 0 && n.type.name === 'paragraph' && n.textContent.length > 5) pos = p + 1 + n.content.size; });
    to(pos);
    if ('${kind}' === 'fig') m.insertFigure('figures/synthetic.png', 'A synthetic caption')(view.state, view.dispatch);
    if ('${kind}' === 'tbl') {
      m.insertTable(2, 3)(view.state, view.dispatch);
      let at = -1;
      view.state.doc.descendants((n, p) => { if (at < 0 && n.type.name === 'table') at = p + n.child(0).nodeSize + 3; });
      to(at);
    }
    if ('${kind}' === 'sec') { let at = -1; view.state.doc.forEach((n, p) => { if (at < 0 && n.type.name === 'heading' && n.textContent === 'Method') at = p + 1; }); to(at); }
    view.focus();
    return true;
  })()`);
  /** Cursor back at the end of the first paragraph. */
  const xrefParagraph = () => cdp.eval(`(async () => {
    const { demoState } = await import('${APP}');
    const { TextSelection } = await import('@milkdown/prose/state');
    const view = demoState.editor.view;
    let pos = -1;
    view.state.doc.descendants((n, p) => { if (pos < 0 && n.type.name === 'paragraph' && n.textContent.length > 5) pos = p + 1 + n.content.size; });
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, pos)));
    view.focus();
    return true;
  })()`);
  for (const [n, kind, setCmd, refCmd, word] of /** @type {const} */ ([
    ['18h', 'fig', 'setFigureName', 'insertFigureRef', 'Figure'],
    ['18i', 'tbl', 'setTableName', 'insertTableRef', 'Table'],
    ['18j', 'sec', 'setSectionName', 'insertSectionRef', 'Section'],
  ])) {
    await step(`${n} insert bar: Name… names the ${word.toLowerCase()} (${setCmd}), Reference… inserts ${refCmd} from the list, focus back`, async () => {
      await loadPage(cdp, url);
      await xrefCursor(kind);
      const wantName = await barExpected(`m.${setCmd}('smoke-${kind}')`);
      if (wantName === null) return `${setCmd} refuses at the cursor`;
      if ((await barState('name-target')).disabled !== false) return 'Name… disabled where its command applies';
      await barPress('name-target');
      if (!(await cdp.eval(`!document.getElementById('name-dialog').hidden && document.activeElement === document.getElementById('name-input')`))) return 'the name dialog did not open with its input focused';
      await cdp.send('Input.insertText', { text: `smoke-${kind}` });
      await press(cdp, 'Enter');
      await sleep(100);
      let md = await markdown(cdp);
      if (md !== wantName) return `after naming, saved Markdown differs from ${setCmd}'s: ${diffLine(wantName, md)}`;
      if (!(await barState('name-target')).focus) return 'focus is not in the editor after naming';
      await xrefParagraph();
      const wantRef = await barExpected(`m.${refCmd}('smoke-${kind}')`);
      if (wantRef === null) return `${refCmd} refuses at the cursor`;
      await barPress('insert-ref');
      const r = await cdp.eval(`(() => { const b = [...document.querySelectorAll('#ref-list button')].find((x) => x.dataset.kind === '${kind}' && x.dataset.name === 'smoke-${kind}'); if (!b || !/^${word} \\S+ · smoke-${kind}$/.test(b.textContent)) return null; const r = b.getBoundingClientRect(); return { x: r.x + r.width / 2, y: r.y + r.height / 2 }; })()`);
      if (!r) return 'the reference list lacks the named target with its number';
      await click(cdp, r.x, r.y);
      await sleep(100);
      md = await markdown(cdp);
      if (md !== wantRef) return `after the reference, saved Markdown differs from ${refCmd}'s: ${diffLine(wantRef, md)}`;
      if (!md.includes(`[${word}](#${kind}:smoke-${kind})`)) return `Markdown lacks [${word}](#${kind}:smoke-${kind})`;
      if (!(await barState('insert-ref')).focus) return 'focus is not in the editor after the reference';
      return (await cdp.eval(`document.getElementById('xref-status').textContent`)) === '' ? null : 'the status area is not empty for a clean document';
    });
  }

  // BH-07 (A183): undo grouping with real keyboard input. Text is typed with real key events
  // (Input.dispatchKeyEvent, as page.keyboard.type), commands pressed as keys or with the mouse; after
  // each Ctrl+Z the Markdown the demo would save (getMarkdown) must equal the snapshot taken before
  // the undone run or command. `snaps` lists the snapshots newest first, one per expected Ctrl+Z.
  /** @param {string[]} snaps @returns {Promise<string | null>} */
  const undoChain = async (snaps) => {
    for (const [i, want] of snaps.entries()) {
      await press(cdp, 'z', CTRL);
      await sleep(100);
      const md = await markdown(cdp);
      if (md !== want) return `after Ctrl+Z #${i + 1}: ${diffLine(want, md)} (tail ${quote(ut(md))})`;
    }
    return null;
  };
  /** Fresh empty line, then wait out the history's group delay so the Enter is its own group. */
  // Step 17 leaves the second sample open, so the caret goes to the end of the document's last
  // paragraph (a selection only; the edits themselves are key presses).
  const undoStart = async () => {
    await loadPage(cdp, url);
    await cdp.eval(`(async () => {
      const { demoState } = await import('${APP}');
      const { TextSelection } = await import('@milkdown/prose/state');
      const view = demoState.editor.view;
      let pos = -1;
      view.state.doc.forEach((n, p) => { if (n.type.name === 'paragraph') pos = p + 1 + n.content.size; });
      view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, pos)).scrollIntoView());
      view.focus();
      return true;
    })()`);
    await press(cdp, 'Enter');
    await sleep(700);
    return markdown(cdp);
  };
  const ut = (md) => md.slice(-200);
  await step('19a typing a run of words is undone by one Ctrl+Z', async () => {
    const base = await undoStart();
    await type(cdp, 'alpha beta gamma delta');
    await sleep(100);
    if (!ut(await markdown(cdp)).includes('alpha beta gamma delta')) return 'typed text not in the Markdown';
    return undoChain([base]);
  });
  await step('19b typing, Ctrl+B on a double-clicked word, typing: Ctrl+Z removes the last run, the next the bold', async () => {
    const base = await undoStart();
    await type(cdp, 'one zeta');
    await sleep(100);
    const typed = await markdown(cdp);
    if ((await selectWord(cdp, 'zeta')) !== 'zeta') return 'double-click did not select the typed word';
    await press(cdp, 'b', CTRL);
    await sleep(100);
    const bold = await markdown(cdp);
    if (!ut(bold).includes('one **zeta**')) return `Ctrl+B gave tail ${quote(ut(bold))}`;
    await press(cdp, 'End');
    await type(cdp, ' three');
    await sleep(100);
    return undoChain([bold, typed, base]);
  });
  await step('19c typing, Ctrl+2, typing: the text after the heading is its own undo step', async () => {
    const base = await undoStart();
    await type(cdp, 'Intro');
    await sleep(100);
    const typed = await markdown(cdp);
    await press(cdp, '2', CTRL);
    await sleep(100);
    const heading = await markdown(cdp);
    if (!ut(heading).includes('## Intro')) return `Ctrl+2 gave tail ${quote(ut(heading))}`;
    await type(cdp, ' more');
    await sleep(100);
    if (!ut(await markdown(cdp)).includes('## Intro more')) return 'typed text not in the heading';
    return undoChain([heading, typed, base]);
  });
  for (const [n, id] of /** @type {const} */ ([['19d', 'insert-table'], ['19e', 'insert-footnote'], ['19f', 'insert-figure']])) {
    await step(`${n} typing, insert bar #${id}, typing: Ctrl+Z removes only the typed text, the next the inserted block`, async () => {
      const base = await undoStart();
      await type(cdp, 'lead');
      await sleep(100);
      const typed = await markdown(cdp);
      const pre = await barState(id);
      if (pre.disabled !== false) return `button disabled=${pre.disabled} at the end of the typed run`;
      // At the document's end the window is scrolled and the bar sits at the viewport's top edge,
      // where its own scrollIntoView('nearest') leaves it half covered; centre it first.
      await cdp.eval(`document.getElementById('${id}').scrollIntoView({ block: 'center' })`);
      await barPress(id);
      if (id === 'insert-figure') {
        if (!(await cdp.eval(`!document.getElementById('figure-dialog').hidden`))) return 'the figure dialog did not open';
        await cdp.send('Input.insertText', { text: 'figures/synthetic.png' });
        await cdp.eval(`document.getElementById('figure-caption').focus()`);
        await cdp.send('Input.insertText', { text: 'A synthetic caption' });
        await press(cdp, 'Enter');
        await sleep(100);
      }
      const inserted = await markdown(cdp);
      if (inserted === typed) return 'the button changed nothing';
      if (!(await barState(id)).focus) return 'focus is not in the editor after the press';
      await type(cdp, 'tailword');
      await sleep(100);
      if (!(await markdown(cdp)).includes('tailword')) return 'typed text after the insert not in the Markdown';
      return undoChain([inserted, typed, base]);
    });
  }

  // BH-04 (A189): follow and delete a footnote from the bar with real Chromium input. The footnote is
  // inserted through the bar and its text typed; "Go to footnote" from the reference and from the
  // definition is checked by where a typed character lands in the saved Markdown; "Delete footnote"
  // leaves neither the reference nor the definition, and one Ctrl+Z restores both.
  await step('19g insert bar: Go to footnote jumps reference -> definition -> reference; Delete footnote removes both; one Ctrl+Z restores them', async () => {
    await loadPage(cdp, url);
    await barCursor(false);
    await cdp.eval(`document.getElementById('insert-footnote').scrollIntoView({ block: 'center' })`);
    await barPress('insert-footnote');
    await type(cdp, 'Footbody');
    await sleep(100);
    const m0 = /\[\^(\d+)\]: Footbody/.exec(await markdown(cdp));
    if (!m0) return 'the typed footnote text is not in a definition';
    const n = m0[1];
    const refAt = `\\[\\^${n}\\]`;
    // Caret at the reference's end (a selection only).
    await cdp.eval(`(async () => {
      const { demoState } = await import('${APP}');
      const { TextSelection } = await import('@milkdown/prose/state');
      const m = await import('/@app/src/index.js');
      const view = demoState.editor.view;
      const r = m.footnoteReferencesFor(view.state, '${n}')[0];
      view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, r.to)));
      view.focus();
      return true;
    })()`);
    const st = await barState('goto-footnote');
    if (st.disabled !== false) return `Go to footnote disabled=${st.disabled} at a reference`;
    if ((await barState('delete-footnote')).disabled !== false) return 'Delete footnote disabled at a reference';
    await cdp.eval(`document.getElementById('goto-footnote').scrollIntoView({ block: 'center' })`);
    await barPress('goto-footnote');
    if (!(await barState('goto-footnote')).focus) return 'focus is not in the editor after Go to footnote';
    await type(cdp, 'Q');
    await sleep(100);
    if (!new RegExp(`\\[\\^${n}\\]: QFootbody`).test(await markdown(cdp))) return 'the character typed after Go to footnote (from the reference) is not at the definition start';
    await cdp.eval(`document.getElementById('goto-footnote').scrollIntoView({ block: 'center' })`);
    await barPress('goto-footnote');
    await type(cdp, 'R');
    await sleep(100);
    const before = await markdown(cdp);
    if (!new RegExp(`R${refAt}`).test(before)) return `the character typed after Go to footnote (from the definition) is not at the reference: ${quote(ut(before))}`;
    await cdp.eval(`document.getElementById('delete-footnote').scrollIntoView({ block: 'center' })`);
    await barPress('delete-footnote');
    const gone = await markdown(cdp);
    if (new RegExp(refAt).test(gone)) return 'a reference or definition is left after Delete footnote';
    if (gone.includes('QFootbody')) return 'the definition text is left after Delete footnote';
    if (!(await barState('delete-footnote')).focus) return 'focus is not in the editor after Delete footnote';
    const pre = await barState('delete-footnote');
    if (pre.disabled !== true) return 'Delete footnote still enabled with no footnote at the caret';
    await press(cdp, 'z', CTRL);
    await sleep(100);
    const back = await markdown(cdp);
    return back === before ? null : `one Ctrl+Z did not restore the footnote: ${diffLine(before, back)}`;
  });

  // BH-01 (A185): Tab / Shift+Tab between table cells with real Chromium key events. A table is
  // inserted through the bar at a fresh line, text typed after each press, and the cell each run
  // landed in read from the Markdown the demo would save. Tab in the last cell adds a row and puts
  // the caret in its first cell (table.js nextCell); Shift+Tab in the first cell is a handled no-op.
  /** Rows of trimmed cell texts of the last table in `md` (delimiter row dropped). @param {string} md */
  const lastTable = (md) => {
    /** @type {string[][]} */ let rows = []; let inTable = false;
    for (const line of md.split('\n')) {
      if (line.startsWith('|')) {
        if (!inTable) { rows = []; inTable = true; }
        if (!/^\|[\s:|-]+\|$/.test(line)) rows.push(line.slice(1, -1).split('|').map((c) => c.trim()));
      } else inTable = false;
    }
    return rows;
  };
  await step('20a table: Tab / Shift+Tab move the caret cell to cell (typed text lands in the expected cell); Tab in the last cell adds a row', async () => {
    await undoStart();
    await cdp.eval(`document.getElementById('insert-table').scrollIntoView({ block: 'center' })`);
    await barPress('insert-table');
    if (!(await barState('insert-table')).focus) return 'focus is not in the editor after inserting the table';
    await press(cdp, 'Tab', SHIFT);
    if (!(await barState('insert-table')).focus) return 'Shift+Tab in the first cell moved the focus out of the editor';
    /** @type {[string, number][]} */
    const seq = [['h1', 0], ['Tab', 0], ['h2', 0], ['Tab', 0], ['h3', 0], ['Tab', 0], ['b1', 0], ['Tab', SHIFT], ['x', 0],
      ['Tab', 0], ['Tab', 0], ['b2', 0], ['Tab', 0], ['b3', 0], ['Tab', 0], ['c1', 0], ['Tab', SHIFT], ['Tab', SHIFT], ['y', 0]];
    for (const [k, mods] of seq) {
      if (k === 'Tab') await press(cdp, 'Tab', mods); else await type(cdp, k);
      await sleep(30);
    }
    await sleep(100);
    const got = lastTable(await markdown(cdp));
    const want = [['h1', 'h2', 'h3x'], ['b1', 'b2y', 'b3'], ['c1', '', '']];
    if (JSON.stringify(got) !== JSON.stringify(want)) return `table cells ${JSON.stringify(got)} (want ${JSON.stringify(want)})`;
    return (await barState('insert-table')).focus ? null : 'focus left the editor';
  });

  // A186: a text selection across cells of two body rows; the bar's Delete row deletes both, one Ctrl+Z restores.
  await step('20a2 table: a selection spanning two body rows, Delete row removes both; one Ctrl+Z restores them', async () => {
    const before = await markdown(cdp);
    const ok = await cdp.eval(`(async () => {
      const { demoState } = await import('${APP}');
      const { TextSelection } = await import('@milkdown/prose/state');
      const view = demoState.editor.view;
      let t = null;
      view.state.doc.descendants((n, p) => { if (n.type.name === 'table') t = { n, p }; return !t || n.type.name !== 'table'; });
      if (!t) return false;
      const cell = (r, c) => { let p = t.p + 1; for (let i = 0; i < r; i++) p += t.n.child(i).nodeSize; p += 1;
        for (let i = 0; i < c; i++) p += t.n.child(r).child(i).nodeSize; return p + 1; };
      view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, cell(1, 1), cell(2, 0))));
      view.focus();
      const sel = view.state.selection;
      return sel.$anchor.parent.type.name === 'table_cell' && sel.$head.parent.type.name === 'table_cell' && sel.anchor !== sel.head;
    })()`);
    if (!ok) return 'no cross-cell selection in the table from step 20a';
    const st = await barState('delete-row');
    if (st.disabled !== false) return `Delete row disabled=${st.disabled} on the spanning selection`;
    await cdp.eval(`document.getElementById('delete-row').scrollIntoView({ block: 'center' })`);
    await barPress('delete-row');
    await sleep(100);
    const got = lastTable(await markdown(cdp));
    if (JSON.stringify(got) !== JSON.stringify([['h1', 'h2', 'h3x']])) return `after Delete row ${JSON.stringify(got)}`;
    await press(cdp, 'z', CTRL);
    await sleep(100);
    const back = await markdown(cdp);
    return back === before ? null : `after Ctrl+Z: ${diffLine(before, back)}`;
  });

  // A187: a real paste of two paragraphs into a body cell of a table inserted through the bar enters
  // as one line in that cell; every saved row keeps the header's column count.
  await step('20a3 table: a paste of two paragraphs into a body cell stays in that cell; every row keeps three columns', async () => {
    await undoStart();
    await cdp.eval(`document.getElementById('insert-table').scrollIntoView({ block: 'center' })`);
    await barPress('insert-table');
    for (let i = 0; i < 3; i++) { await press(cdp, 'Tab', 0); await sleep(30); }
    const err = await pasteVia({ 'text/html': '<p>pa one</p><p>pa two</p>', 'text/plain': 'pa one\n\npa two' }, false);
    if (err) return err;
    // the new table's header is empty, which lastTable would take for the delimiter row: read raw lines
    const md = await markdown(cdp);
    const block = md.split('\n\n').filter((b) => b.startsWith('|')).at(-1) ?? '';
    const rows = block.split('\n').filter((l) => l.startsWith('|')).map((l) => l.slice(1, -1).split('|').map((c) => c.trim()));
    if (rows.length !== 3 || rows.some((r) => r.length !== 3)) return `table rows ${JSON.stringify(rows)}`;
    return rows[2][0] === 'pa one pa two' && rows.flat().filter((c) => c.includes('pa')).length === 1
      ? null : `cells ${JSON.stringify(rows)}`;
  });

  // BH-08 minor (A185): the bar's Name…, Reference… and figure dialogs in real Chromium, as step 4
  // does for the link dialog: Tab / Shift+Tab stay inside and wrap, Escape closes with the Markdown unchanged.
  for (const [n, btn, dialog, setup, want] of /** @type {const} */ ([
    ['20b', 'name-target', 'name-dialog', 'tbl', ['name-ok', 'name-cancel', 'name-input', 'name-cancel', 'name-ok', 'name-input']],
    ['20c', 'insert-ref', 'ref-dialog', 'ref', ['ref-cancel', 'item:smoke-ref', 'ref-cancel', 'item:smoke-ref', 'ref-cancel', 'item:smoke-ref']],
    ['20d', 'insert-figure', 'figure-dialog', 'para', ['figure-caption', 'figure-ok', 'figure-cancel', 'figure-path', 'figure-cancel', 'figure-ok', 'figure-caption', 'figure-path']],
  ])) {
    await step(`${n} insert bar: #${dialog} keeps Tab / Shift+Tab inside, Escape closes it with the Markdown unchanged`, async () => {
      await loadPage(cdp, url);
      if (setup === 'tbl') await xrefCursor('tbl');
      if (setup === 'para') await barCursor(false);
      if (setup === 'ref') {
        await xrefCursor('tbl');
        await cdp.eval(`(async () => { const { demoState } = await import('${APP}'); const m = await import('/@app/src/index.js'); const v = demoState.editor.view; return m.setTableName('smoke-ref')(v.state, v.dispatch); })()`);
        await xrefParagraph();
      }
      await sleep(100);
      const base = await markdown(cdp);
      if ((await barState(btn)).disabled !== false) return `#${btn} disabled`;
      await barPress(btn);
      if (await cdp.eval(`document.getElementById('${dialog}').hidden`)) return 'the dialog did not open';
      if (setup !== 'ref') await type(cdp, 'x');
      /** @type {string[]} */
      const seen = [];
      const focusId = () => cdp.eval(`(() => { const a = document.activeElement; return document.getElementById('${dialog}').contains(a) ? (a.id || 'item:' + a.dataset.name) : 'OUTSIDE:' + (a?.tagName ?? ''); })()`);
      const half = want.length / 2;
      for (let i = 0; i < want.length; i += 1) {
        await press(cdp, 'Tab', i < half ? 0 : SHIFT);
        seen.push(await focusId());
      }
      if (seen.join() !== want.join()) return `focus order ${seen.join(' ')} (want ${want.join(' ')})`;
      await press(cdp, 'Escape');
      await sleep(150);
      if (!(await cdp.eval(`document.getElementById('${dialog}').hidden`))) return 'Escape left the dialog open';
      const md = await markdown(cdp);
      return md === base ? null : `after Escape ${diffLine(base, md)}`;
    });
  }

  console.log(skipped ? `${passed} passed, ${failed} failed, ${skipped} skipped` : `${passed} passed, ${failed} failed`);
  return failed === 0 && skipped === 0 ? 0 : 1;
}

const timer = setTimeout(async () => {
  console.log('FAIL overall timeout (240 s)');
  await cleanup();
  process.exit(1);
}, OVERALL_MS);
for (const sig of /** @type {const} */ (['SIGINT', 'SIGTERM'])) {
  process.on(sig, async () => { await cleanup(); process.exit(1); });
}
for (const ev of /** @type {const} */ (['uncaughtException', 'unhandledRejection'])) {
  process.on(ev, async (err) => {
    console.log(`FAIL harness (${ev}): ${err instanceof Error ? err.message : String(err)}`);
    await cleanup();
    process.exit(1);
  });
}

let code = 1;
try {
  code = await main();
} catch (err) {
  console.log(`FAIL harness: ${err instanceof Error ? err.message : String(err)}`);
  code = 1;
} finally {
  clearTimeout(timer);
  await cleanup();
}
process.exit(code);
