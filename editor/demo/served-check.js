#!/usr/bin/env node
// @ts-check
// DE-12 blank-page fix (R313/A139): check a page AS THE REVIEW SERVER SERVES IT (never file://) in headless
// Chromium over the DevTools protocol and fail on a blank page. `npm run smoke:served -- URL [--shots DIR]
// [--prefix NAME] [--min-text N] [--block N [--block-prefix NAME]] [--scheme light|dark]`. Per viewport (1280 by 900, 1366 by 768), after the load and the page's own
// scroll to the first suggestion: the page's status line says it loaded; no uncaught exception and no console
// error; the rendered text (document.body.innerText) is at least N characters (default 10,000); a grid of
// points over the window hits painted text; a zone band, an epistemic highlight, both legends and the first ◆
// lie wholly inside innerWidth by innerHeight (DE-12's getBoundingClientRect check), as does DE-11's one-line banner (DE-13); and the viewport
// screenshot (Page.captureScreenshot, what the window shows) is not a blank image. Counts only, no text.
// DE-15: `--block N` then scrolls the editor's N-th top-level block (0-based) to the window's middle, notes
// its zone band and highlight counts and saves `NAME-WxH.png` (NAME from --block-prefix, default block-N).
// DE-19: with `--open-order` it first clicks that block's out-of-order mark and reports orderMarks/orderOpen.
// DE-17: `--scheme light|dark` emulates prefers-color-scheme (Emulation.setEmulatedMedia) before each load
// and puts the scheme in the saved file names (NAME-SCHEME-WxH.png).
// Why not `chrome --headless --screenshot URL`: that capture of a window scrolled on load is shifted by the
// scroll offset, so a page that opens scrolled 8,563 px down (DE-12) comes out wholly white although it renders;
// a page at scroll 0 (DE-11) is unaffected. Use this check, or browser-smoke.js's P11, for first-screen shots.
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

export const VIEWPORTS = [[1280, 900], [1366, 768]];
/** A blank 1280 by 900 PNG is about 5 KB; the rendered first screen is over 200 KB. */
export const MIN_SHOT_BYTES = 20_000;

/**
 * The failures of one viewport's measurements; empty when the served page rendered.
 * @param {{ loaded: boolean, exceptions: number, consoleErrors: number, textLength: number, textHits: number,
 *   points: number, bands: number, highlights: number, legends: number, legendsIn: number, mark: boolean,
 *   banner: boolean,
 *   shotBytes: number }} m
 * @param {number} [minText]
 * @returns {string[]}
 */
export function servedFailures(m, minText = 10_000) {
  const out = [];
  if (!m.loaded) out.push('the status line never said the page loaded');
  if (m.exceptions > 0) out.push(`${m.exceptions} uncaught exception(s)`);
  if (m.consoleErrors > 0) out.push(`${m.consoleErrors} console error(s)`);
  if (m.textLength < minText) out.push(`rendered text ${m.textLength} characters, want at least ${minText}`);
  if (m.textHits < Math.ceil(m.points / 4)) out.push(`${m.textHits} of ${m.points} window points hit painted text`);
  if (m.bands < 1) out.push('no zone band wholly in view');
  if (m.highlights < 1) out.push('no epistemic highlight wholly in view');
  if (m.legends !== 2 || m.legendsIn !== 2) out.push(`legends in view ${m.legendsIn} of ${m.legends}`);
  if (!m.mark) out.push('the first ◆ is not in view');
  if (!m.banner) out.push('the one-line banner is not in view');
  if (m.shotBytes < MIN_SHOT_BYTES) out.push(`screenshot ${m.shotBytes} bytes: a blank image`);
  return out;
}

/** The in-page measurement (no text leaves the page, only counts). */
const MEASURE = `(() => {
  const W = innerWidth, H = innerHeight;
  const head = Math.max(document.querySelector('.bar')?.getBoundingClientRect().bottom ?? 0,
    document.querySelector('.char-legends')?.getBoundingClientRect().bottom ?? 0);
  const inside = (e, below) => { const b = e.getBoundingClientRect();
    return b.width > 0 && b.height > 0 && b.left >= 0 && b.right <= W && b.bottom <= H && b.top >= (below ? head : 0); };
  const all = (sel) => [...document.querySelectorAll(sel)];
  const first = all('#editor .placement-mark').find((m) => / 1 of /.test(m.getAttribute('aria-label') ?? ''));
  const legends = all('.char-legend');
  let points = 0, textHits = 0;
  for (let y = head + 20; y < H - 10; y += 60) for (let x = 120; x < W * 0.65; x += 120) {
    points++;
    const r = document.caretRangeFromPoint?.(x, y);
    if (r && r.startContainer.nodeType === 3 && /\\S/.test(r.startContainer.textContent ?? '')) textHits++;
  }
  return { loaded: /^Loaded /.test(document.getElementById('status')?.textContent ?? ''),
    textLength: document.body?.innerText.length ?? 0, points, textHits, scrollY: Math.round(scrollY),
    bands: all('#editor .ProseMirror .zone-band').filter((e) => inside(e, true)).length,
    highlights: all('#editor .ProseMirror .ep-hl').filter((e) => inside(e, true)).length,
    legends: legends.length, legendsIn: legends.filter((e) => inside(e, false)).length,
    mark: !!first && inside(first, true),
    banner: (() => { const e = document.querySelector('#placement-limits .placement-banner-line'); return !!e && inside(e, false); })() };
})()`;

function findChrome() {
  if (process.env.CHROME_BIN) return existsSync(process.env.CHROME_BIN) ? process.env.CHROME_BIN : null;
  const base = join(homedir(), '.cache', 'ms-playwright');
  if (!existsSync(base)) return null;
  return readdirSync(base).map((d) => /^chromium-(\d+)$/.exec(d)).filter((m) => m !== null)
    .map((m) => ({ rev: Number(m[1]), bin: join(base, m[0], 'chrome-linux', 'chrome') }))
    .filter((c) => existsSync(c.bin)).sort((a, b) => b.rev - a.rev)[0]?.bin ?? null;
}

/**
 * DE-17: the `--scheme` value, or null when absent. Caller: main below.
 * @param {string[]} argv @returns {'light' | 'dark' | null}
 */
export function schemeOption(argv) {
  const k = argv.indexOf('--scheme');
  if (k < 0) return null;
  const v = argv[k + 1];
  if (v !== 'light' && v !== 'dark') throw new Error('usage: --scheme light|dark');
  return v;
}
/** DE-17: the DevTools Emulation.setEmulatedMedia parameters for a scheme. Caller: main below. @param {'light' | 'dark'} scheme */
export function schemeMedia(scheme) {
  return { media: '', features: [{ name: 'prefers-color-scheme', value: scheme }] };
}
/** DE-17: a saved screenshot's file name. Caller: main below. @param {string} prefix @param {string | null} scheme @param {number} w @param {number} h */
export function shotName(prefix, scheme, w, h) {
  return `${prefix}${scheme ? `-${scheme}` : ''}-${w}x${h}.png`;
}

const sleep = (/** @type {number} */ ms) => new Promise((r) => setTimeout(r, ms));
/** @param {string} flag */
const argValue = (flag) => { const k = process.argv.indexOf(flag); return k >= 0 ? process.argv[k + 1] : undefined; };

async function main() {
  const url = process.argv[2];
  if (!url || !/^https?:\/\//.test(url)) { console.error('usage: node demo/served-check.js http://HOST:PORT/p/PAGE [--shots DIR] [--prefix NAME] [--min-text N] [--block N [--block-prefix NAME] [--open-order]] [--scheme light|dark]'); return 2; }
  const bin = findChrome();
  if (!bin) { console.error('served-check: no Chromium (set CHROME_BIN or install Playwright\'s chromium)'); return 2; }
  const shots = argValue('--shots'), prefix = argValue('--prefix') ?? 'first-screen';
  const minText = Number(argValue('--min-text') ?? 10_000);
  /** @type {'light' | 'dark' | null} */
  let scheme;
  try { scheme = schemeOption(process.argv); } catch (err) { console.error(`served-check: ${/** @type {Error} */ (err).message}`); return 2; }
  const profile = mkdtempSync(join(tmpdir(), 'served-check-'));
  const chrome = spawn(bin, ['--headless=new', '--no-sandbox', '--remote-debugging-port=0', '--remote-debugging-address=127.0.0.1',
    `--user-data-dir=${profile}`, '--no-first-run', '--disable-extensions', '--disable-background-networking',
    '--disable-sync', '--disable-component-update', 'about:blank'], { stdio: ['ignore', 'ignore', 'pipe'], detached: true });
  let failed = 0;
  try {
    const port = await new Promise((ok, bad) => {
      let err = '';
      chrome.stderr?.on('data', (d) => { err += d; const m = /DevTools listening on ws:\/\/127\.0\.0\.1:(\d+)\//.exec(err); if (m) ok(m[1]); });
      chrome.once('exit', (c) => bad(new Error(`Chromium exited (${c})`)));
    });
    const target = (await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()).find((/** @type {any} */ t) => t.type === 'page');
    const ws = new WebSocket(target.webSocketDebuggerUrl);
    await new Promise((ok) => ws.addEventListener('open', ok, { once: true }));
    let id = 0;
    /** @type {Map<number, (v: any) => void>} */
    const pending = new Map();
    const counts = { exceptions: 0, consoleErrors: 0 };
    let loadFired = false;
    ws.addEventListener('message', (ev) => {
      const m = JSON.parse(String(ev.data));
      if (m.id !== undefined) { pending.get(m.id)?.(m); pending.delete(m.id); return; }
      if (m.method === 'Runtime.exceptionThrown') counts.exceptions++;
      else if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error') counts.consoleErrors++;
      else if (m.method === 'Log.entryAdded' && m.params.entry.level === 'error') counts.consoleErrors++;
      else if (m.method === 'Page.loadEventFired') loadFired = true;
    });
    /** @param {string} method @param {any} [params] @returns {Promise<any>} */
    const send = (method, params = {}) => new Promise((ok, bad) => {
      const n = ++id;
      pending.set(n, (msg) => (msg.error ? bad(new Error(`${method}: ${msg.error.message}`)) : ok(msg.result)));
      ws.send(JSON.stringify({ id: n, method, params }));
    });
    await send('Runtime.enable'); await send('Log.enable'); await send('Page.enable');
    if (scheme) await send('Emulation.setEmulatedMedia', schemeMedia(scheme));
    for (const [w, h] of VIEWPORTS) {
      counts.exceptions = 0; counts.consoleErrors = 0; loadFired = false;
      await send('Emulation.setDeviceMetricsOverride', { width: w, height: h, deviceScaleFactor: 1, mobile: false });
      await send('Page.navigate', { url });
      /** @type {any} */
      let m = null;
      for (const end = Date.now() + 90_000; Date.now() < end;) {
        await sleep(500);
        if (!loadFired) continue;
        m = (await send('Runtime.evaluate', { expression: MEASURE, returnByValue: true })).result.value;
        if (m.loaded) break;
      }
      await sleep(800);
      m = (await send('Runtime.evaluate', { expression: MEASURE, returnByValue: true })).result.value;
      const png = Buffer.from((await send('Page.captureScreenshot', { format: 'png' })).data, 'base64');
      if (shots) {
        mkdirSync(resolve(shots), { recursive: true });
        const file = join(resolve(shots), shotName(prefix, scheme, w, h));
        writeFileSync(file, png);
        console.log(`NOTE ${w}x${h}: screenshot ${file}`);
      }
      const block = argValue('--block');
      if (block !== undefined && shots) {
        const at = (await send('Runtime.evaluate', { returnByValue: true, expression: `(() => {
          const b = document.querySelectorAll('#editor .ProseMirror > *')[${Number(block)}];
          if (!b) return null; b.scrollIntoView({ block: 'center' });
          const mark = ${process.argv.includes('--open-order')} ? b.querySelector('.order-mark button') : null;
          if (mark) mark.click();
          return { bands: b.querySelectorAll('.zone-band').length, highlights: b.querySelectorAll('.ep-hl').length,
            ...(${process.argv.includes('--open-order')} ? { orderMarks: b.querySelectorAll('.order-mark').length,
              orderOpen: Boolean(b.querySelector('.order-note:not([hidden])')) } : {}) };
        })()` })).result.value;
        await sleep(500);
        const shot = Buffer.from((await send('Page.captureScreenshot', { format: 'png' })).data, 'base64');
        const file = join(resolve(shots), shotName(argValue('--block-prefix') ?? `block-${block}`, scheme, w, h));
        writeFileSync(file, shot);
        console.log(`NOTE ${w}x${h}: block ${block} ${JSON.stringify(at)}, screenshot ${file}`);
      }
      const all = { ...m, ...counts, shotBytes: png.length };
      console.log(`NOTE ${w}x${h}${scheme ? ` ${scheme}` : ''}: ${JSON.stringify(all)}`);
      const out = servedFailures(all, minText);
      if (out.length) { failed++; console.log(`FAIL ${w}x${h} served page rendered: ${out.join('; ')}`); }
      else console.log(`PASS ${w}x${h} served page rendered (text, bands, highlight, legends, first ◆, banner, no console error)`);
    }
    ws.close();
  } finally {
    try { if (chrome.pid) process.kill(-chrome.pid, 'SIGKILL'); } catch { /* gone */ }
    await sleep(300);
    rmSync(profile, { recursive: true, force: true, maxRetries: 5 });
  }
  console.log(failed ? `served-check: ${failed} viewport(s) failed` : 'served-check: all viewports passed');
  return failed ? 1 : 0;
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  process.exitCode = await main();
}
