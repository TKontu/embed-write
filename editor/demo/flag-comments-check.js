#!/usr/bin/env node
// @ts-check
// FL-02 (R313/A203): headless check of the review-comment page AS THE REVIEW SERVER SERVES IT, modelled on
// served-check.js (DevTools protocol, Playwright's Chromium, no new dependency).
// `node demo/flag-comments-check.js http://127.0.0.1:PORT/p/PAGE [--shots DIR] [--items 30]`
// For each scheme (light, dark; prefers-color-scheme emulated) and viewport (1280x900, 1366x768): N highlights,
// N cards, N connectors; each connector starts on its highlight's last line box and ends on its card's left edge;
// no two cards overlap; no card sits above its highlight, and the cards that were pushed down keep document order;
// a click on a card and a click on a highlight each focus both (and bring the other into view); Tab reaches card
// buttons and the focused button has a visible outline; WCAG 2 contrast of every text/background pair and of the
// highlight and focused highlight against the paper. Then, once (light, 1280x900): an answer saves through
// /api/answer/<page> and is restored on reload; all N answered gives the end state; under 900 px the cards fall
// below their paragraph and the connectors are hidden. Saves screenshots (top, focused card, pushed cards, end
// state). Counts and ratios only, no page text leaves the page. The check WRITES answers to the served root: run it
// against a private root only, and delete that root's answers.json and history/ afterwards.
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

export const VIEWPORTS = [[1280, 900], [1366, 768]];
export const SCHEMES = /** @type {const} */ (['light', 'dark']);
export const TEXT_MIN = 7, HL_MIN = { light: 1.3, dark: 2.0 };

/** WCAG 2 relative luminance of 'rgb(r, g, b)' / 'rgba(...)'. @param {string} css */
export function luminance(css) {
  const m = /rgba?\(([^)]+)\)/.exec(css);
  if (!m) throw new Error(`colour ${css}`);
  const [r, g, b] = m[1].split(',').slice(0, 3).map((v) => Number(v) / 255)
    .map((c) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4));
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}
/** @param {string} a @param {string} b */
export function ratio(a, b) {
  const [x, y] = [luminance(a), luminance(b)].sort((p, q) => q - p);
  return Math.round(((x + 0.05) / (y + 0.05)) * 100) / 100;
}

/** The failures of one scheme/viewport's measurements. @param {any} m @param {number} n @param {'light'|'dark'} scheme */
export function failures(m, n, scheme) {
  const out = [];
  if (m.exceptions > 0 || m.consoleErrors > 0) out.push(`${m.exceptions} exception(s), ${m.consoleErrors} console error(s)`);
  if (m.highlights !== n || m.cards !== n || m.connectors !== n) out.push(`highlights ${m.highlights}, cards ${m.cards}, connectors ${m.connectors}; want ${n}`);
  if (m.connectorOnHighlight !== n) out.push(`${m.connectorOnHighlight} of ${n} connectors start on their highlight`);
  if (m.connectorOnCard !== n) out.push(`${m.connectorOnCard} of ${n} connectors end on their card`);
  if (m.overlaps > 0) out.push(`${m.overlaps} card overlap(s)`);
  if (m.above > 0) out.push(`${m.above} card(s) above their highlight`);
  if (!m.orderKept) out.push('cards out of document order');
  if (!m.clickCard || !m.clickHighlight) out.push(`click focus: card ${m.clickCard}, highlight ${m.clickHighlight}`);
  if (!m.tabReachesButton || !m.focusVisible) out.push(`keyboard: tab ${m.tabReachesButton}, outline ${m.focusVisible}`);
  for (const [k, v] of Object.entries(m.contrast.text)) if (/** @type {number} */ (v) < TEXT_MIN) out.push(`text contrast ${k} ${v} < ${TEXT_MIN}`);
  for (const [k, v] of Object.entries(m.contrast.fill)) if (/** @type {number} */ (v) < HL_MIN[scheme]) out.push(`fill ${k} ${v} < ${HL_MIN[scheme]}`);
  if (m.contrast.ring < 3 || m.contrast.edge < 3) out.push(`ring ${m.contrast.ring} or edge ${m.contrast.edge} < 3`);
  return out;
}

const MEASURE = `(() => {
  const hl = [...document.querySelectorAll('#doc .hl')], cards = [...document.querySelectorAll('#margin .card')];
  const paths = [...document.querySelectorAll('#lines path')], w = document.getElementById('wrap').getBoundingClientRect();
  let onHl = 0, onCard = 0, overlaps = 0, above = 0, pushed = 0, orderKept = true, firstPushed = null;
  const byId = Object.fromEntries(cards.map((c) => [c.dataset.item, c]));
  hl.forEach((h, k) => {
    const id = h.dataset.item, c = byId[id], p = paths[k];
    const pts = (p.getAttribute('d') || '').match(/-?[0-9.]+/g)?.map(Number) || [];
    const rs = [...h.getClientRects()], r = rs[rs.length - 1], cb = c.getBoundingClientRect();
    const x1 = pts[0] + w.left, y1 = pts[1] + w.top, x2 = pts[4] + w.left, y2 = pts[5] + w.top;
    if (x1 >= r.left - 1 && x1 <= r.right + 1 && y1 >= r.top - 1 && y1 <= r.bottom + 1) onHl++;
    if (Math.abs(x2 - cb.left) <= 1.5 && y2 >= cb.top && y2 <= cb.bottom) onCard++;
    const first = h.getClientRects()[0];
    if (cb.top < first.top - 7) above++;
    if (cb.top > first.top - 6 + 1) { pushed++; if (firstPushed === null) firstPushed = k; }
  });
  const order = hl.map((h) => byId[h.dataset.item]);
  for (let k = 1; k < order.length; k++) {
    const a = order[k - 1].getBoundingClientRect(), b = order[k].getBoundingClientRect();
    if (b.top < a.top) orderKept = false;
  }
  for (let i = 0; i < cards.length; i++) for (let j = i + 1; j < cards.length; j++) {
    const a = cards[i].getBoundingClientRect(), b = cards[j].getBoundingClientRect();
    if (a.top < b.bottom && b.top < a.bottom && a.left < b.right && b.left < a.right) overlaps++;
  }
  return { highlights: hl.length, cards: cards.length, connectors: paths.length, connectorOnHighlight: onHl,
    connectorOnCard: onCard, overlaps, above, pushed, orderKept, firstPushed };
})()`;

const COLOURS = `(() => {
  const cs = (e) => getComputedStyle(e), doc = document.getElementById('doc'), card = document.querySelector('.card');
  const hl = document.querySelector('.hl'), bar = document.getElementById('bar'), btn = card.querySelector('button');
  const v = (name) => { const t = document.createElement('span'); t.style.color = 'var(' + name + ')'; document.body.append(t);
    const c = cs(t).color; t.remove(); return c; };
  return { text: cs(doc).color, paper: cs(doc).backgroundColor, page: cs(document.body).backgroundColor,
    card: cs(card).backgroundColor, bar: cs(bar).backgroundColor, btn: cs(btn).backgroundColor, btnText: cs(btn).color,
    muted: cs(card.querySelector('.who')).color, status: cs(document.getElementById('status')).color,
    hl: v('--hl'), hlFocus: v('--hl-focus'), ring: v('--hl-ring'), btnOn: v('--btn-on'), btnOnText: v('--btn-on-text'),
    gap: v('--gap'), edge: v('--hl-edge') };
})()`;

/** @param {any} c */
export function contrast(c) {
  return {
    text: { paper: ratio(c.text, c.paper), card: ratio(c.text, c.card), highlight: ratio(c.text, c.hl),
      focusedHighlight: ratio(c.text, c.hlFocus), bar: ratio(c.text, c.bar), button: ratio(c.btnText, c.btn),
      pressedButton: ratio(c.btnOnText, c.btnOn), mutedOnCard: ratio(c.muted, c.card), statusOnBar: ratio(c.status, c.bar),
      gapMark: ratio(c.gap, c.paper), pageText: ratio(c.text, c.page) },
    fill: { highlight: ratio(c.hl, c.paper), focusedHighlight: ratio(c.hlFocus, c.paper) },
    ring: ratio(c.ring, c.paper), edge: ratio(c.edge, c.paper),
  };
}

function findChrome() {
  if (process.env.CHROME_BIN) return existsSync(process.env.CHROME_BIN) ? process.env.CHROME_BIN : null;
  const base = join(homedir(), '.cache', 'ms-playwright');
  if (!existsSync(base)) return null;
  return readdirSync(base).map((d) => /^chromium-(\d+)$/.exec(d)).filter((m) => m !== null)
    .map((m) => ({ rev: Number(m[1]), bin: join(base, m[0], 'chrome-linux', 'chrome') }))
    .filter((c) => existsSync(c.bin)).sort((a, b) => b.rev - a.rev)[0]?.bin ?? null;
}
const sleep = (/** @type {number} */ ms) => new Promise((r) => setTimeout(r, ms));
/** @param {string} flag */
const argValue = (flag) => { const k = process.argv.indexOf(flag); return k >= 0 ? process.argv[k + 1] : undefined; };

async function main() {
  const url = process.argv[2];
  if (!url || !/^https?:\/\//.test(url)) { console.error('usage: node demo/flag-comments-check.js http://HOST:PORT/p/PAGE [--shots DIR] [--items N]'); return 2; }
  const bin = findChrome();
  if (!bin) { console.error('flag-comments-check: no Chromium'); return 2; }
  const shots = argValue('--shots'), n = Number(argValue('--items') ?? 30);
  const profile = mkdtempSync(join(tmpdir(), 'flag-comments-check-'));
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
      const k = ++id;
      pending.set(k, (msg) => (msg.error ? bad(new Error(`${method}: ${msg.error.message}`)) : ok(msg.result)));
      ws.send(JSON.stringify({ id: k, method, params }));
    });
    /** @param {string} expression */
    const evaluate = async (expression) => (await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true })).result.value;
    /** @param {string} name */
    const shot = async (name) => {
      if (!shots) return;
      mkdirSync(resolve(shots), { recursive: true });
      const file = join(resolve(shots), `${name}.png`);
      writeFileSync(file, Buffer.from((await send('Page.captureScreenshot', { format: 'png' })).data, 'base64'));
      console.log(`NOTE screenshot ${file}`);
    };
    const load = async () => {
      loadFired = false;
      await send('Page.navigate', { url });
      for (const end = Date.now() + 60_000; Date.now() < end;) {
        await sleep(300);
        if (loadFired && await evaluate(`/^(Ready|Saved answers restored)/.test(document.getElementById('status').textContent)`)) break;
      }
      await sleep(500);
    };
    /** @param {string} key @param {boolean} [shift] */
    const press = async (key, shift = false) => {
      const code = { Tab: 9 }[key] ?? 0;
      await send('Input.dispatchKeyEvent', { type: 'keyDown', key, code: key, windowsVirtualKeyCode: code, modifiers: shift ? 8 : 0 });
      await send('Input.dispatchKeyEvent', { type: 'keyUp', key, code: key, windowsVirtualKeyCode: code, modifiers: shift ? 8 : 0 });
    };
    /** @param {string} sel */
    const clickAt = async (sel) => {
      const p = await evaluate(`(() => { const e = ${sel}; e.scrollIntoView({block:'center'}); const r = e.getClientRects()[0];
        return { x: r.left + Math.min(r.width / 2, 12), y: r.top + r.height / 2 }; })()`);
      await sleep(150);
      for (const type of ['mousePressed', 'mouseReleased']) await send('Input.dispatchMouseEvent', { type, x: p.x, y: p.y, button: 'left', clickCount: 1 });
      await sleep(400);
    };
    await send('Runtime.enable'); await send('Log.enable'); await send('Page.enable');
    for (const scheme of SCHEMES) {
      await send('Emulation.setEmulatedMedia', { media: '', features: [{ name: 'prefers-color-scheme', value: scheme }] });
      for (const [w, h] of VIEWPORTS) {
        const tag = `${scheme}-${w}x${h}`;
        counts.exceptions = 0; counts.consoleErrors = 0;
        await send('Emulation.setDeviceMetricsOverride', { width: w, height: h, deviceScaleFactor: 1, mobile: false });
        await load();
        await shot(`top-${tag}`);
        const m = await evaluate(MEASURE);
        const colours = await evaluate(COLOURS);
        m.contrast = contrast(colours);
        // pushed cards: scroll the first pushed card's highlight to the middle
        if (m.firstPushed !== null) {
          await evaluate(`document.querySelectorAll('#doc .hl')[${m.firstPushed}].scrollIntoView({block:'center'})`);
          await sleep(300);
          await shot(`pushed-${tag}`);
        }
        // click a card (the 10th): both focused, its highlight in view
        await clickAt(`document.querySelectorAll('#margin .card')[9].querySelector('.comment')`);
        m.clickCard = await evaluate(`(() => { const c = document.querySelectorAll('#margin .card')[9], hl = document.querySelector('.hl[data-item="' + c.dataset.item + '"]');
          const r = hl.getBoundingClientRect(); return c.classList.contains('focus') && hl.classList.contains('focus') && r.top >= 0 && r.bottom <= innerHeight
            && document.querySelectorAll('.card.focus').length === 1 && document.querySelectorAll('.hl.focus').length === 1; })()`);
        await shot(`focused-${tag}`);
        await clickAt(`document.querySelectorAll('#doc .hl')[${n - 3}]`);
        m.clickHighlight = await evaluate(`(() => { const hl = document.querySelectorAll('#doc .hl')[${n - 3}], c = document.querySelector('.card[data-item="' + hl.dataset.item + '"]');
          const r = c.getBoundingClientRect(); return c.classList.contains('focus') && hl.classList.contains('focus') && r.top >= 0 && r.bottom <= innerHeight
            && document.querySelectorAll('.card.focus').length === 1; })()`);
        // keyboard: from the top, Tab until a card button has focus
        await evaluate(`(document.activeElement && document.activeElement.blur(), scrollTo(0, 0), document.body.focus())`);
        let reached = false;
        for (let k = 0; k < 6 && !reached; k++) {
          await press('Tab');
          reached = await evaluate(`!!document.activeElement?.closest?.('.card') && document.activeElement.tagName === 'BUTTON'`);
        }
        m.tabReachesButton = reached && await evaluate(`document.activeElement.closest('.card').classList.contains('focus')`);
        m.focusVisible = reached && await evaluate(`(() => { const s = getComputedStyle(document.activeElement); return s.outlineStyle !== 'none' && parseFloat(s.outlineWidth) >= 2; })()`);
        m.buttons = await evaluate(`[...document.querySelectorAll('.card button')].filter((b) => b.tabIndex >= 0 && !b.disabled).length`);
        if (m.buttons !== 3 * n) { m.tabReachesButton = false; }
        Object.assign(m, counts);
        console.log(`NOTE ${tag}: ${JSON.stringify(m)}`);
        const out = failures(m, n, scheme);
        if (out.length) { failed++; console.log(`FAIL ${tag}: ${out.join('; ')}`); }
        else console.log(`PASS ${tag}: ${n} highlights, cards and connectors; connectors on their highlights; no overlap; ${m.pushed} pushed in order; click and keyboard focus; contrast`);
      }
    }
    // save, restore, end state, narrow (light, 1280x900); then the end state in dark too
    await send('Emulation.setEmulatedMedia', { media: '', features: [{ name: 'prefers-color-scheme', value: 'light' }] });
    await send('Emulation.setDeviceMetricsOverride', { width: 1280, height: 900, deviceScaleFactor: 1, mobile: false });
    await load();
    await clickAt(`document.querySelectorAll('#margin .card')[0].querySelectorAll('button')[0]`);
    await sleep(800);
    const saved = await evaluate(`document.getElementById('status').textContent`);
    const stored = await (await fetch(url.replace('/p/', '/api/answer/'))).json();
    await load();
    const restored = await evaluate(`(() => ({ status: /^Saved answers restored/.test(document.getElementById('status').textContent),
      pressed: document.querySelectorAll('#margin .card')[0].querySelectorAll('button')[0].getAttribute('aria-pressed') === 'true' }))()`);
    const saveOk = /Saved · 1 of/.test(saved) && stored && Object.keys(stored.marks || {}).length === 1 && restored.status && restored.pressed;
    console.log(`${saveOk ? 'PASS' : 'FAIL'} save and restore: status after click ${/Saved · 1 of/.test(saved)}, stored marks ${Object.keys(stored?.marks || {}).length}, restored ${JSON.stringify(restored)}`);
    if (!saveOk) failed++;
    for (let k = 0; k < n; k++) {
      await evaluate(`document.querySelectorAll('#margin .card')[${k}].querySelectorAll('button')[${k % 3}].click()`);
      await sleep(60);
    }
    await sleep(1200);
    const end = await evaluate(`(() => ({ status: document.getElementById('status').textContent, end: document.getElementById('end').textContent }))()`);
    const done = `All ${n} answered. You are done and can close this page; you can still change an answer.`;
    const endOk = end.status === done && end.end === done;
    console.log(`${endOk ? 'PASS' : 'FAIL'} end state: status and closing line say all ${n} answered`);
    if (!endOk) failed++;
    await evaluate(`scrollTo(0, document.body.scrollHeight)`); await sleep(300);
    await shot('end-light-1280x900');
    await evaluate(`scrollTo(0, 0)`); await sleep(300);
    await shot('end-top-light-1280x900');
    for (const [w, h] of VIEWPORTS) {
      await send('Emulation.setEmulatedMedia', { media: '', features: [{ name: 'prefers-color-scheme', value: 'dark' }] });
      await send('Emulation.setDeviceMetricsOverride', { width: w, height: h, deviceScaleFactor: 1, mobile: false });
      await load();
      await evaluate(`scrollTo(0, document.body.scrollHeight)`); await sleep(300);
      await shot(`end-dark-${w}x${h}`);
    }
    await send('Emulation.setEmulatedMedia', { media: '', features: [{ name: 'prefers-color-scheme', value: 'light' }] });
    await send('Emulation.setDeviceMetricsOverride', { width: 800, height: 900, deviceScaleFactor: 1, mobile: false });
    await load();
    const narrow = await evaluate(`(() => ({ inDoc: document.querySelectorAll('#doc .card').length,
      lines: getComputedStyle(document.getElementById('lines')).display === 'none',
      below: [...document.querySelectorAll('#doc .card')].every((c) => { let p = c.previousElementSibling; while (p && p.classList.contains('card')) p = p.previousElementSibling;
        return p && p.querySelector('.hl[data-item="' + c.dataset.item + '"]'); }),
      overflow: document.documentElement.scrollWidth > innerWidth }))()`);
    const narrowOk = narrow.inDoc === n && narrow.lines && narrow.below && !narrow.overflow;
    console.log(`${narrowOk ? 'PASS' : 'FAIL'} 800 px: ${JSON.stringify(narrow)}`);
    if (!narrowOk) failed++;
    await shot('narrow-light-800x900');
    ws.close();
  } finally {
    try { if (chrome.pid) process.kill(-chrome.pid, 'SIGKILL'); } catch { /* gone */ }
    await sleep(300);
    rmSync(profile, { recursive: true, force: true, maxRetries: 5 });
  }
  console.log(failed ? `flag-comments-check: ${failed} check(s) failed` : 'flag-comments-check: all checks passed');
  return failed ? 1 : 0;
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  process.exitCode = await main();
}
