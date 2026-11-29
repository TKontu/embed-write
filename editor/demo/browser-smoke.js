#!/usr/bin/env node
// @ts-check
// ED-04 / FM-01 / FM-02 thin-demo residual: drive the demo's keyboard paths in a real headless
// Chromium over the DevTools protocol (Node's built-in WebSocket; no new dependency) and print
// one PASS/FAIL line per step. Developer tool, run by `npm run smoke:browser`; NOT part of
// `npm test` (CI has no browser). Local only (I9): the page and DevTools are on 127.0.0.1.
// Markdown is read the way the page exposes it: app.js's exported `demoState.editor.getMarkdown()`
// (the same call its Save button sends). Samples are a temp copy of examples/demo.
import { spawn } from 'node:child_process';
import { cpSync, existsSync, mkdtempSync, readdirSync, rmSync } from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { join } from 'node:path';
import { DEFAULT_DIR, startServer } from './server.js';

const OVERALL_MS = 120_000;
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
  if (chrome && chrome.exitCode === null && chrome.signalCode === null) {
    const exited = new Promise((r) => chrome.once('exit', r));
    chrome.kill('SIGTERM');
    await Promise.race([exited, sleep(3000)]);
    if (chrome.exitCode === null && chrome.signalCode === null) {
      chrome.kill('SIGKILL');
      await Promise.race([exited, sleep(2000)]);
    }
  }
  try { await res.server?.close(); } catch { /* closed */ }
  for (const dir of [res.profile, res.samples]) {
    if (dir) try { rmSync(dir, { recursive: true, force: true }); } catch { /* best effort */ }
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
  const chrome = spawn(bin, args, { stdio: ['ignore', 'ignore', 'pipe'] });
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
  End: { code: 'End', vk: 35 },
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

const MD = `(async () => (await import('/@app/demo/app.js')).demoState.editor.getMarkdown())()`;

/** @param {Cdp} cdp */
async function markdown(cdp) { return /** @type {string} */ (await cdp.eval(MD)); }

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

async function main() {
  const bin = findChrome();
  if (!bin) {
    console.log('SKIPPED: no Chromium found');
    return 2;
  }
  res.samples = mkdtempSync(join(tmpdir(), 'smoke-samples-'));
  cpSync(DEFAULT_DIR, res.samples, { recursive: true });
  res.profile = mkdtempSync(join(tmpdir(), 'smoke-chrome-'));
  const corrections = join(res.samples, '.corrections');
  res.server = await startServer({ dir: res.samples, port: 0, correctionsDir: corrections,
    sectionCorrectionsDir: join(res.samples, '.section-corrections') });
  const pageUrl = res.server.url;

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

  let passed = 0;
  let failed = 0;
  /** @param {string} name @param {() => Promise<string | null>} body  null = pass, string = observed */
  const step = async (name, body) => {
    let problem;
    try { problem = await body(); } catch (err) { problem = `error: ${err instanceof Error ? err.message : String(err)}`; }
    if (problem === null) { passed += 1; console.log(`PASS ${name}`); } else { failed += 1; console.log(`FAIL ${name} — observed: ${problem}`); }
  };
  const url = `${pageUrl}`;
  const fresh = async () => { await loadPage(cdp, url); return markdown(cdp); };

  await step('1 load: sample loads with no console error', async () => {
    errors.length = 0;
    const md = await fresh();
    await sleep(300);
    // app.js probes optional per-sample files and treats 404 as "none" (load()); Chromium logs
    // each such 404 as a network error. Those are listed, not failed; anything else fails.
    const optional = /Failed to load resource: .*404.* http:\/\/127\.0\.0\.1:\d+\/api\/(sections|moves|support|register)\//;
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

  await step('5 Ctrl+Shift+M switches rich -> source -> rich', async () => {
    const base = await fresh();
    const isSource = () => cdp.eval(`(async () => (await import('/@app/demo/app.js')).demoState.editor.isSourceView())()`);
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

  console.log(`${passed} passed, ${failed} failed`);
  return failed === 0 ? 0 : 1;
}

const timer = setTimeout(async () => {
  console.log('FAIL overall timeout (120 s)');
  await cleanup();
  process.exit(1);
}, OVERALL_MS);
for (const sig of /** @type {const} */ (['SIGINT', 'SIGTERM'])) {
  process.on(sig, async () => { await cleanup(); process.exit(1); });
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
