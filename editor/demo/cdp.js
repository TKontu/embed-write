// @ts-check
// Chromium-over-DevTools helpers, moved out of browser-smoke.js (EP-01) so that the typing bench
// (bench/typing-latency.js) drives the same browser the same way. Developer tools only.
import { spawn } from 'node:child_process';
import { existsSync, mkdtempSync, readdirSync, rmSync } from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { join } from 'node:path';

export function findChrome() {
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

export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** @type {{ chrome: import('node:child_process').ChildProcess | null, profile: string | null, samples: string | null, server: any, ws: WebSocket | null }} */
export const res = { chrome: null, profile: null, samples: null, server: null, ws: null };

/** Stop a Chromium started by launch(). @param {import('node:child_process').ChildProcess | null} chrome */
export async function stopChrome(chrome) {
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
}

/** @param {string} dir */
export function removeDir(dir) {
  // Retry in case a process outside the group (e.g. the crash handler) still races a write
  // (ENOTEMPTY/EBUSY); a dir that still cannot be removed is reported, not hidden.
  try { rmSync(dir, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 }); } catch (err) { console.log(`NOTE: could not remove ${dir}: ${err instanceof Error ? err.message : String(err)}`); }
}

/**
 * The sandboxed launch first; `--no-sandbox` only when Chromium says it has no usable sandbox
 * (e.g. AppArmor-restricted user namespaces), and the run says so.
 * @param {string} bin @param {string} profile
 */
export async function launchChrome(bin, profile) {
  try {
    return await launch(bin, profile, false);
  } catch (err) {
    if (!/No usable sandbox/.test(String(err))) throw err;
    console.log('NOTE: Chromium has no usable sandbox on this host; relaunching with --no-sandbox');
    return launch(bin, profile, true);
  }
}

/** @param {string} bin @param {string} profile @param {boolean} noSandbox @returns {Promise<{ port: number, version: string }>} */
export function launch(bin, profile, noSandbox) {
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
export class Cdp {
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

export const KEYS = {
  Enter: { code: 'Enter', vk: 13, text: '\r' },
  Tab: { code: 'Tab', vk: 9 },
  Escape: { code: 'Escape', vk: 27 },
  Backspace: { code: 'Backspace', vk: 8 },
  End: { code: 'End', vk: 35 },
  ArrowLeft: { code: 'ArrowLeft', vk: 37 },
  ArrowRight: { code: 'ArrowRight', vk: 39 },
  ' ': { code: 'Space', vk: 32, text: ' ' },
};
export const CTRL = 2;
export const SHIFT = 8;

/** @param {Cdp} cdp @param {string} key @param {number} [modifiers] */
export async function press(cdp, key, modifiers = 0) {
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

/** @param {Cdp} cdp @param {() => Promise<boolean>} cond @param {string} what @param {number} [ms] */
export async function waitFor(cdp, cond, what, ms = 15000) {
  const end = Date.now() + ms;
  while (Date.now() < end) {
    if (await cond().catch(() => false)) return;
    await sleep(50);
  }
  throw new Error(`timed out waiting for ${what}`);
}

/**
 * Launch Chromium on a fresh profile and attach to its page; collect uncaught exceptions,
 * console.error/assert and error log entries into `errors`.
 * @param {string} bin @param {string} [prefix] the profile folder's name prefix @returns {Promise<{ cdp: Cdp, errors: string[] }>}
 */
export async function connect(bin, prefix = 'smoke-chrome-') {
  res.profile = mkdtempSync(join(tmpdir(), prefix));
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
