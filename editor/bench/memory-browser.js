// @ts-check
// EP-03: does typing with the overlay on and analysis results arriving hold memory that typing without
// them does not? Real headless Chromium, EP-01's synthetic (LLM-built) document, made-up signals and no
// analysis. Session, arms and reading rule: memory-stats.js, frozen in docs/todo-06-editor.md before any
// figure. Developer bench, unwired by design; CI has no browser.
// Usage: npm run bench:memory [-- --words N --keys N --out FILE]   (default 10000 words, 20000 keys, 3 loads
// per arm, written to experiments/results/EP-03-memory-browser.json; another size needs --out to be written).
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { cpus, loadavg, platform, release, totalmem } from 'node:os';
import { join, resolve } from 'node:path';
import { connect, findChrome, press, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';
import { REPO_DIR, startServer } from '../demo/server.js';
import { syntheticMarkdown } from './fp03-profile.js';
import { ARMS, BAR, FULL_KEYS, FULL_WORDS, LETTERS, LOADS, PLANTED_BAR, memoryReading, session } from './memory-stats.js';
import { rotate } from './typing-stats.js';

/** @param {string} flag @returns {string | undefined} */
const arg = (flag) => { const i = process.argv.indexOf(flag); return i >= 0 ? process.argv[i + 1] : undefined; };
const words = Number(arg('--words') ?? FULL_WORDS);
const keys = Number(arg('--keys') ?? FULL_KEYS);
const plan = session(keys);
const full = words === FULL_WORDS && keys === FULL_KEYS;
const outFile = arg('--out') ?? (full ? join(REPO_DIR, 'experiments', 'results', 'EP-03-memory-browser.json') : undefined);
/** A load that takes longer than this hangs, and is void. */
const LOAD_LIMIT_MS = 60 * 60_000;
const LATE_MS = 5000;

const round = (/** @type {number} */ v) => Math.round(v * 100) / 100;

async function stopBrowser() {
  try { res.ws?.close(); } catch { /* closed */ }
  await stopChrome(res.chrome);
  if (res.profile) removeDir(res.profile);
  res.ws = null; res.chrome = null; res.profile = null;
}

/** @param {import('../demo/cdp.js').Cdp} cdp @param {number} at keys sent so far */
async function checkpoint(cdp, at) {
  await cdp.send('HeapProfiler.collectGarbage');
  await cdp.send('HeapProfiler.collectGarbage');
  const { usedSize } = await cdp.send('Runtime.getHeapUsage');
  const { nodes, jsEventListeners } = await cdp.send('Memory.getDOMCounters');
  return { keys: at, heap: usedSize, nodes, listeners: jsEventListeners, ...(await cdp.eval('window.bench.state()')) };
}

/**
 * The typing session of one load; fills `out` as it goes, so a load that fails keeps its checkpoints.
 * @param {import('../demo/cdp.js').Cdp} cdp @param {string[]} errors @param {string} url @param {string} arm @param {any} out
 */
async function type(cdp, errors, url, arm, out) {
  out.product = (await cdp.send('Browser.getVersion')).product;
  // A headless page has no window focus of its own; without it view.focus() would not take the keys.
  await cdp.send('Emulation.setFocusEmulationEnabled', { enabled: true });
  await cdp.send('Page.navigate', { url: `${url}bench?arm=${arm}` });
  await waitFor(cdp, async () => errors.length > 0 || await cdp.eval('!!window.bench'), `the ${arm} page`, 120_000);
  if (errors.length) throw new Error('page error while loading');
  out.info = await cdp.eval('window.bench.info()');
  let sent = 0;
  for (let b = 0; b < plan.blocks; b += 1) {
    if (!(await cdp.eval(`window.bench.place(${b % 3})`))) throw new Error('the editor has no focus');
    for (const [half, typed] of [[[...LETTERS], LETTERS], [Array(LETTERS.length).fill('Backspace'), '']]) {
      for (const key of half) {
        await press(cdp, key);
        await cdp.eval('window.bench.frame()');
        sent += 1;
      }
      await waitFor(cdp, () => cdp.eval(`window.bench.holds(${JSON.stringify(typed)})`), 'the keys', LATE_MS)
        .catch(() => { throw new Error(`a key was lost: after ${sent} keys the text is not the opened one plus "${typed}"`); });
    }
    await cdp.eval('window.bench.analysis()');
    if (errors.length) throw new Error('page error');
    if (plan.checkpoints.includes(sent)) {
      const c = await checkpoint(cdp, sent);
      out.checkpoints.push(c);
      if (!c.text_as_opened) throw new Error(`the text is not the opened one at ${sent} keys`);
      if ((c.decorations > 0) !== (arm !== 'base')) throw new Error(`${c.decorations} decorations shown in ${arm}`);
    }
  }
  out.keys_sent = sent;
}

/** One load of one arm in a fresh Chromium. `why` is empty for a good load. @param {string} bin @param {string} url @param {string} arm */
async function load(bin, url, arm) {
  /** @type {any} */
  const out = { arm, load_average_start: loadavg().map(round), checkpoints: [], why: [] };
  const t0 = Date.now();
  /** @type {string[]} */
  let errors = [];
  /** @type {NodeJS.Timeout | undefined} */
  let limit;
  try {
    const c = await connect(bin, 'memory-bench-chrome-');
    errors = c.errors;
    const died = new Promise((_, reject) => {
      // A dead page or browser never answers the request that is waiting.
      c.cdp.listeners.push((method) => { if (method === 'Inspector.targetCrashed') reject(new Error('the page crashed')); });
      res.ws?.addEventListener('close', () => reject(new Error('the browser connection closed')));
      limit = setTimeout(() => reject(new Error(`the load did not end in ${LOAD_LIMIT_MS / 60_000} minutes`)), LOAD_LIMIT_MS);
    });
    await c.cdp.send('Inspector.enable');
    await Promise.race([type(c.cdp, errors, url, arm, out), died]);
  } catch (err) {
    out.why.push(err instanceof Error ? err.message : String(err));
  } finally {
    clearTimeout(limit);
    await stopBrowser();
  }
  if (errors.length) out.why.push(`${errors.length} page error(s): ${errors.slice(0, 3).join(' | ')}`);
  return { ...out, seconds: Math.round((Date.now() - t0) / 1000), load_average_end: loadavg().map(round) };
}

async function main() {
  const bin = findChrome();
  if (!bin) throw new Error('no Chromium found (set CHROME_BIN)');
  const git = (/** @type {string[]} */ ...a) => execFileSync('git', a, { cwd: REPO_DIR, encoding: 'utf8' }).trim();
  const commit = git('rev-parse', 'HEAD') + (git('status', '--porcelain') ? ' (with uncommitted changes)' : '');
  const started = new Date().toISOString();
  const loadStart = loadavg().map(round);
  const doc = syntheticMarkdown(words);

  // The demo server serves the modules; the bench page (typing-page.html with this bench's script) and
  // the document are answered before it.
  const run = await startServer();
  res.server = run;
  const html = readFileSync(new URL('typing-page.html', import.meta.url), 'utf8')
    .replace('<!--IMPORTMAP-->', () => `<script type="importmap">${JSON.stringify(run.importMap).replace(/</g, '\\u003c')}</script>`)
    .replace('/bench/typing-page.js', '/bench/memory-page.js');
  const [demo] = run.server.listeners('request');
  run.server.removeAllListeners('request');
  run.server.on('request', (req, reply) => {
    const path = (req.url ?? '').split('?')[0];
    const body = path === '/bench' ? html : path === '/bench-document.md' ? doc.markdown : null;
    if (body === null) return demo.call(run.server, req, reply);
    reply.writeHead(200, { 'content-type': `${path === '/bench' ? 'text/html' : 'text/markdown'}; charset=utf-8`, 'cache-control': 'no-store' });
    reply.end(body);
  });

  /** @type {any[]} */
  const loads = [];
  /** @type {string[]} */
  const voids = [];
  for (let rep = 0; rep < LOADS && !voids.length; rep += 1) {
    for (const arm of rotate(ARMS, rep)) {
      const { why, ...l } = await load(bin, run.url, arm);
      loads.push({ repetition: rep + 1, ...l });
      voids.push(...why.map((/** @type {string} */ w) => `repetition ${rep + 1}, ${arm}: ${w}`));
      console.log(`repetition ${rep + 1} ${arm}: ${l.seconds} s, ${l.checkpoints.length} checkpoints${why.length ? ` VOID: ${why.join('; ')}` : ''}`);
      if (voids.length) break; // a void run is not read: the other loads would show nothing
    }
  }
  const rule = memoryReading(Object.fromEntries(ARMS.map((a) => [a, loads.filter((l) => l.arm === a).map((l) => l.checkpoints)])), plan.warmup, voids);
  const record = {
    item: 'EP-03', environment: 'headless Chromium over CDP; made-up signals, no real analysis',
    document: 'LLM-built synthetic, generated deterministically in memory (bench/fp03-profile.js)',
    words: doc.words, blocks: loads[0].info?.blocks, places_block_index: loads[0].info?.places, keys_per_load: keys, loads_per_arm: LOADS,
    session: '20 letters then 20 backspaces, at start, middle and end in turn; each key waits for the next animation frame',
    arms: { base: 'overlay off, no signals', signals: 'overlay on, a new set by setSignals after every 40 keys',
      planted: 'as signals, and the page keeps each decoration set that setSignals replaces' },
    warmup_keys: plan.warmup, bars_bytes_per_key: { signals_minus_base: BAR, base_slope_range: BAR, planted_minus_signals: PLANTED_BAR },
    commit, started, ended: new Date().toISOString(), chromium: loads[0].product, node: process.version,
    machine: { cpu: cpus()[0].model, logical_cpus: cpus().length, memory_gb: Math.round(totalmem() / 2 ** 30), os: `${platform()} ${release()}` },
    load_average_start: loadStart, load_average_end: loadavg().map(round),
    ...rule, loads,
  };
  // An earlier record is kept inside the new one, never overwritten away.
  const earlier = outFile && existsSync(outFile) ? JSON.parse(readFileSync(outFile, 'utf8')) : null;
  if (earlier) Object.assign(record, { earlier_runs: [...(earlier.earlier_runs ?? []), { ...earlier, earlier_runs: undefined }] });
  const json = JSON.stringify(record, null, 2) + '\n';
  process.stdout.write(json);
  if (outFile) writeFileSync(resolve(outFile), json);
  return voids.length ? 1 : 0;
}

/** @param {number} code */
async function finish(code) {
  await stopBrowser();
  res.server?.server.closeAllConnections();
  process.exit(code);
}
for (const sig of /** @type {const} */ (['SIGINT', 'SIGTERM'])) process.on(sig, () => finish(1));
try {
  await finish(await main());
} catch (err) {
  console.error(`bench failed, no record written: ${err instanceof Error ? err.message : String(err)}`);
  await finish(1);
}
