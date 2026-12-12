// @ts-check
// FP-03: opening a 100 000-word document, its overlay switch, its granularity and jumps through it, in real
// headless Chromium, with main-thread style, layout and paint recording in the time. A frame proxy; synthetic
// LLM-built text, made-up signals, no real analysis. Rule: docs/todo-05-visualization.md, in profile-rule.js.
// Developer bench, unwired by design; CI has no browser.
// Usage, under a cpu:2 lease: npm run bench:profile              the one full run, at a clean commit
//                             npm run bench:profile -- --trial N   premises on N words; one load and the
//                             control load, no record and no reading
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { cpus, loadavg, platform, release, totalmem } from 'node:os';
import { join } from 'node:path';
import { connect, findChrome, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';
import { REPO_DIR, startServer } from '../demo/server.js';
import { syntheticMarkdown } from './fp03-profile.js';
import { CONTROL_MS, KINDS, LIMITS, LOADS, PLAN, readRun, voidReasons } from './profile-rule.js';
import { median } from './typing-stats.js';

const WORDS = 100000;
const LOAD_LIMIT_MS = 15 * 60_000;
const VIEWPORT = { width: 1366, height: 768, scale: 1 };
const COUNTERS = { script_ms: 'ScriptDuration', style_ms: 'RecalcStyleDuration', layout_ms: 'LayoutDuration', task_ms: 'TaskDuration' };
const at = process.argv.indexOf('--trial');
const trial = at >= 0 ? Number(process.argv[at + 1]) : null;
const outFile = join(REPO_DIR, 'experiments', 'results', 'FP-03-browser.json');

const round = (/** @type {number} */ v) => Math.round(v * 100) / 100;
const text = (/** @type {unknown} */ err) => (err instanceof Error ? err.message : String(err));

async function stopBrowser() {
  const { chrome, profile, ws } = res;
  res.ws = null; res.chrome = null; res.profile = null;
  try { ws?.close(); } catch { /* closed */ }
  await stopChrome(chrome);
  if (profile) removeDir(profile);
  if (profile && existsSync(profile)) throw new Error(`a profile folder is left: ${profile}`);
  if (chrome?.pid) {
    let alive = true;
    try { process.kill(-chrome.pid, 0); } catch { alive = false; }
    if (alive) throw new Error(`a Chromium process group is left: ${chrome.pid}`);
  }
}

/** One load's steps, filling `out` as it goes. @param {import('../demo/cdp.js').Cdp} cdp @param {string[]} errors @param {string} url @param {boolean} control @param {any} out */
async function steps(cdp, errors, url, control, out) {
  const call = (/** @type {string} */ fn, /** @type {any[]} */ ...args) => cdp.eval(`window.bench.${fn}(${args.map((a) => JSON.stringify(a)).join(',')})`);
  const counters = async () => {
    const { metrics } = await cdp.send('Performance.getMetrics');
    const by = Object.fromEntries(metrics.map((/** @type {any} */ m) => [m.name, m.value]));
    return Object.entries(COUNTERS).map(([key, name]) => {
      if (!Number.isFinite(by[name])) throw new Error(`Chromium reports no ${name}`);
      return /** @type {[string, number]} */ ([key, by[name] * 1000]);
    });
  };
  out.browser = (await cdp.send('Browser.getVersion')).product;
  await cdp.send('Performance.enable');
  await cdp.send('Emulation.setDeviceMetricsOverride', { width: VIEWPORT.width, height: VIEWPORT.height, deviceScaleFactor: VIEWPORT.scale, mobile: false });
  await cdp.send('Page.navigate', { url: `${url}bench` });
  await waitFor(cdp, async () => errors.length > 0 || await cdp.eval('!!window.bench'), 'the page', 120_000);
  if (errors.length) throw new Error('page error while loading');
  out.viewport = await call('viewport');
  if (JSON.stringify(out.viewport) !== JSON.stringify(VIEWPORT)) throw new Error(`the viewport reads back ${JSON.stringify(out.viewport)}`);
  for (const step of PLAN) {
    if (step.untimed) {
      await call('untimed', step);
      if (step.untimed === 'on') out.page = await call('info');
      continue;
    }
    const kind = /** @type {string} */ (step.kind);
    const before = Object.fromEntries(await counters());
    const { time, call: callMs, idle_gap, delay } = await call('timed', step, control);
    const spent = Object.fromEntries((await counters()).map(([k, v]) => [k, round(v - before[k])]));
    const fault = await call('check');
    out.times[kind].push(time);
    out.idle_gaps.push(idle_gap);
    const c = out.counters[kind] ??= { call_ms: [] };
    c.call_ms.push(callMs);
    for (const [k, v] of Object.entries(spent)) (c[k] ??= []).push(v);
    if (delay !== undefined && kind !== 'open') (out.control_delay_from_to_ms[kind] ??= []).push(delay);
    if (fault) throw new Error(`${kind} ${out.times[kind].length}: no effect: ${fault}`);
    if (errors.length) throw new Error('page error');
  }
}

/** One load in a fresh browser; `faults` is empty for a good one. @param {string} bin @param {string} url @param {boolean} control */
async function load(bin, url, control) {
  /** @type {any} */
  const out = { faults: [], times: Object.fromEntries(KINDS.map((k) => [k, []])), counters: {}, idle_gaps: [],
    ...(control ? { control_delay_from_to_ms: {} } : {}), load_average_start: loadavg().map(round) };
  const t0 = Date.now();
  /** @type {string[]} */
  let errors = [];
  /** @type {NodeJS.Timeout | undefined} */
  let limit;
  try {
    const c = await connect(bin, 'fp03-profile-chrome-');
    errors = c.errors;
    const died = new Promise((_, reject) => {
      // A dead page or browser never answers the request that is waiting.
      c.cdp.listeners.push((method) => { if (method === 'Inspector.targetCrashed') reject(new Error('the page crashed')); });
      res.ws?.addEventListener('close', () => reject(new Error('the browser connection closed')));
      limit = setTimeout(() => reject(new Error(`the load did not end in ${LOAD_LIMIT_MS / 60_000} minutes`)), LOAD_LIMIT_MS);
    });
    await c.cdp.send('Inspector.enable');
    await Promise.race([steps(c.cdp, errors, url, control, out), died]);
  } catch (err) {
    out.faults.push(text(err));
  } finally {
    clearTimeout(limit);
    await stopBrowser().catch((err) => out.faults.push(text(err)));
  }
  if (errors.length) out.faults.push(`${errors.length} page error(s): ${errors.slice(0, 3).join(' | ')}`);
  const { idle_gaps: gaps, ...rest } = out;
  return { ...rest, idle_frame_gap_median_ms: gaps.length ? round(median(gaps)) : null, idle_frame_gaps: gaps.length,
    seconds: round((Date.now() - t0) / 1000), load_average_end: loadavg().map(round) };
}

/** @param {string} bin @param {string} url @param {number} mains */
async function attempt(bin, url, mains) {
  const loads = [];
  for (let i = 1; i <= mains; i += 1) {
    const l = await load(bin, url, false);
    loads.push(l);
    const why = voidReasons(l);
    console.log(`load ${i}: ${l.seconds} s${why.length ? ` VOID: ${why.join('; ')}` : ''}`);
    if (why.length) return { loads, control: undefined }; // a void run is not read: the rest would show nothing
  }
  const control = await load(bin, url, true);
  console.log(`control load: ${control.seconds} s${voidReasons(control).length ? ` VOID: ${voidReasons(control).join('; ')}` : ''}`);
  return { loads, control };
}

/** @param {{ markdown: string }} doc */
async function serve(doc) {
  // The demo server serves the modules; the page (typing-page.html with this bench's script) and the
  // document are answered before it.
  const run = await startServer();
  res.server = run;
  const html = readFileSync(new URL('typing-page.html', import.meta.url), 'utf8')
    .replace('<!--IMPORTMAP-->', () => `<script type="importmap">${JSON.stringify(run.importMap).replace(/</g, '\\u003c')}</script>`)
    .replace('/bench/typing-page.js', '/bench/profile-page.js');
  const [demo] = run.server.listeners('request');
  run.server.removeAllListeners('request');
  run.server.on('request', (req, reply) => {
    const body = req.url === '/bench' ? html : req.url === '/bench-document.md' ? doc.markdown : null;
    if (body === null) return demo.call(run.server, req, reply);
    reply.writeHead(200, { 'content-type': `${req.url === '/bench' ? 'text/html' : 'text/markdown'}; charset=utf-8`, 'cache-control': 'no-store' });
    reply.end(body);
  });
  return run.url;
}

/** The packet's premises, on a small text. @param {string} bin @param {string} url */
async function premises(bin, url) {
  const { loads: [main], control } = await attempt(bin, url, 1);
  const all = [main, control];
  const ok = {
    'viewport 1366x768 and the page scrolls': all.every((l) => l?.viewport && l.page?.scroll_height > l.viewport.height),
    'all actions ran with their effect': all.every((l) => voidReasons(l).length === 0),
    'the control delay lies inside the timed interval': !!control && KINDS.slice(1).every((k) =>
      control.times[k].every((/** @type {number} */ t, /** @type {number} */ i) => {
        const d = control.control_delay_from_to_ms[k]?.[i];
        return d && d[0] >= control.counters[k].call_ms[i] && d[1] - d[0] >= CONTROL_MS && d[1] <= t;
      })),
  };
  console.log(JSON.stringify({ trial_words: trial, premises: ok, main, control }));
  return Object.values(ok).every(Boolean) ? 0 : 1;
}

async function main() {
  const bin = findChrome();
  if (!bin) throw new Error('no Chromium found (set CHROME_BIN)');
  if (trial !== null) return premises(bin, await serve(syntheticMarkdown(trial)));
  const git = (/** @type {string[]} */ ...a) => execFileSync('git', a, { cwd: REPO_DIR, encoding: 'utf8' }).trim();
  if (git('status', '--porcelain')) throw new Error('the full run needs a clean commit');
  if (existsSync(outFile)) throw new Error('a record already exists: one full run');
  const doc = syntheticMarkdown(WORDS);
  /** @type {any} */
  const record = {
    item: 'FP-03', environment: 'headless Chromium over CDP; made-up signals, no real analysis',
    document: 'LLM-built synthetic, generated deterministically in memory (bench/fp03-profile.js)', words: doc.words,
    time: 'from just before the call to the first task after the second animation frame that follows it: a frame proxy with a floor of about two frames; raster, compositing and display are not in it',
    counters: 'Chromium Performance.getMetrics over the action and the two idle frames before it; script_ms leaves out the action\'s own call, which runs in a promise job; call_ms, the time until that call returned, and task_ms hold it. They decide nothing',
    idle_frame_gap: 'median gap between the two idle animation frames before each action; decides nothing',
    control: `before each timed on, off, granularity and jump an animation-frame callback keeps the main thread busy for ${CONTROL_MS} ms (a loop on performance.now()). It shows only that the timed interval reaches the first frame's callback; that layout and paint recording lie inside the interval follows from Chromium's frame order and is not measured. open has no control`,
    block_identity: 'the on and granularity check knows a block by its position among the editor\'s top-level children',
    limits_ms: LIMITS, commit: git('rev-parse', 'HEAD'), started: new Date().toISOString(), node: process.version,
    machine: { cpu: cpus()[0].model, logical_cpus: cpus().length, memory_gb: Math.round(totalmem() / 2 ** 30), os: `${platform()} ${release()}` },
    math_threads: Object.fromEntries(['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'].map((k) => [k, process.env[k] ?? null])),
    load_average_start: loadavg().map(round), attempts: [],
  };
  const url = await serve(doc);
  let read;
  for (let n = 1; n <= 2; n += 1) { // a void run is repeated at most once
    const { loads, control } = await attempt(bin, url, LOADS);
    read = readRun(loads, control);
    record.attempts.push({ ...read, loads, control: control ?? null });
    console.log(read.reading ?? `VOID: ${read.void_reasons?.join('; ')}`);
    if (read.reading) break;
  }
  Object.assign(record, { reading: read?.reading ?? null, browser: record.attempts[0].loads[0].browser,
    ended: new Date().toISOString(), load_average_end: loadavg().map(round) });
  writeFileSync(outFile, JSON.stringify(record, null, 1) + '\n', { flag: 'wx' });
  return read?.reading ? 0 : 1;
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
  console.error(`bench failed, no record written: ${text(err)}`);
  await finish(1);
}
