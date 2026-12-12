// @ts-check
// EP-01: typing latency in real headless Chromium on FP-03's synthetic (LLM-built) document, in three
// arms: plain, off, on (typing-page.js). The measurement rule is the assignment's (R313/A225), frozen
// before the first figure. Latency is a frame proxy: keydown timeStamp to the first task after the next
// animation frame, not a measured display latency. Dev tool, unwired by design; CI has no browser.
// Usage: npm run bench:typing [-- --words N --reps N --out FILE]   (default 100000 words, 5 repetitions,
// written to experiments/results/EP-01-typing-browser.json; any other size needs --out to be written).
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { cpus, loadavg, platform, release, totalmem } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { connect, findChrome, press, removeDir, res, sleep, stopChrome, waitFor } from '../demo/cdp.js';
import { REPO_DIR, startServer } from '../demo/server.js';
import { syntheticMarkdown } from './fp03-profile.js';
import { ARMS, MARGIN_MS, armFigures, armOrder, median, p95, reading, voidReasons } from './typing-stats.js';

const WARMUP = 10;
const MEASURED = 40;
const PLACES = ['start', 'middle', 'end'];
const GAP_MS = 100;
const SETTLE_MS = 500;
const LETTERS = Array.from({ length: WARMUP + MEASURED }, (_, i) => String.fromCharCode(97 + (i % 26))).join('');

/** @param {string} flag @returns {string | undefined} */
const arg = (flag) => { const i = process.argv.indexOf(flag); return i >= 0 ? process.argv[i + 1] : undefined; };
const words = Number(arg('--words') ?? 100000);
const reps = Number(arg('--reps') ?? 5);
const full = words === 100000 && reps === 5;
const outFile = arg('--out') ?? (full ? join(REPO_DIR, 'experiments', 'results', 'EP-01-typing-browser.json') : undefined);

const round = (/** @type {number} */ v) => Math.round(v * 100) / 100;
const rounded = (/** @type {any} */ o) => Object.fromEntries(Object.entries(o).map(([k, v]) =>
  [k, typeof v === 'number' ? round(v) : Array.isArray(v) ? v.map(round) : v]));

async function stopBrowser() {
  try { res.ws?.close(); } catch { /* closed */ }
  await stopChrome(res.chrome);
  if (res.profile) removeDir(res.profile);
  res.ws = null; res.chrome = null; res.profile = null;
}

/**
 * One page load of one arm in a fresh Chromium.
 * @param {string} bin @param {string} url @param {string} arm
 */
async function load(bin, url, arm) {
  const { cdp, errors } = await connect(bin, 'typing-bench-chrome-');
  try {
    const { product } = await cdp.send('Browser.getVersion');
    // A headless page has no window focus of its own; without it view.focus() would not take the keys.
    await cdp.send('Emulation.setFocusEmulationEnabled', { enabled: true });
    await cdp.send('Page.navigate', { url: `${url}bench?arm=${arm}` });
    await waitFor(cdp, async () => errors.length > 0 || await cdp.eval('!!window.bench'), `the ${arm} page`, 120_000);
    if (errors.length) throw new Error(`page error while loading: ${errors.join(' | ')}`);
    const info = await cdp.eval('window.bench.info()');
    /** @type {any[]} */
    const keys = [];
    for (let p = 0; p < PLACES.length; p += 1) {
      await sleep(SETTLE_MS);
      if (!(await cdp.eval(`window.bench.place(${p})`))) throw new Error('the editor has no focus');
      await sleep(SETTLE_MS);
      // Open loop: a slow key never delays the next one, so a backlog shows in the latencies.
      const sends = [];
      let at = performance.now();
      for (const letter of LETTERS) {
        await sleep(Math.max(0, at - performance.now()));
        at = performance.now() + GAP_MS;
        sends.push(press(cdp, letter));
      }
      await Promise.all(sends);
      await waitFor(cdp, async () => (await cdp.eval('window.bench.done()')) >= LETTERS.length, 'the last key', 60_000)
        .catch(() => {}); // a missing key is reported by voidReasons
      keys.push(...(await cdp.eval('window.bench.keys()')).slice(WARMUP));
    }
    const textOk = await cdp.eval(`window.bench.check(${JSON.stringify(LETTERS)})`);
    return { info, product, sent: LETTERS.length * PLACES.length, textOk, errors: errors.length, messages: errors,
      latencies: keys.map((k) => k.latency ?? NaN), scripts: keys.map((k) => k.script ?? NaN),
      shown: keys.filter((k) => k.shown).length, applied: keys.filter((k) => k.applied).length };
  } finally {
    await stopBrowser();
  }
}

async function main() {
  const bin = findChrome();
  if (!bin) throw new Error('no Chromium found (set CHROME_BIN)');
  const git = (/** @type {string[]} */ ...a) => execFileSync('git', a, { cwd: REPO_DIR, encoding: 'utf8' }).trim();
  const commit = git('rev-parse', 'HEAD') + (git('status', '--porcelain') ? ' (with uncommitted changes)' : '');
  const started = new Date().toISOString();
  const loadStart = loadavg().map(round);
  const doc = syntheticMarkdown(words);

  // The demo server serves the modules; the bench page and document are answered before it.
  const run = await startServer();
  res.server = run;
  const html = readFileSync(join(dirname(fileURLToPath(import.meta.url)), 'typing-page.html'), 'utf8')
    .replace('<!--IMPORTMAP-->', () => `<script type="importmap">${JSON.stringify(run.importMap).replace(/</g, '\\u003c')}</script>`);
  const [demo] = run.server.listeners('request');
  run.server.removeAllListeners('request');
  run.server.on('request', (req, reply) => {
    const path = (req.url ?? '').split('?')[0];
    const body = path === '/bench' ? html : path === '/bench-document.md' ? doc.markdown : null;
    if (body === null) return demo.call(run.server, req, reply);
    reply.writeHead(200, { 'content-type': `${path === '/bench' ? 'text/html' : 'text/markdown'}; charset=utf-8`, 'cache-control': 'no-store' });
    reply.end(body);
  });

  /** @type {Record<string, any[]>} */
  const loads = Object.fromEntries(ARMS.map((a) => [a, []]));
  /** @type {string[]} */
  const voids = [];
  for (let rep = 0; rep < reps; rep += 1) {
    for (const arm of armOrder(rep)) {
      const l = await load(bin, run.url, arm);
      loads[arm].push(l);
      const why = voidReasons(l, MEASURED * PLACES.length);
      voids.push(...why.map((w) => `repetition ${rep + 1}, ${arm}: ${w}`));
      if (l.messages.length) console.log(l.messages.join('\n'));
      console.log(`repetition ${rep + 1} ${arm}: median ${round(median(l.latencies))} ms, p95 ${round(p95(l.latencies))} ms${why.length ? ` VOID: ${why.join('; ')}` : ''}`);
    }
  }
  const figures = Object.fromEntries(ARMS.map((a) => [a, armFigures(loads[a].map((l) => l.latencies))]));
  const rule = reading(/** @type {any} */ (figures));
  const record = {
    item: 'EP-01', environment: 'headless Chromium over CDP (a frame proxy, not measured display latency)',
    document: 'LLM-built synthetic, generated deterministically in memory (bench/fp03-profile.js)',
    words: doc.words, blocks: loads.plain[0].info.blocks, places_block_index: loads.plain[0].info.places,
    repetitions: reps, measured_keys_per_load: MEASURED * PLACES.length, warmup_keys_per_place: WARMUP, key_gap_ms: GAP_MS,
    margin_ms: MARGIN_MS, commit, started, ended: new Date().toISOString(),
    chromium: loads.plain[0].product, node: process.version,
    machine: { cpu: cpus()[0].model, logical_cpus: cpus().length, memory_gb: Math.round(totalmem() / 2 ** 30), os: `${platform()} ${release()}` },
    load_average_start: loadStart, load_average_end: loadavg().map(round),
    arms: Object.fromEntries(ARMS.map((a) => {
      const scripts = loads[a].flatMap((l) => l.scripts);
      const sum = (/** @type {string} */ k) => loads[a].reduce((n, l) => n + l[k], 0);
      return [a, { ...rounded(figures[a]), signals_shown: loads[a][0].info.signals_shown, plugins: loads[a][0].info.plugins,
        script_ms: rounded({ median: median(scripts), p95: p95(scripts), max: Math.max(...scripts) }),
        keys_in_document_at_input_end: sum('applied'), keys_in_document_at_frame: sum('shown') }];
    })),
    ...rule, ...(voids.length ? { reading: 'void', void_reasons: voids } : {}),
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
