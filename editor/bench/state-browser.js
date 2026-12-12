// @ts-check
// RE-06/RE-07: provisional and confirmed results look different by the frozen rule, and nothing moves or is
// rebuilt when one becomes the other, in real headless Chromium. Synthetic LLM-built text, made-up signals;
// whether a person can tell them apart is G-09's. Rule: docs/todo-05-visualization.md, in state-rule.js.
// Developer bench, unwired by design; CI has no browser.
// Usage, under a cpu:2 lease: npm run bench:state                 the one full run, at a clean commit
//                             npm run bench:state -- --trial      the same without a record
//                             ... --shots DIR                     also saves a screenshot per level of both states side by side
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { platform, release } from 'node:os';
import { join } from 'node:path';
import { connect, findChrome, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';
import { REPO_DIR, startServer } from '../demo/server.js';
import { syntheticMarkdown } from './fp03-profile.js';
import { KIND_COLOURS, MIX, TOLERANCE, decodePng, edgePoints, fillPoints, judgeChange, judgeLook, judgePair, reading } from './state-rule.js';

/** @typedef {import('../demo/cdp.js').Cdp} Cdp @typedef {import('./state-rule.js').Look} Look @typedef {import('./state-rule.js').State} State */
const WORDS = 2000;
const VIEWPORT = { width: 1366, height: 768, scale: 1 };
const LIMIT_MS = 10 * 60_000;
const STATES = /** @type {State[]} */ (['confirmed', 'provisional']);
const CHANGES = ['all to confirmed', 'all back to provisional', 'a third to confirmed'];
const NO_COLOUR = 'm5';
const outFile = join(REPO_DIR, 'experiments', 'results', 'RE-07-state-change-browser.json');
const trial = process.argv.includes('--trial');
const shotsAt = process.argv.indexOf('--shots');
const shots = shotsAt >= 0 ? process.argv[shotsAt + 1] : null;
const text = (/** @type {unknown} */ err) => (err instanceof Error ? err.message : String(err));

async function stopBrowser() {
  const { chrome, profile, ws } = res;
  res.ws = null; res.chrome = null; res.profile = null;
  try { ws?.close(); } catch { /* closed */ }
  await stopChrome(chrome);
  if (profile) removeDir(profile);
  if (profile && existsSync(profile)) throw new Error(`a profile folder is left: ${profile}`);
}

/** @param {{ markdown: string }} doc */
async function serve(doc) {
  // The demo server serves the modules; the page (typing-page.html with this bench's script) and the
  // document are answered before it.
  const run = await startServer();
  res.server = run;
  const html = readFileSync(new URL('typing-page.html', import.meta.url), 'utf8')
    .replace('<!--IMPORTMAP-->', () => `<script type="importmap">${JSON.stringify(run.importMap).replace(/</g, '\\u003c')}</script>`)
    .replace('/bench/typing-page.js', '/bench/state-page.js');
  const [demo] = run.server.listeners('request');
  run.server.removeAllListeners('request');
  run.server.on('request', (req, reply) => {
    const page = req.url?.split('?')[0] === '/bench';
    if (!page && req.url !== '/bench-document.md') return demo.call(run.server, req, reply);
    reply.writeHead(200, { 'content-type': `${page ? 'text/html' : 'text/markdown'}; charset=utf-8`, 'cache-control': 'no-store' });
    reply.end(page ? html : doc.markdown);
  });
  return run.url;
}

/** @param {Cdp} cdp @param {string} fn @param {any[]} args */
const call = (cdp, fn, ...args) => cdp.eval(`window.bench.${fn}(${args.map((a) => JSON.stringify(a)).join(',')})`);
/** @param {Cdp} cdp */
const screenshot = async (cdp) => Buffer.from((await cdp.send('Page.captureScreenshot', { format: 'png' })).data, 'base64');

/** @param {Cdp} cdp @param {string[]} errors @param {string} url @param {string | null} plant a control's stylesheet */
async function open(cdp, errors, url, plant) {
  await cdp.send('Page.navigate', { url: `${url}bench${plant ? `?plant=${plant}` : ''}` });
  await waitFor(cdp, async () => errors.length > 0 || await cdp.eval(`location.search === ${JSON.stringify(plant ? `?plant=${plant}` : '')} && !!window.bench`), 'the page', 60_000);
  if (errors.length) throw new Error(`page error while loading: ${errors[0]}`);
  const info = await call(cdp, 'info');
  if (JSON.stringify(info.viewport) !== JSON.stringify(VIEWPORT) || !info.light) throw new Error(`not the stated viewport and light theme: ${JSON.stringify(info)}`);
  if (!(info.weak_in_the_third > 0)) throw new Error('no weak signal in the third');
  return info;
}

/** The look of one strong block per kind in both states. @param {Cdp} cdp @param {string} level @param {string[]} kinds @param {boolean} coloured */
async function look(cdp, level, kinds, coloured) {
  /** @type {Record<string, Record<string, Look>>} */
  const seen = Object.fromEntries(kinds.map((k) => [k, {}]));
  for (const state of STATES) {
    await call(cdp, 'show', level, state);
    for (const kind of kinds) {
      const at = await call(cdp, 'locate', kind);
      if (at.shown.level !== level || at.shown.layer !== state || at.shown.opacity !== '1') throw new Error(`block ${at.block} shows ${JSON.stringify(at.shown)}`);
      const shot = decodePng(await screenshot(cdp));
      if (shot.width !== VIEWPORT.width || shot.height !== VIEWPORT.height) throw new Error(`the screenshot is ${shot.width}x${shot.height}`);
      const read = (/** @type {number[][]} */ points) => points.map(([x, y]) => shot.at(x, y));
      const edges = Object.fromEntries(Object.entries(edgePoints(at.box, at.lines)).map(([side, points]) => [side, read(points)]));
      seen[kind][state] = { kind, state, colour: coloured ? KIND_COLOURS[kind] : null, background: read([at.background])[0], fill: read(fillPoints(at.box, at.lines)), edges };
    }
  }
  return kinds.map((kind) => {
    const { confirmed, provisional } = seen[kind];
    return { kind, background_read: confirmed.background, confirmed: judgeLook(confirmed), provisional: judgeLook(provisional),
      pair_faults: coloured ? judgePair(confirmed, provisional) : [] };
  });
}
const lookFaults = (/** @type {Awaited<ReturnType<typeof look>>} */ looks) => looks.reduce((n, l) => n + l.confirmed.faults.length + l.provisional.faults.length + l.pair_faults.length, 0);

/** @param {Cdp} cdp */
async function layoutCount(cdp) {
  const { metrics } = await cdp.send('Performance.getMetrics');
  const { value } = metrics.find((/** @type {{ name: string }} */ m) => m.name === 'LayoutCount') ?? {};
  if (!Number.isFinite(value)) throw new Error('Chromium reports no LayoutCount');
  return value;
}

/** The three changes, one after the other, from all provisional. @param {Cdp} cdp @param {string} level */
async function changes(cdp, level) {
  await call(cdp, 'show', level, 'provisional');
  const out = [];
  for (const name of CHANGES) {
    await call(cdp, 'begin');
    const before = await layoutCount(cdp);
    await call(cdp, 'change', name);
    const layouts = await layoutCount(cdp) - before;
    const { judged, updates } = await call(cdp, 'end');
    if (updates !== 1) throw new Error(`${name}: ${updates} view updates, not one`);
    const changed = judged.wantAfter.filter((/** @type {string} */ s, /** @type {number} */ i) => s !== judged.wantBefore[i]).length;
    out.push({ change: name, signals_changed: changed, signals: judged.wantAfter.length, ...judgeChange(judged), layout_count: layouts });
  }
  return out;
}

/** @param {Cdp} cdp @param {string[]} errors @param {string} url @param {string} level */
async function atLevel(cdp, errors, url, level) {
  const kinds = Object.keys(KIND_COLOURS);
  const page = await open(cdp, errors, url, null);
  const looks = await look(cdp, level, kinds, true);
  const bare = { 'kind without colour': await look(cdp, level, [NO_COLOUR], false), 'section level': await look(cdp, 'section', kinds, false) };
  const changed = await changes(cdp, level);
  if (shots) writeFileSync(join(shots, `bench-${level}-both-states.png`), await screenshot(cdp));
  const alive = await call(cdp, 'shiftObserverAlive');
  await open(cdp, errors, url, 'border');
  const border = await changes(cdp, level);
  await open(cdp, errors, url, 'same');
  const same = await look(cdp, level, kinds, true);
  if (errors.length) throw new Error(`page error: ${errors[0]}`);
  return { level, page, look: looks, shows_neither: bare, change: changed,
    look_faults: lookFaults(looks) + Object.values(bare).reduce((n, l) => n + lookFaults(l), 0),
    change_faults: changed.reduce((n, c) => n + c.faults.length, 0),
    border_control: border.map((c) => c.faults.some((f) => f.fault === 'moved')),
    border_control_detail: border.map(({ change, largest_box_difference_px, layout_shift_entries, faults }) => ({ change, largest_box_difference_px, layout_shift_entries, faults })),
    look_control: same.map((l) => l.pair_faults.length > 0 && l.confirmed.faults.length + l.provisional.faults.length > 0),
    look_control_detail: same.map((l) => ({ kind: l.kind, faults: [...l.confirmed.faults, ...l.provisional.faults, ...l.pair_faults].map((f) => f.fault) })),
    shift_observer_alive: alive };
}

async function main() {
  const bin = findChrome();
  if (!bin) throw new Error('no Chromium found (set CHROME_BIN)');
  const git = (/** @type {string[]} */ ...a) => execFileSync('git', a, { cwd: REPO_DIR, encoding: 'utf8' }).trim();
  if (!trial && git('status', '--porcelain')) throw new Error('the full run needs a clean commit');
  if (!trial && existsSync(outFile)) throw new Error('a record already exists: one full run');
  const doc = syntheticMarkdown(WORDS);
  const url = await serve(doc);
  const started = new Date().toISOString();
  const { cdp, errors } = await connect(bin, 're07-state-chrome-');
  const { product: browser } = await cdp.send('Browser.getVersion');
  await cdp.send('Performance.enable');
  await cdp.send('Inspector.enable');
  await cdp.send('Emulation.setDeviceMetricsOverride', { width: VIEWPORT.width, height: VIEWPORT.height, deviceScaleFactor: VIEWPORT.scale, mobile: false });
  await cdp.send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value: 'light' }] });
  const died = new Promise((_, reject) => { // a dead page or browser never answers the request that is waiting
    cdp.listeners.push((method) => { if (method === 'Inspector.targetCrashed') reject(new Error('the page crashed')); });
    res.ws?.addEventListener('close', () => reject(new Error('the browser connection closed')));
    setTimeout(() => reject(new Error(`the run did not end in ${LIMIT_MS / 60_000} minutes`)), LIMIT_MS).unref();
  });
  const levels = await Promise.race([(async () => [await atLevel(cdp, errors, url, 'paragraph'), await atLevel(cdp, errors, url, 'sentence')])(), died]);
  const result = reading(/** @type {any} */ (levels));
  const record = {
    items: 'RE-06, RE-07', environment: 'headless Chromium over CDP; made-up signals, no real analysis; no person judged legibility (G-09)',
    document: 'LLM-built synthetic, generated deterministically in memory (bench/fp03-profile.js)', words: doc.words,
    stated: { mix: MIX, tolerance_of_255: TOLERANCE, kind_colours: KIND_COLOURS, viewport: VIEWPORT, theme: 'light' },
    notes: {
      look: 'one strong paragraph per kind and state; fill_read is the pixel furthest from the stated mix in a 3x3 patch without text; edge_read is the edge pixel furthest from it, or null when every edge pixel is fill; the dash colour and pattern are reported, not checked; edge pixels under text are left out, and a side with fewer than 10 clear pixels must show a dash but need not show a gap too',
      change: 'boxes of all top-level blocks and of every text line, compared exactly; node identity over every element and text node in the editor; states read before the change, after the call and in the two frames after it, and every class value written on the way',
      layout_count: 'Chromium Performance.getMetrics LayoutCount from just before the change to its second frame; decides nothing',
      layout_shift: 'Chromium reports only shifts inside the viewport and not the smallest ones; the box comparison covers the rest. shift_observer_alive: a block put above the editor did give an entry',
      controls: 'border_control: per change, whether a planted 1px border on provisional was reported as moved; look_control: per kind, whether one look for both states failed the look check',
    },
    commit: git('rev-parse', 'HEAD'), browser, node: process.version, os: `${platform()} ${release()}`,
    math_threads: Object.fromEntries(['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'].map((k) => [k, process.env[k] ?? null])),
    started, ended: new Date().toISOString(), reading: result, levels,
  };
  await stopBrowser();
  if (trial) console.log(JSON.stringify(record, null, 1));
  else writeFileSync(outFile, JSON.stringify(record, null, 1) + '\n', { flag: 'wx' });
  console.log(result);
  return result === 'both parts pass' ? 0 : 1;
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
