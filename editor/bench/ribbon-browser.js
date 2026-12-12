// @ts-check
// RE-03, first part: at the section level each block with a signal shows its kind as a piece of ribbon in the left
// margin, which has the stated shape, tints nothing, shows at no other level, moves no text and changes no document,
// in both themes, in real headless Chromium. Synthetic LLM-built text, made-up signals; whether a person can read
// the ribbon is G-09's. Rule: docs/todo-05-visualization.md, in ribbon-rule.js. Developer bench, unwired by design;
// CI has no browser.
// Usage, under a cpu:2 lease: npm run bench:ribbon                 the one full run, at a clean commit
//                             npm run bench:ribbon -- --trial      the same without a record
//                             ... --shots DIR                      also saves every screenshot, outside the repository
// save, stopBrowser, serve, call, open and the shutdown are copied from provenance-browser.js, which runs on import.
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { platform, release } from 'node:os';
import { join, resolve, sep } from 'node:path';
import { connect, findChrome, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';
import { REPO_DIR, startServer } from '../demo/server.js';
import { syntheticMarkdown } from './fp03-profile.js';
import { TOLERANCE, decodePng } from './state-rule.js';
import { THEMES } from './provenance-rule.js';
import { BLOCKS, PASS, RIBBON, STEPS, borderCaught, controlCss, count, judgeProvenance, judgeSteps, judgeStep, judgeText, judgeTint, levelCaught, reading, signals, solidCaught } from './ribbon-rule.js';

/** @typedef {import('../demo/cdp.js').Cdp} Cdp @typedef {import('./ribbon-rule.js').Seen} Seen */
const VIEWPORT = { width: 1366, height: 768, scale: 1 };
const LIMIT_MS = 10 * 60_000;
/** The bench's own room for the ribbon. */
const ROOM = '<style>.editor { padding-left: 32px }</style>';
const outFile = join(REPO_DIR, 'experiments', 'results', 'RE-03-ribbon-browser.json');
const trial = process.argv.includes('--trial');
const shotsAt = process.argv.indexOf('--shots');
const shots = shotsAt >= 0 ? resolve(process.argv[shotsAt + 1]) : null;
const text = (/** @type {unknown} */ err) => (err instanceof Error ? err.message : String(err));
const equal = (/** @type {unknown} */ a, /** @type {unknown} */ b) => JSON.stringify(a) === JSON.stringify(b);

/** @type {Record<string, any>} */
const record = {};
/** Keeps the record of a full run; one that did not pass goes under another name. */
function save() {
  let name = outFile;
  for (let n = 1; record.reading !== PASS && (name === outFile || existsSync(name)); n += 1) name = outFile.replace(/\.json$/, `-failed-${n}.json`);
  writeFileSync(name, JSON.stringify(record, null, 1) + '\n', { flag: 'wx' });
  console.log(`record: ${name}`);
}

async function stopBrowser() {
  const { chrome, profile, ws } = res;
  res.ws = null; res.chrome = null; res.profile = null;
  try { ws?.close(); } catch { /* closed */ }
  await stopChrome(chrome);
  if (profile) removeDir(profile);
  if (profile && existsSync(profile)) throw new Error(`a profile folder is left: ${profile}`);
}

/** A heading and eleven paragraphs of 100 words. */
function fixture() {
  const words = syntheticMarkdown(1600).markdown.split('\n\n').filter((b) => !/^[#`]/.test(b)).join(' ').replace(/\./g, '').toLowerCase().split(/\s+/);
  const paragraphs = Array.from({ length: BLOCKS - 1 }, (_, i) => `${words.slice(5 + i * 100, 105 + i * 100).join(' ')}.`);
  return [`# ${words.slice(0, 5).join(' ')}`, ...paragraphs].join('\n\n') + '\n';
}

/** @param {string} markdown */
async function serve(markdown) {
  const run = await startServer();
  res.server = run;
  const html = readFileSync(new URL('typing-page.html', import.meta.url), 'utf8')
    .replace('<!--IMPORTMAP-->', () => `<script type="importmap">${JSON.stringify(run.importMap).replace(/</g, '\\u003c')}</script>`)
    .replace('/bench/typing-page.js', '/bench/ribbon-page.js');
  const signalsCss = readFileSync(new URL('../src/signals.css', import.meta.url), 'utf8');
  const [demo] = run.server.listeners('request');
  run.server.removeAllListeners('request');
  run.server.on('request', (req, reply) => {
    const { pathname, searchParams } = new URL(req.url ?? '/', run.url);
    const page = pathname === '/bench';
    if (!page && pathname !== '/bench-document.md') return demo.call(run.server, req, reply);
    const plant = searchParams.get('plant');
    reply.writeHead(200, { 'content-type': `${page ? 'text/html' : 'text/markdown'}; charset=utf-8`, 'cache-control': 'no-store' });
    reply.end(page ? html.replace('</head>', () => `<link rel="stylesheet" href="/@app/src/provenance-marks.css">${ROOM}${plant ? `<style>${controlCss(plant, signalsCss)}</style>` : ''}</head>`) : markdown);
  });
  return run.url;
}

/** @param {Cdp} cdp @param {string} fn @param {any[]} args */
const call = (cdp, fn, ...args) => cdp.eval(`window.bench.${fn}(${args.map((a) => JSON.stringify(a)).join(',')})`);

/** Loads the page with the signals stored and the overlay off. @param {Cdp} cdp @param {string[]} errors @param {string} url @param {string} theme @param {string} [search] */
async function open(cdp, errors, url, theme, search = '') {
  await cdp.send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value: theme }] });
  await cdp.send('Page.navigate', { url: 'about:blank' }); // so that the same address loads anew
  await cdp.send('Page.navigate', { url: `${url}bench${search}` });
  await waitFor(cdp, async () => errors.length > 0 || await cdp.eval(`location.pathname === '/bench' && location.search === ${JSON.stringify(search)} && !!window.bench`), 'the page', 60_000);
  if (errors.length) throw new Error(`page error while loading: ${errors[0]}`);
  const { lines, ...info } = await call(cdp, 'info');
  if (!equal(info, { viewport: VIEWPORT, theme, blocks: BLOCKS, headings: [0] }) || lines.slice(1).some((/** @type {number} */ n) => n < 3)) {
    throw new Error(`not the stated viewport, theme and blocks: ${JSON.stringify({ ...info, lines })}`);
  }
  await call(cdp, 'store', signals());
}

/** The row's premises that a page can show; a false one stops the run. @param {Cdp} cdp */
async function premises(cdp) {
  const p = await call(cdp, 'premises');
  const left = Math.min(...p.left);
  if (left < 17 || !equal(p.blocks, [{ position: 'relative', border_left: '0px', padding_left: '0px', before: 'none' }]) || !equal(p.overflow, ['visible'])) {
    throw new Error(`blocked, a premise is false: ${JSON.stringify(p)}`);
  }
  return { smallest_left_edge_px: left, every_block: p.blocks[0], overflow_around: p.overflow };
}

/** Screenshots of all blocks, a group at a time. @param {Cdp} cdp @param {string} name for --shots @returns {Promise<Seen[]>} */
async function capture(cdp, name) {
  /** @type {Seen[]} */
  const out = [];
  while (out.length < BLOCKS) {
    const from = out.length;
    const at = await call(cdp, 'group', from);
    const file = Buffer.from((await cdp.send('Page.captureScreenshot', { format: 'png' })).data, 'base64');
    if (shots) writeFileSync(join(shots, `ribbon-${name}-from-${from}.png`), file);
    const shot = decodePng(file);
    if (shot.width !== VIEWPORT.width || shot.height !== VIEWPORT.height) throw new Error(`the screenshot is ${shot.width}x${shot.height}`);
    const page = shot.at(at.page[0], at.page[1]);
    out.push(...at.blocks.map((/** @type {any} */ b) => ({ ...b, page, shot })));
  }
  return out;
}

/** The five states one after the other: what is there at the top of the page, and the transactions. @param {Cdp} cdp @param {(step: typeof STEPS[number]) => Promise<void>} [then] */
async function walk(cdp, then = async () => {}) {
  const places = [await call(cdp, 'start')];
  const sent = [];
  for (const [i, step] of STEPS.entries()) {
    if (i) {
      const s = await call(cdp, 'select', step.on, step.level);
      places.push(s.place);
      sent.push(s.sent);
    }
    const selected = await call(cdp, 'selected');
    if (!equal(selected, { on: step.on, overlay: 'moves', level: step.level })) throw new Error(`not the stated selection at ${step.name}: ${JSON.stringify(selected)}`);
    await then(step);
  }
  return { places, sent };
}
/** @param {string} name */
const stepOf = (name) => /** @type {typeof STEPS[number]} */ (STEPS.find((s) => s.name === name));

/** @param {Cdp} cdp @param {string[]} errors @param {string} url @param {string} theme */
async function inTheme(cdp, errors, url, theme) {
  await open(cdp, errors, url, theme);
  const stated = await premises(cdp);
  /** @type {Record<string, Seen[]>} */
  const seen = {};
  const before = await call(cdp, 'markdown');
  const { places, sent } = await walk(cdp, async (step) => { seen[step.name] = await capture(cdp, `${theme}-${step.name.replace(' ', '-')}`); });
  const document = judgeText(before, await call(cdp, 'markdown'), sent);
  const judged = (/** @type {string[]} */ names) => names.flatMap((n) => judgeStep(stepOf(n), seen[n]));
  const shape = judged(['section', 'section again']);
  const levels = judged(['off', 'paragraph', 'off again']);
  const tint = [['off', 'section'], ['off again', 'section again']].flatMap(([off, on]) => judgeTint(seen[off], seen[on]).map((b) => ({ step: on, ...b })));
  const place = judgeSteps(places);

  if (await call(cdp, 'marks', true) !== BLOCKS) throw new Error('not every block shows the provenance mark');
  const off = await capture(cdp, `${theme}-marks-off`);
  await call(cdp, 'select', true, 'section');
  const on = await capture(cdp, `${theme}-marks-section`);
  const provenance = judgeProvenance(off, on);
  const beside = judgeStep(stepOf('section'), on); // the ribbon is there while the bars are read
  const alive = await call(cdp, 'shiftObserverAlive');

  await open(cdp, errors, url, theme, '?plant=solid');
  await call(cdp, 'select', true, 'section');
  const solid = judgeStep(stepOf('section'), await capture(cdp, `${theme}-control-solid`));
  await open(cdp, errors, url, theme, '?plant=border');
  const border = judgeSteps((await walk(cdp)).places);
  await open(cdp, errors, url, theme, '?plant=level');
  await call(cdp, 'select', true, 'paragraph');
  const level = judgeStep(stepOf('paragraph'), await capture(cdp, `${theme}-control-level`));
  if (errors.length) throw new Error(`page error: ${errors[0]}`);
  const boxes = places[0].blocks.map((/** @type {any} */ b) => b.box);
  return { theme, premises: stated,
    faults: { shape: count(shape), tint: count(tint), levels: count(levels), place: count(place), provenance: count(provenance) + count(beside), document: count([document]) },
    shift_observer_alive: alive,
    controls: { solid: solidCaught(solid), border: borderCaught(border), level: levelCaught(level) },
    gaps_below_each_block_px: boxes.slice(1).map((/** @type {number[]} */ b, /** @type {number} */ i) => Math.round((b[1] - boxes[i][3]) * 100) / 100),
    shape, tint, levels, place, provenance, ribbon_beside_provenance: beside, document, controls_detail: { solid, border, level } };
}

async function main() {
  const bin = findChrome();
  if (!bin) throw new Error('no Chromium found (set CHROME_BIN)');
  if (shots) {
    if (shots === REPO_DIR || shots.startsWith(REPO_DIR + sep)) throw new Error('screenshots belong outside the repository');
    mkdirSync(shots, { recursive: true });
  }
  const git = (/** @type {string[]} */ ...a) => execFileSync('git', a, { cwd: REPO_DIR, encoding: 'utf8' }).trim();
  if (!trial && git('status', '--porcelain')) throw new Error('the full run needs a clean commit');
  if (!trial && existsSync(outFile)) throw new Error('a record already exists: one full run');
  const commit = git('rev-parse', 'HEAD');
  const url = await serve(fixture());
  const started = new Date().toISOString();
  const { cdp, errors } = await connect(bin, 're03-ribbon-chrome-');
  const { product: browser } = await cdp.send('Browser.getVersion');
  await cdp.send('Inspector.enable');
  await cdp.send('Emulation.setDeviceMetricsOverride', { width: VIEWPORT.width, height: VIEWPORT.height, deviceScaleFactor: VIEWPORT.scale, mobile: false });
  const died = new Promise((_, reject) => { // a dead page or browser never answers the request that is waiting
    cdp.listeners.push((method) => { if (method === 'Inspector.targetCrashed') reject(new Error('the page crashed')); });
    res.ws?.addEventListener('close', () => reject(new Error('the browser connection closed')));
    setTimeout(() => reject(new Error(`the run did not end in ${LIMIT_MS / 60_000} minutes`)), LIMIT_MS).unref();
  });
  Object.assign(record, {
    item: 'RE-03, first part: the margin ribbon of the section level', environment: 'headless Chromium over CDP; made-up signals, no analysis produced them; no person judged whether the ribbon can be read (G-09)',
    document: 'LLM-built synthetic, generated deterministically in memory (words of bench/fp03-profile.js): block 0 a heading of five words, blocks 1 to 11 paragraphs of 100 words',
    page: `bench/typing-page.html with provenance-marks.css and the bench's own ${ROOM}`, signals: signals(),
    stated: { ribbon: 'left -12px, width 4px, the block\'s height; confirmed solid, provisional 6px on and 4px off from the top; weak 55% of the colour', read_at_px: RIBBON, tolerance_of_255: TOLERANCE, viewport: VIEWPORT, themes: THEMES },
    notes: {
      shape: 'section level, both times it is selected: rows of the ribbon\'s middle column that have the stated colour, the colour of the background 6 px further left, or another; in a broken ribbon the row on either side of each change may be any mix of the two, every other row is fixed. largest_difference_of_fixed_rows is of 255, against the unrounded colour',
      tint: 'pixels of each block\'s own box that differ between the overlay off and the section level',
      levels: 'the same column with the overlay off and at the paragraph level: background only, and the stated attributes',
      place: 'each step against the one before, at 0.01 px, at the top of the page: boxes of the blocks and of every text line, a number per block node, scroll size, layout-shift entries (Chromium reports only shifts inside the viewport and not the smallest ones; shift_observer_alive: a block put above the editor did give an entry)',
      provenance: 'RE-12\'s marks on, every block machine: rows of the bar\'s middle column that differ between the overlay off and the section level',
      controls: 'solid: per block, a provisional one was reported without its gaps and no other one was reported; border: per step, text lines were reported moved; level: per block, a ribbon was reported on one with a signal and on no other',
    },
    commit, browser, node: process.version, os: `${platform()} ${release()}`,
    math_threads: Object.fromEntries(['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'].map((k) => [k, process.env[k] ?? null])),
    started, reading: 'not finished', runs: [],
  });
  await Promise.race([(async () => {
    for (const theme of THEMES) {
      const run = await inTheme(cdp, errors, url, theme);
      record.runs.push(run);
      console.log(theme, JSON.stringify({ faults: run.faults, alive: run.shift_observer_alive, controls: run.controls, premises: run.premises, gaps: run.gaps_below_each_block_px }));
    }
  })(), died]);
  record.ended = new Date().toISOString();
  record.reading = reading(record.runs);
  await stopBrowser();
  if (!trial) save();
  else if (shots) writeFileSync(join(shots, 'trial.json'), JSON.stringify(record, null, 1) + '\n');
  console.log(record.reading);
  return record.reading === PASS ? 0 : 1;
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
  console.error(`bench failed: ${text(err)}`);
  if (!trial && record.reading === 'not finished') {
    record.reading = `not finished: ${text(err)}`;
    save();
  }
  await finish(1);
}
