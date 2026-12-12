// @ts-check
// RE-05: the three fit underlines differ by shape alone (read in grey) and move nothing, in real headless
// Chromium. Synthetic LLM-built text, made-up signals; whether a person tells them apart is G-09's.
// Rule: docs/todo-05-visualization.md, in fit-rule.js. Developer bench, unwired by design; CI has no browser.
// Usage, under a cpu:2 lease: npm run bench:fit                 the one full run, at a clean commit
//                             npm run bench:fit -- --trial      the same without a record
//                             ... --shots DIR                   also saves a screenshot per level and group
// serve, call, screenshot, open and the shutdown are copied from state-browser.js, which runs on import.
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { platform, release } from 'node:os';
import { join } from 'node:path';
import { connect, findChrome, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';
import { REPO_DIR, startServer } from '../demo/server.js';
import { syntheticMarkdown } from './fp03-profile.js';
import { BAR_FLOOR, BAR_TIMES, BELOW, GREY_STEP, KINDS, LEVELS, OTHER_HUE, PAPER, SPACING, STATES, barFrom, controlCss, differing, judgeGroup,
  judgePlace, readBlock, reading, sameGrey } from './fit-rule.js';
import { FITS } from '../src/index.js';
import { KIND_COLOURS, MIX, TOLERANCE, decodePng, mix } from './state-rule.js';

/** @typedef {import('../demo/cdp.js').Cdp} Cdp */
/** Four lines of text at this viewport: 90 px, so that all blocks start at the same fraction of a pixel. */
const WORDS_PER_BLOCK = 100;
const VIEWPORT = { width: 1366, height: 768, scale: 1 };
const LIMIT_MS = 10 * 60_000;
const CHANGES = ['all get a fit', 'all lose it', 'every third one gets a fit'];
const CONTROLS = ['same', 'colour', 'border'];
const outFile = join(REPO_DIR, 'experiments', 'results', 'RE-05-fit-underline-browser.json');
const trial = process.argv.includes('--trial');
const shotsAt = process.argv.indexOf('--shots');
const shots = shotsAt >= 0 ? process.argv[shotsAt + 1] : null;
const text = (/** @type {unknown} */ err) => (err instanceof Error ? err.message : String(err));

/** The record: written when the bar is fixed, before any fit block is read, and again at the end. @type {Record<string, any>} */
const record = {};
let written = false;
function save() {
  if (trial) return;
  writeFileSync(outFile, JSON.stringify(record, null, 1) + '\n', { flag: written ? 'w' : 'wx' });
  written = true;
}
/** A run that did not pass keeps its record under another name. */
function setAside() {
  if (!written) return null;
  for (let n = 1; ; n += 1) {
    const name = outFile.replace(/\.json$/, `-failed-${n}.json`);
    if (!existsSync(name)) { renameSync(outFile, name); written = false; return name; }
  }
}

async function stopBrowser() {
  const { chrome, profile, ws } = res;
  res.ws = null; res.chrome = null; res.profile = null;
  try { ws?.close(); } catch { /* closed */ }
  await stopChrome(chrome);
  if (profile) removeDir(profile);
  if (profile && existsSync(profile)) throw new Error(`a profile folder is left: ${profile}`);
}

/** One paragraph, the same for every block: two without fit and one per value, per kind and state. */
function fixture() {
  const words = syntheticMarkdown(WORDS_PER_BLOCK * 3).markdown.split('\n\n').filter((b) => !/^[#`]/.test(b)).join(' ').replace(/\./g, '').toLowerCase().split(/\s+/).slice(0, WORDS_PER_BLOCK);
  const paragraph = words.join(' ') + '.';
  return Array.from({ length: KINDS.length * STATES.length * (2 + FITS.length) }, () => paragraph).join('\n\n') + '\n';
}

/** @param {string} markdown */
async function serve(markdown) {
  const run = await startServer();
  res.server = run;
  const spacing = `<style>.ProseMirror > p { margin: ${SPACING}px 0; }</style>`;
  const html = readFileSync(new URL('typing-page.html', import.meta.url), 'utf8')
    .replace('<!--IMPORTMAP-->', () => `<script type="importmap">${JSON.stringify(run.importMap).replace(/</g, '\\u003c')}</script>`)
    .replace('/bench/typing-page.js', '/bench/fit-page.js');
  const [demo] = run.server.listeners('request');
  run.server.removeAllListeners('request');
  run.server.on('request', (req, reply) => {
    const { pathname, searchParams } = new URL(req.url ?? '/', run.url);
    const page = pathname === '/bench';
    if (!page && pathname !== '/bench-document.md') return demo.call(run.server, req, reply);
    const plant = searchParams.get('plant');
    reply.writeHead(200, { 'content-type': `${page ? 'text/html' : 'text/markdown'}; charset=utf-8`, 'cache-control': 'no-store' });
    reply.end(page ? html.replace('</head>', () => `${spacing}${plant ? `<style>${controlCss(plant)}</style>` : ''}</head>`) : markdown);
  });
  return run.url;
}

/** @param {Cdp} cdp @param {string} fn @param {any[]} args */
const call = (cdp, fn, ...args) => cdp.eval(`window.bench.${fn}(${args.map((a) => JSON.stringify(a)).join(',')})`);
/** @param {Cdp} cdp */
const screenshot = async (cdp) => Buffer.from((await cdp.send('Page.captureScreenshot', { format: 'png' })).data, 'base64');

/** @param {Cdp} cdp @param {string[]} errors @param {string} url @param {string | null} plant a control's stylesheet */
async function open(cdp, errors, url, plant) {
  const search = plant ? `?plant=${plant}` : '';
  await cdp.send('Page.navigate', { url: 'about:blank' }); // so that the same address loads anew
  await cdp.send('Page.navigate', { url: `${url}bench${search}` });
  await waitFor(cdp, async () => errors.length > 0 || await cdp.eval(`location.pathname === '/bench' && location.search === ${JSON.stringify(search)} && !!window.bench`), 'the page', 60_000);
  if (errors.length) throw new Error(`page error while loading: ${errors[0]}`);
  const info = await call(cdp, 'info');
  if (JSON.stringify(info.viewport) !== JSON.stringify(VIEWPORT) || !info.light) throw new Error(`not the stated viewport and light theme: ${JSON.stringify(info)}`);
  if (!info.one_text || !(info.smallest_gap_px >= SPACING)) throw new Error(`blocks of different text or too close: ${JSON.stringify(info)}`);
  return info;
}

/** A screenshot of each group with its blocks' places; no pixel is read here. @param {Cdp} cdp @param {string} level @param {string} name for --shots */
async function capture(cdp, level, name) {
  await call(cdp, 'show', level, true);
  const out = [];
  for (const kind of KINDS) {
    for (const state of STATES) {
      const at = await call(cdp, 'group', kind, state);
      const want = [null, null, ...FITS];
      for (const [i, b] of at.blocks.entries()) {
        if (b.fit !== want[i] || b.kind !== kind || b.layer !== state || b.level !== level || b.opacity !== '1') throw new Error(`block ${i} of ${kind} ${state} shows ${JSON.stringify(b)}`);
        // Text and lines are snapped to whole pixels, so equal blocks look equal only at equal fractions.
        if (Math.abs((b.box[1] - at.blocks[0].box[1]) % 1) > 0.001 || b.box[0] !== at.blocks[0].box[0]) throw new Error(`block ${i} of ${kind} ${state} lies at another fraction of a pixel: ${JSON.stringify(at.blocks.map((/** @type {any} */ x) => x.box))}`);
      }
      const file = await screenshot(cdp);
      if (shots) writeFileSync(join(shots, `fit-${name}-${level}-${kind}-${state}.png`), file);
      const shot = decodePng(file);
      if (shot.width !== VIEWPORT.width || shot.height !== VIEWPORT.height) throw new Error(`the screenshot is ${shot.width}x${shot.height}`);
      out.push({ kind, state, shot, at });
    }
  }
  return out;
}
/** @typedef {Awaited<ReturnType<typeof capture>>[number]} Captured */
/** The two blocks without fit against each other, per line; reads no other block. @param {Captured} g */
const noFitCounts = ({ shot, at }) => {
  const [a, b] = at.blocks.slice(0, 2).map((/** @type {any} */ p) => readBlock(shot, p.box, p.lines).bands);
  return differing(a, b);
};
/** @param {Captured} g @param {number} bar */
const judge = ({ kind, state, shot, at }, bar) => judgeGroup({ kind, state, bar, background: shot.at(at.background[0], at.background[1]),
  blocks: at.blocks.map((/** @type {any} */ b) => ({ fit: b.fit, ...readBlock(shot, b.box, b.lines) })) });

/** The three changes, one after the other, from no fit. @param {Cdp} cdp @param {string} level */
async function changes(cdp, level) {
  await call(cdp, 'show', level, false);
  const out = [];
  for (const name of CHANGES) {
    await call(cdp, 'begin');
    await call(cdp, 'change', name);
    const { judged, updates } = await call(cdp, 'end');
    if (updates !== 1) throw new Error(`${name}: ${updates} view updates, not one`);
    const fitted = judged.wantAfter.filter((/** @type {string | null} */ f) => f !== null).length;
    out.push({ change: name, with_fit: fitted, signals: judged.wantAfter.length, ...judgePlace(judged) });
  }
  return out;
}

/** @param {Cdp} cdp @param {string[]} errors @param {string} url @param {string} level @param {Captured[]} captured @param {number} bar */
async function atLevel(cdp, errors, url, level, captured, bar) {
  const shape = captured.map((g) => judge(g, bar));
  const page = await open(cdp, errors, url, null);
  const place = await changes(cdp, level);
  const alive = await call(cdp, 'shiftObserverAlive');
  await open(cdp, errors, url, 'same');
  const same = (await capture(cdp, level, 'control-same')).map((g) => judge(g, bar));
  await open(cdp, errors, url, 'colour');
  const colour = (await capture(cdp, level, 'control-colour')).map((g) => judge(g, bar));
  await open(cdp, errors, url, 'border');
  const border = await changes(cdp, level);
  if (errors.length) throw new Error(`page error: ${errors[0]}`);
  // The colour control counts only if its own colour was on the page.
  const planted = (/** @type {typeof colour[number]} */ g) => {
    const want = sameGrey(mix(KIND_COLOURS[g.kind], MIX[g.state].fill, PAPER));
    return g.fills.filter((f) => f.fit !== null).every((f) => f.read.every((v, i) => Math.abs(v - want[i]) <= TOLERANCE));
  };
  return { level, page, shape, place,
    shape_faults: shape.reduce((n, g) => n + g.faults.length, 0), place_faults: place.reduce((n, c) => n + c.faults.length, 0),
    shift_observer_alive: alive,
    controls: { same: same.map((g) => g.between_fits.every((p) => !p.passes) && g.against_no_fit.every((p) => p.passes)),
      colour: colour.map((g) => g.against_no_fit.every((p) => !p.passes) && planted(g)),
      border: border.map((c) => c.faults.some((f) => f.fault === 'moved')) },
    controls_detail: { same: same.map(({ kind, state, against_no_fit, between_fits }) => ({ kind, state, against_no_fit, between_fits })),
      colour: colour.map(({ kind, state, against_no_fit, fills, fill_expected }) => ({ kind, state, against_no_fit, fills, fill_stated: fill_expected,
        fill_planted: sameGrey(mix(KIND_COLOURS[kind], MIX[state].fill, PAPER)) })),
      border: border.map(({ change, largest_box_difference_px, layout_shift_entries, faults }) => ({ change, largest_box_difference_px, layout_shift_entries, faults })) } };
}

async function main() {
  const bin = findChrome();
  if (!bin) throw new Error('no Chromium found (set CHROME_BIN)');
  const git = (/** @type {string[]} */ ...a) => execFileSync('git', a, { cwd: REPO_DIR, encoding: 'utf8' }).trim();
  if (!trial && git('status', '--porcelain')) throw new Error('the full run needs a clean commit');
  if (!trial && existsSync(outFile)) throw new Error('a record already exists: one full run');
  const commit = git('rev-parse', 'HEAD');
  const url = await serve(fixture());
  const started = new Date().toISOString();
  const { cdp, errors } = await connect(bin, 're05-fit-chrome-');
  const { product: browser } = await cdp.send('Browser.getVersion');
  await cdp.send('Inspector.enable');
  await cdp.send('Emulation.setDeviceMetricsOverride', { width: VIEWPORT.width, height: VIEWPORT.height, deviceScaleFactor: VIEWPORT.scale, mobile: false });
  await cdp.send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value: 'light' }] });
  const died = new Promise((_, reject) => { // a dead page or browser never answers the request that is waiting
    cdp.listeners.push((method) => { if (method === 'Inspector.targetCrashed') reject(new Error('the page crashed')); });
    res.ws?.addEventListener('close', () => reject(new Error('the browser connection closed')));
    setTimeout(() => reject(new Error(`the run did not end in ${LIMIT_MS / 60_000} minutes`)), LIMIT_MS).unref();
  });
  Object.assign(record, {
    items: 'RE-05', environment: 'headless Chromium over CDP; made-up signals, no real analysis; no person judged whether the marks can be told apart or how they read (G-09)',
    document: `LLM-built synthetic, generated deterministically in memory (words of bench/fp03-profile.js): one paragraph of ${WORDS_PER_BLOCK} words, the same in every block`,
    stated: { fits: FITS, kinds: KINDS, states: STATES, mix: MIX, fill_tolerance_of_255: TOLERANCE, grey_step: GREY_STEP, band_below_line_px: BELOW, spacing_px: SPACING, control_hue: OTHER_HUE, viewport: VIEWPORT, theme: 'light' },
    notes: {
      bar: `pixels per line; max(${BAR_TIMES} x the largest no-fit against no-fit difference over both levels, both kinds and both states, ${BAR_FLOOR}); computed and written to this file before any pixel of a fit block was read`,
      shape: 'grey = round(0.2126 R + 0.7152 G + 0.0722 B); per line of text the pixels of its band (its lower half and 6 px under it, over the block\'s width) that differ by more than 16; every pair has to exceed the bar on every line; each fit is compared with both blocks without fit; fill read is the pixel furthest from the stated mix in a 3x3 patch clear of text and bands',
      place: 'boxes of all blocks and of every text line before and after each change, at 0.01 px; node identity over every element and text node in the editor',
      layout_shift: 'Chromium reports only shifts inside the viewport and not the smallest ones; the box comparison covers the rest. shift_observer_alive: a block put above the editor did give an entry',
      controls: 'same: per kind and state, all pairs of fits failed while every fit still differed from no fit; colour: every fit failed against no fit while the planted colour was on the page; border: per change, reported as moved',
    },
    commit, browser, node: process.version, os: `${platform()} ${release()}`,
    math_threads: Object.fromEntries(['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'].map((k) => [k, process.env[k] ?? null])),
    started,
  });
  await Promise.race([(async () => {
    /** @type {Record<string, Captured[]>} */
    const captured = {};
    for (const level of LEVELS) {
      await open(cdp, errors, url, null);
      captured[level] = await capture(cdp, level, 'marks');
    }
    const noFit = LEVELS.flatMap((level) => captured[level].map((g) => ({ level, kind: g.kind, state: g.state, differing_per_line: noFitCounts(g) })));
    const bar = barFrom(noFit.flatMap((r) => r.differing_per_line));
    record.bar = { pixels_per_line: bar, fixed_at: new Date().toISOString(), no_fit_against_no_fit: noFit };
    record.reading = 'not finished: the bar is fixed, no fit block was read yet';
    save();
    console.log(`bar: ${bar} pixels per line`);
    const levels = [];
    for (const level of LEVELS) levels.push(await atLevel(cdp, errors, url, level, captured[level], bar));
    Object.assign(record, { ended: new Date().toISOString(), reading: reading(levels), levels });
  })(), died]);
  await stopBrowser();
  save();
  if (trial) console.log(JSON.stringify(record, null, 1));
  console.log(record.reading);
  if (record.reading === 'both parts pass') return 0;
  console.log(`record kept as ${setAside()}`);
  return 1;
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
  if (written) { record.reading = `not finished: ${text(err)}`; save(); }
  console.error(`bench failed: ${text(err)}; ${written ? `record kept as ${setAside()}` : 'no record written'}`);
  await finish(1);
}
