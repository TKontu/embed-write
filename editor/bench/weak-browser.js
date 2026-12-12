// @ts-check
// RE-08, with LG-04's floor for weak signals: a low-confidence signal shows a weaker mark and the text keeps its
// full colour, in both themes, in real headless Chromium. Synthetic LLM-built text, made-up signals, placeholder
// colours; whether a person sees a weak mark is G-09's. Rule: docs/todo-05-visualization.md, in weak-rule.js.
// Developer bench, unwired by design; CI has no browser.
// Usage, under a cpu:2 lease: npm run bench:weak                 the one full run, at a clean commit
//                             npm run bench:weak -- --trial      the same without a record
//                             ... --shots DIR                    also saves every screenshot
// serve, call, screenshot, open, fixture and the shutdown are copied from fit-browser.js, which runs on import.
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { platform, release } from 'node:os';
import { join } from 'node:path';
import { connect, findChrome, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';
import { REPO_DIR, startServer } from '../demo/server.js';
import { syntheticMarkdown } from './fp03-profile.js';
import { KIND_COLOURS, TOLERANCE, decodePng } from './state-rule.js';
import { FLOOR, KINDS, LEVELS, MIXES, STATES, STRENGTHS, THEMES, controlCss, judgeBlock, judgeWeaker, oldRuleCaught, readBlock, reading, sameLookCaught } from './weak-rule.js';

/** @typedef {import('../demo/cdp.js').Cdp} Cdp @typedef {import('./weak-rule.js').Theme} Theme */
const WORDS_PER_BLOCK = 100;
const SPACING = 24;
const VIEWPORT = { width: 1366, height: 768, scale: 1 };
const LIMIT_MS = 10 * 60_000;
const outFile = join(REPO_DIR, 'experiments', 'results', 'RE-08-weak-signal-browser.json');
const trial = process.argv.includes('--trial');
const shotsAt = process.argv.indexOf('--shots');
const shots = shotsAt >= 0 ? process.argv[shotsAt + 1] : null;
const text = (/** @type {unknown} */ err) => (err instanceof Error ? err.message : String(err));

/** @type {Record<string, any>} */
const record = {};
/** Keeps the record of a full run; one that did not pass goes under another name. */
function save() {
  let name = outFile;
  for (let n = 1; record.reading !== 'both parts pass' && (name === outFile || existsSync(name)); n += 1) name = outFile.replace(/\.json$/, `-failed-${n}.json`);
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

/** One paragraph, the same for every block: one per kind, state and strength, and one without a signal. */
function fixture() {
  const words = syntheticMarkdown(WORDS_PER_BLOCK * 3).markdown.split('\n\n').filter((b) => !/^[#`]/.test(b)).join(' ').replace(/\./g, '').toLowerCase().split(/\s+/).slice(0, WORDS_PER_BLOCK);
  const paragraph = words.join(' ') + '.';
  return Array.from({ length: KINDS.length * STATES.length * STRENGTHS.length + 1 }, () => paragraph).join('\n\n') + '\n';
}

/** @param {string} markdown */
async function serve(markdown) {
  const run = await startServer();
  res.server = run;
  const spacing = `<style>.ProseMirror > p { margin: ${SPACING}px 0; }</style>`;
  const html = readFileSync(new URL('typing-page.html', import.meta.url), 'utf8')
    .replace('<!--IMPORTMAP-->', () => `<script type="importmap">${JSON.stringify(run.importMap).replace(/</g, '\\u003c')}</script>`)
    .replace('/bench/typing-page.js', '/bench/weak-page.js');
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

/** @param {Cdp} cdp @param {string[]} errors @param {string} url @param {Theme} theme @param {string | null} plant a control's stylesheet */
async function open(cdp, errors, url, theme, plant) {
  const search = plant ? `?plant=${plant}` : '';
  await cdp.send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value: theme }] });
  await cdp.send('Page.navigate', { url: 'about:blank' }); // so that the same address loads anew
  await cdp.send('Page.navigate', { url: `${url}bench${search}` });
  await waitFor(cdp, async () => errors.length > 0 || await cdp.eval(`location.pathname === '/bench' && location.search === ${JSON.stringify(search)} && !!window.bench`), 'the page', 60_000);
  if (errors.length) throw new Error(`page error while loading: ${errors[0]}`);
  const info = await call(cdp, 'info');
  if (JSON.stringify(info.viewport) !== JSON.stringify(VIEWPORT) || info.theme !== theme || !info.one_text) throw new Error(`not the stated viewport, theme and text: ${JSON.stringify(info)}`);
  return info;
}

/** Every block of the page, judged; one screenshot per kind and one for the block without a signal. @param {Cdp} cdp @param {Theme} theme @param {string} level @param {string} name for --shots */
async function look(cdp, theme, level, name) {
  await call(cdp, 'show', level);
  /** @param {string | null} kind */
  const group = async (kind) => {
    const at = await call(cdp, 'group', kind);
    const file = Buffer.from((await cdp.send('Page.captureScreenshot', { format: 'png' })).data, 'base64');
    if (shots) writeFileSync(join(shots, `weak-${name}-${theme}-${level}-${kind ?? 'plain'}.png`), file);
    const shot = decodePng(file);
    if (shot.width !== VIEWPORT.width || shot.height !== VIEWPORT.height) throw new Error(`the screenshot is ${shot.width}x${shot.height}`);
    const background = shot.at(at.background[0], at.background[1]);
    return at.blocks.map((/** @type {any} */ b) => ({ ...readBlock(shot, b.box, b.lines), background, opacity: b.opacity, text_colour: b.text_colour, shown: b.shown }));
  };
  const [bare] = await group(null);
  if (Object.values(bare.shown).some((v) => v !== null)) throw new Error(`the block without a signal shows ${JSON.stringify(bare.shown)}`);
  const plain = judgeBlock({ ...bare, kind: null, state: null, strength: null, colour: null, plain_colour: bare.text_colour });
  const pairs = [];
  for (const kind of KINDS) {
    const blocks = await group(kind);
    for (const [i, state] of STATES.entries()) {
      const two = STRENGTHS.map((strength, j) => {
        const b = blocks[i * 2 + j];
        const want = { kind, layer: state, strength, level };
        if (JSON.stringify(b.shown) !== JSON.stringify(want)) throw new Error(`a block shows ${JSON.stringify(b.shown)}, not ${JSON.stringify(want)}`);
        return { ...b, kind, state, strength, colour: KIND_COLOURS[kind], plain_colour: bare.text_colour };
      });
      pairs.push({ kind, state, strong: judgeBlock(two[0]), weak: judgeBlock(two[1]), weaker: judgeWeaker(two[0], two[1]) });
    }
  }
  return { plain, pairs };
}

/** @param {Cdp} cdp @param {string[]} errors @param {string} url @param {Theme} theme @param {string} level */
async function atOnce(cdp, errors, url, theme, level) {
  const page = await open(cdp, errors, url, theme, null);
  const { plain, pairs } = await look(cdp, theme, level, 'marks');
  const all = [plain, ...pairs.flatMap((p) => [p.strong, p.weak])];
  await open(cdp, errors, url, theme, 'old');
  const old = (await look(cdp, theme, level, 'control-old')).pairs;
  await open(cdp, errors, url, theme, 'same');
  const same = (await look(cdp, theme, level, 'control-same')).pairs;
  if (errors.length) throw new Error(`page error: ${errors[0]}`);
  const names = (/** @type {Array<Record<string, any>>} */ faults) => [...new Set(faults.map((f) => f.fault))];
  const [oldCaught, sameCaught] = [oldRuleCaught(theme, old), sameLookCaught(same)];
  return { theme, level, page,
    text_faults: all.reduce((n, b) => n + b.text_faults.length, 0),
    mark_faults: all.reduce((n, b) => n + b.mark_faults.length, 0) + pairs.reduce((n, p) => n + p.weaker.faults.length, 0),
    controls: { old: oldCaught.map((c) => c.caught), same: sameCaught.map((c) => c.caught) },
    without_signal: plain, pairs,
    controls_detail: {
      old: old.map(({ kind, state, weak }, i) => ({ ...oldCaught[i], kind, state, opacity: weak.opacity, pixel_contrast: weak.pixel_contrast, weak_text_faults: names(weak.text_faults) })),
      same: same.map(({ kind, state, weak, weaker }, i) => ({ ...sameCaught[i], kind, state, strong_from_page: weaker.strong_from_page, weak_from_page: weaker.weak_from_page,
        weak_mark_faults: names([...weak.mark_faults, ...weaker.faults]) })) } };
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
  const { cdp, errors } = await connect(bin, 're08-weak-chrome-');
  const { product: browser } = await cdp.send('Browser.getVersion');
  await cdp.send('Inspector.enable');
  await cdp.send('Emulation.setDeviceMetricsOverride', { width: VIEWPORT.width, height: VIEWPORT.height, deviceScaleFactor: VIEWPORT.scale, mobile: false });
  const died = new Promise((_, reject) => { // a dead page or browser never answers the request that is waiting
    cdp.listeners.push((method) => { if (method === 'Inspector.targetCrashed') reject(new Error('the page crashed')); });
    res.ws?.addEventListener('close', () => reject(new Error('the browser connection closed')));
    setTimeout(() => reject(new Error(`the run did not end in ${LIMIT_MS / 60_000} minutes`)), LIMIT_MS).unref();
  });
  Object.assign(record, {
    items: 'RE-08, LG-04', environment: 'headless Chromium over CDP; made-up signals, no real analysis; no person judged whether a weak mark can be seen (G-09)',
    document: `LLM-built synthetic, generated deterministically in memory (words of bench/fp03-profile.js): one paragraph of ${WORDS_PER_BLOCK} words, the same in every block`,
    stated: { mixes: MIXES, fill_tolerance_of_255: TOLERANCE, contrast_floor: FLOOR, kind_colours: KIND_COLOURS, colours: 'the bench\'s placeholders, the same in both themes (LG-01)', viewport: VIEWPORT, themes: THEMES, levels: LEVELS },
    notes: {
      text: 'opacity is the block\'s computed value, with every value other than 1 among its ancestors and descendants; text_colour is computed and has to equal that of the block without a signal; colour_contrast is WCAG, text_colour against fill_read; pixel_read is the pixel inside the block\'s own lines of text, without its outermost ring, that differs most in luminance from the fill, and pixel_contrast its contrast (smoothed edges make it read low)',
      mark: 'fill_read is the pixel furthest from the stated mix in a 3x3 patch without text; edge_read is the edge pixel furthest from the fill, or null when every edge pixel is fill; the dash colour and pattern are reported, not checked; edge pixels under text are left out, and a side with fewer than 10 clear pixels must show a dash but need not show a gap too (as in RE-07); weaker: sum over the channels of the distance to the page, the weak fill against the strong one',
      controls: 'old, per kind and state: the weak block failed by its opacity and, when confirmed and in the light theme, by pixel_contrast too; same, per kind and state: weak drawn as strong was reported as not weaker',
    },
    commit, browser, node: process.version, os: `${platform()} ${release()}`,
    math_threads: Object.fromEntries(['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'].map((k) => [k, process.env[k] ?? null])),
    started, reading: 'not finished', runs: [],
  });
  await Promise.race([(async () => {
    for (const theme of THEMES) for (const level of LEVELS) record.runs.push(await atOnce(cdp, errors, url, theme, level));
  })(), died]);
  record.ended = new Date().toISOString();
  record.reading = reading(record.runs);
  if (trial) console.log(JSON.stringify(record, null, 1));
  else save();
  await stopBrowser();
  console.log(record.reading);
  return record.reading === 'both parts pass' ? 0 : 1;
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
