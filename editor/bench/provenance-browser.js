// @ts-check
// RE-12: the provenance marks (a solid bar beside machine text, a broken one once it was edited) can be read,
// go away, move nothing and leave the marks of the signals alone, in both themes, in real headless Chromium.
// Synthetic LLM-built text, made-up provenance and signals; whether a person notices the bar or tells solid from
// broken is G-09's. Rule: docs/todo-05-visualization.md, in provenance-rule.js. Developer bench, unwired by
// design; CI has no browser.
// Usage, under a cpu:2 lease: npm run bench:provenance                 the one full run, at a clean commit
//                             npm run bench:provenance -- --trial      the same without a record
//                             ... --shots DIR                          also saves every screenshot
// save, stopBrowser, serve, call, open and the shutdown are copied from weak-browser.js, which runs on import.
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { platform, release } from 'node:os';
import { join } from 'node:path';
import { performance } from 'node:perf_hooks';
import { EditorState } from '@milkdown/prose/state';
import { assignIds, parseMarkdown, provenanceKey, provenancePlugin } from 'docmodel';
import { CTRL, SHIFT, connect, findChrome, press, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';
import { REPO_DIR, startServer } from '../demo/server.js';
import { provenanceDecorations } from '../src/provenance-marks.js';
import { syntheticMarkdown } from './fp03-profile.js';
import { decodePng } from './state-rule.js';
import { BAR, FORMS, KINDS, PASS, THEMES, TOLERANCE, allCaught, controlCss, judgeBar, judgeInside, judgePlace, readBar, reading, solidCaught } from './provenance-rule.js';

/** @typedef {import('../demo/cdp.js').Cdp} Cdp */
const VIEWPORT = { width: 1366, height: 768, scale: 1 };
const LIMIT_MS = 10 * 60_000;
const BLOCKS = FORMS.length * KINDS.length;
const MARKED = Array.from({ length: BLOCKS }, (_, k) => k).filter((k) => k % 3 !== 0);
const WANT = Array.from({ length: BLOCKS }, (_, k) => (k % 3 === 0 ? null : KINDS[k % 3]));
const LOOKED_AT = ['table cell, first row', 'table cell, second row', 'paragraph in a quote', 'paragraph of one line'];
const outFile = join(REPO_DIR, 'experiments', 'results', 'RE-12-provenance-marks-browser.json');
const trial = process.argv.includes('--trial');
const shotsAt = process.argv.indexOf('--shots');
const shots = shotsAt >= 0 ? process.argv[shotsAt + 1] : null;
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

/** The judged page (each form as human, machine, machine-edited) and the one that is only looked at. */
function fixtures() {
  const words = syntheticMarkdown(600).markdown.split('\n\n').filter((b) => !/^[#`]/.test(b)).join(' ').replace(/\./g, '').toLowerCase().split(/\s+/);
  const some = (/** @type {number} */ from, /** @type {number} */ n) => words.slice(from, from + n).join(' ');
  const three = (/** @type {(i: number) => string} */ f, between = '\n\n') => [0, 1, 2].map(f).join(between);
  const judged = [three((i) => `${some(i * 100, 100)}.`), three((i) => `## ${some(300 + i * 5, 5)}`), three((i) => `- ${some(320 + i * 40, 40)}.`, '\n'),
    three((i) => `\`\`\`\n${three((j) => some(440 + i * 15 + j * 5, 5), '\n')}\n\`\`\``)].join('\n\n') + '\n';
  const row = (/** @type {number} */ at) => `| ${three((i) => some(at + i * 4, 4), ' | ')} |`;
  const lookedAt = [`${row(0)}\n| --- | --- | --- |\n${row(12)}`, three((i) => `> ${some(30 + i * 40, 40)}.`), three((i) => `${some(150 + i * 6, 6)}.`)].join('\n\n') + '\n';
  return { judged, lookedAt };
}

/** @param {ReturnType<typeof fixtures>} documents */
async function serve(documents) {
  const run = await startServer();
  res.server = run;
  const html = readFileSync(new URL('typing-page.html', import.meta.url), 'utf8')
    .replace('<!--IMPORTMAP-->', () => `<script type="importmap">${JSON.stringify(run.importMap).replace(/</g, '\\u003c')}</script>`)
    .replace('/bench/typing-page.js', '/bench/provenance-page.js');
  const [demo] = run.server.listeners('request');
  run.server.removeAllListeners('request');
  run.server.on('request', (req, reply) => {
    const { pathname, searchParams } = new URL(req.url ?? '/', run.url);
    const page = pathname === '/bench';
    if (!page && pathname !== '/bench-document.md') return demo.call(run.server, req, reply);
    const plant = searchParams.get('plant');
    reply.writeHead(200, { 'content-type': `${page ? 'text/html' : 'text/markdown'}; charset=utf-8`, 'cache-control': 'no-store' });
    reply.end(page ? html.replace('</head>', () => `<link rel="stylesheet" href="/@app/src/provenance-marks.css">${plant ? `<style>${controlCss(plant)}</style>` : ''}</head>`)
      : searchParams.has('looked-at') ? documents.lookedAt : documents.judged);
  });
  return run.url;
}

/** @param {Cdp} cdp @param {string} fn @param {any[]} args */
const call = (cdp, fn, ...args) => cdp.eval(`window.bench.${fn}(${args.map((a) => JSON.stringify(a)).join(',')})`);

/** @param {Cdp} cdp @param {string[]} errors @param {string} url @param {string} theme @param {string} [search] */
async function open(cdp, errors, url, theme, search = '') {
  await cdp.send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value: theme }] });
  await cdp.send('Page.navigate', { url: 'about:blank' }); // so that the same address loads anew
  await cdp.send('Page.navigate', { url: `${url}bench${search}` });
  await waitFor(cdp, async () => errors.length > 0 || await cdp.eval(`location.pathname === '/bench' && location.search === ${JSON.stringify(search)} && !!window.bench`), 'the page', 60_000);
  if (errors.length) throw new Error(`page error while loading: ${errors[0]}`);
  const info = await call(cdp, 'info');
  if (!equal(info, { viewport: VIEWPORT, theme, textblocks: BLOCKS, entries: MARKED.length })) throw new Error(`not the stated viewport, theme and blocks: ${JSON.stringify(info)}`);
}

/** One screenshot per form, with the places of its three blocks. @param {Cdp} cdp @param {string} name for --shots @param {number[]} [forms] */
async function capture(cdp, name, forms = [0, 1, 2, 3]) {
  const out = [];
  for (const form of forms) {
    const at = await call(cdp, 'group', form * 3);
    const file = Buffer.from((await cdp.send('Page.captureScreenshot', { format: 'png' })).data, 'base64');
    if (shots) writeFileSync(join(shots, `provenance-${name}-${form}.png`), file);
    const shot = decodePng(file);
    if (shot.width !== VIEWPORT.width || shot.height !== VIEWPORT.height) throw new Error(`the screenshot is ${shot.width}x${shot.height}`);
    out.push({ form, shot, page: shot.at(at.page[0], at.page[1]), blocks: at.blocks });
  }
  return out;
}
/** @typedef {Awaited<ReturnType<typeof capture>>} Captured */
/** Every captured block against the look of its kind, or of `kinds[i]`. @param {Captured} captured @param {readonly import('./provenance-rule.js').Kind[]} [kinds] */
const judge = (captured, kinds = KINDS) => captured.flatMap(({ form, shot, page, blocks }) => blocks.map((/** @type {any} */ b, /** @type {number} */ i) =>
  ({ form: FORMS[form], kind: kinds[i], text_lines: b.lines, ...judgeBar({ kind: kinds[i], text_colour: b.text_colour, page, ...readBar(shot, b.box) }) })));
const HUMAN = /** @type {const} */ (['human', 'human', 'human']);
const count = (/** @type {Array<{ faults: any[] }>} */ list) => list.reduce((n, x) => n + x.faults.length, 0);
/** What has to hold of the page's state, as a list of faults. @param {Record<string, [unknown, unknown]>} pairs read and expected */
const unlike = (pairs) => Object.entries(pairs).filter(([, [read, want]]) => !equal(read, want)).map(([fault, [read, expected]]) => ({ fault, read, expected }));

/** Before the first toggle, on, off and on again: shape, off and place. @param {Cdp} cdp @param {string} theme */
async function toggles(cdp, theme) {
  const before = await call(cdp, 'state');
  const states = [await call(cdp, 'measure')];
  const looks = [judge(await capture(cdp, `${theme}-before`), HUMAN)];
  const attributes = [{ when: 'before the first toggle', faults: unlike({ on: [before.on, false], elements: [before.elements, 0] }) }];
  const said = [];
  for (const [name, on] of /** @type {const} */ ([['on', true], ['off', false], ['on-again', true]])) {
    states.push(await call(cdp, 'toggle'));
    const s = await call(cdp, 'state');
    said.push({ after: name, faults: unlike({ on: [s.on, on], shown: [s.shown, on ? WANT : WANT.map(() => null)], 'the same Markdown': [s.markdown === before.markdown, true], provenance: [s.provenance, before.provenance] }) });
    if (!on) attributes.push({ when: 'after the second toggle', faults: unlike({ elements: [s.elements, 0] }) });
    looks.push(judge(await capture(cdp, `${theme}-${name}`), on ? KINDS : HUMAN));
  }
  return { shape: [...looks[1], ...looks[3]], off: [...looks[0], ...looks[2]], attributes, said, place: judgePlace(states, MARKED) };
}

/** The pixels inside every block, with a signal on each, with the marks off and on. @param {Cdp} cdp @param {string} theme */
async function besideSignals(cdp, theme) {
  await call(cdp, 'signals', true);
  const on = await capture(cdp, `${theme}-signals-on`);
  await call(cdp, 'toggle');
  const off = await capture(cdp, `${theme}-signals-off`);
  const blocks = on.flatMap((g, f) => g.blocks.map((/** @type {any} */ b, /** @type {number} */ i) => {
    const other = off[f].blocks[i];
    const inside = judgeInside(off[f].shot, g.shot, b.box);
    const faults = [...inside.faults, ...unlike({ 'the same place': [other.box, b.box], 'the same signal': [other.signal, b.signal],
      'has a signal': [b.signal.layer !== null && b.signal.strength !== null, true], 'mark on': [b.shown, WANT[f * 3 + i]], 'mark off': [other.shown, null] })];
    return { form: FORMS[g.form], kind: KINDS[i], signal: b.signal, ...inside, faults };
  }));
  await call(cdp, 'toggle');
  await call(cdp, 'signals', false);
  return blocks;
}

/** One letter in the machine paragraph, then the default shortcut twice, as real key presses; the marks are on. @param {Cdp} cdp @param {string} theme */
async function live(cdp, theme) {
  const start = await call(cdp, 'state');
  const steps = [{ step: 'before', blocks: judge(await capture(cdp, `${theme}-live-before`, [0])), faults: unlike({ shown: [start.shown, WANT], focus: [await call(cdp, 'cursor', 1), true] }) }];
  const edited = WANT.map((k, i) => (i === 1 ? 'machine-edited' : k));
  const kinds = /** @type {const} */ (['human', 'machine-edited', 'machine-edited']);
  await press(cdp, 'x');
  const typed = await call(cdp, 'state');
  steps.push({ step: 'one letter typed', blocks: judge(await capture(cdp, `${theme}-live-typed`, [0]), kinds),
    faults: unlike({ shown: [typed.shown, edited], 'letters added': [typed.markdown.length - start.markdown.length, 1] }) });
  for (const on of [false, true]) {
    await press(cdp, 'h', CTRL | SHIFT);
    const s = await call(cdp, 'state');
    steps.push({ step: `shortcut: ${on ? 'on' : 'off'}`, blocks: judge(await capture(cdp, `${theme}-live-${on ? 'on' : 'off'}`, [0]), on ? kinds : HUMAN),
      faults: unlike({ on: [s.on, on], shown: [s.shown, on ? edited : WANT.map(() => null)], 'the same Markdown': [s.markdown === typed.markdown, true] }) });
  }
  return steps;
}

/** A table cell, a quote, a block of one line: read and reported, not judged. @param {Cdp} cdp @param {string} theme */
async function lookAt(cdp, theme) {
  await call(cdp, 'toggle');
  return (await capture(cdp, `${theme}-looked-at`)).flatMap(({ form, shot, page, blocks }) => blocks.map((/** @type {any} */ b, /** @type {number} */ i) => {
    const where = form < 2 ? { column: -1.5, page: -4 } : {}; // a cell's bar is inside it, and so is the pixel it is compared with
    const { rows, rows_text_colour, rows_page, rows_other } = judgeBar({ kind: KINDS[i], text_colour: b.text_colour, page, ...readBar(shot, b.box, where) });
    return { what: LOOKED_AT[form], kind: KINDS[i], text_lines: b.lines, height_px: b.box[3] - b.box[1], rows, rows_text_colour, rows_page, rows_other };
  }));
}

/** @param {Cdp} cdp @param {string[]} errors @param {string} url @param {string} theme */
async function inTheme(cdp, errors, url, theme) {
  await open(cdp, errors, url, theme);
  const { shape, off, attributes, said, place } = await toggles(cdp, theme);
  const signals = await besideSignals(cdp, theme);
  const steps = await live(cdp, theme);
  const alive = await call(cdp, 'shiftObserverAlive');
  await open(cdp, errors, url, theme, '?looked-at');
  const lookedAt = await lookAt(cdp, theme);
  /** @type {Record<string, any>} */
  const planted = {};
  for (const name of ['solid', 'all']) {
    await open(cdp, errors, url, theme, `?plant=${name}`);
    await call(cdp, 'toggle');
    planted[name] = judge(await capture(cdp, `${theme}-control-${name}`));
  }
  await open(cdp, errors, url, theme, '?plant=border');
  const bordered = [await call(cdp, 'measure'), await call(cdp, 'toggle')];
  const border = judgePlace(bordered, MARKED);
  if (errors.length) throw new Error(`page error: ${errors[0]}`);
  return { theme,
    faults: { shape: count(shape) + count(said), off: count(off) + count(attributes), place: count([place]), signals: count(signals), live: count(steps) + steps.reduce((n, s) => n + count(s.blocks), 0) },
    shift_observer_alive: alive,
    controls: { solid: solidCaught(planted.solid), border: border.marked_lines_moved, all: allCaught(planted.all) },
    shape, off, attributes, after_each_toggle: said, place, beside_signals: signals, live: steps, looked_at: lookedAt,
    controls_detail: { solid: planted.solid, border: { ...border, first_line_moved_right_px: MARKED.map((k) => bordered[1].lines[k][0][0] - bordered[0].lines[k][0][0]) }, all: planted.all } };
}

/** Reported, deciding nothing: one fresh build with every textblock of the 100 000-word document machine, in Node. */
function buildTime() {
  const { markdown, words } = syntheticMarkdown(100_000);
  const doc = assignIds(parseMarkdown(markdown));
  /** @type {Array<{ node: string, kind: string, run: string }>} */
  const entries = [];
  doc.descendants((node) => { if (node.isTextblock) entries.push({ node: node.attrs.id, kind: 'machine', run: 'made-up-run' }); });
  const empty = EditorState.create({ doc, plugins: [provenancePlugin()] });
  const state = empty.apply(empty.tr.setMeta(provenanceKey, { restore: entries }));
  const runs = Array.from({ length: 5 }, () => {
    const from = performance.now();
    const marks = provenanceDecorations(state).find().length;
    const ms = performance.now() - from;
    if (marks !== entries.length) throw new Error(`${marks} marks, not ${entries.length}`);
    return Math.round(ms * 100) / 100;
  });
  return { words, machine_blocks: entries.length, runs_ms: runs, median_ms: [...runs].sort((a, b) => a - b)[2] };
}

async function main() {
  const bin = findChrome();
  if (!bin) throw new Error('no Chromium found (set CHROME_BIN)');
  const git = (/** @type {string[]} */ ...a) => execFileSync('git', a, { cwd: REPO_DIR, encoding: 'utf8' }).trim();
  if (!trial && git('status', '--porcelain')) throw new Error('the full run needs a clean commit');
  if (!trial && existsSync(outFile)) throw new Error('a record already exists: one full run');
  const commit = git('rev-parse', 'HEAD');
  const url = await serve(fixtures());
  const started = new Date().toISOString();
  const { cdp, errors } = await connect(bin, 're12-provenance-chrome-');
  const { product: browser } = await cdp.send('Browser.getVersion');
  await cdp.send('Inspector.enable');
  await cdp.send('Emulation.setDeviceMetricsOverride', { width: VIEWPORT.width, height: VIEWPORT.height, deviceScaleFactor: VIEWPORT.scale, mobile: false });
  await cdp.send('Emulation.setFocusEmulationEnabled', { enabled: true }); // for the key presses, as in redraw-browser.js
  const died = new Promise((_, reject) => { // a dead page or browser never answers the request that is waiting
    cdp.listeners.push((method) => { if (method === 'Inspector.targetCrashed') reject(new Error('the page crashed')); });
    res.ws?.addEventListener('close', () => reject(new Error('the browser connection closed')));
    setTimeout(() => reject(new Error(`the run did not end in ${LIMIT_MS / 60_000} minutes`)), LIMIT_MS).unref();
  });
  Object.assign(record, {
    items: 'RE-12', environment: 'headless Chromium over CDP; made-up provenance and signals, no machine wrote these blocks through the editor; no person judged whether the bar is noticed or solid told from broken (G-09)',
    document: 'LLM-built synthetic, generated deterministically in memory (words of bench/fp03-profile.js): a paragraph, a heading, a paragraph in a list item and a code block, each as human, machine and machine-edited',
    stated: { bar: 'position absolute, right -8px, width 3px, the block\'s height, currentColor; machine solid, machine-edited 6px on and 4px off from the top', read_at_px: BAR, tolerance_of_255: TOLERANCE, viewport: VIEWPORT, themes: THEMES },
    notes: {
      shape: 'per block, with the marks on and on again: rows of the bar\'s middle column (the block\'s right edge + 6.5 px) that have the text colour, the colour of the page 4 px further right, or another; in a broken bar the row on either side of each change may be any of them, every other row is fixed. The part also needs the stated attribute on every block, the same Markdown and the same provenance after each toggle',
      off: 'the same reading of every block as human text, before the first toggle and after the second, and no element with the attribute',
      place: 'before the first toggle against on, off and on again: the boxes of every element of the document and of every text line, at 0.01 px; a number per DOM node; scrollWidth and scrollHeight; layout-shift entries of each toggle (Chromium reports only shifts inside the viewport and not the smallest ones; shift_observer_alive: a block put above the editor did give an entry)',
      beside_signals: 'pixels of each block\'s own box that differ between the marks off and on, with a signal on every block',
      controls: 'solid: per machine-edited block, its gaps were reported missing; border: per marked block, its text lines were reported moved; all: per human block, a bar was reported',
      looked_at: 'reported, not judged; a table cell\'s bar is inside the cell and read 1.5 px from its right edge, against the pixel 4 px further left, which can be text',
    },
    commit, browser, node: process.version, os: `${platform()} ${release()}`,
    math_threads: Object.fromEntries(['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'].map((k) => [k, process.env[k] ?? null])),
    started, reading: 'not finished', runs: [],
  });
  await Promise.race([(async () => {
    for (const theme of THEMES) record.runs.push(await inTheme(cdp, errors, url, theme));
  })(), died]);
  record.ended = new Date().toISOString();
  record.reading = reading(record.runs);
  await stopBrowser();
  record.fresh_build_in_node = { deciding: 'nothing', ...buildTime() };
  if (trial) console.log(JSON.stringify(record, null, 1));
  else save();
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
