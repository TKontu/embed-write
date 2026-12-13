// @ts-check
// OV-01, OV-04 and the demo half of OV-03: whether the demo's own page shows the strip of moves with the stated
// pieces, widths and colours, keeps it shut until asked, and brings the passage named in the open-issues list into
// view without changing the document, in both themes, in real headless Chromium. Synthetic LLM-built text, made-up
// labels; whether a person finds the strip useful is G-09's. Rule: docs/todo-05-visualization.md, in
// overview-rule.js. Developer bench, unwired by design; CI has no browser.
// Usage, under a cpu:2 lease: npm run bench:overview                 the one full run, at a clean commit
//                             npm run bench:overview -- --trial      the same without a record
//                             ... --record NAME                      names the record file (letters, digits and -)
//                             ... --shots DIR                        also saves the screenshots, outside the repository
// save, stopBrowser and the shutdown are copied from ribbon-browser.js, which runs on import.
import { execFileSync } from 'node:child_process';
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { platform, release, tmpdir } from 'node:os';
import { join, resolve, sep } from 'node:path';
import { connect, findChrome, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';
import { DEFAULT_DIR, REPO_DIR, startServer } from '../demo/server.js';
import { TOLERANCE, decodePng } from './state-rule.js';
import { THEMES } from './provenance-rule.js';
import { BLOCKS, ENTRIES, PARTS, PASS, PLACE_PX, RUNS, SAMPLE, WIDTH_PX, caught, controlCss, expected404, judgeClosed, judgeColours, judgeDocument, judgeGoTo, judgeList, judgeOpen, judgePieces, judgeReturn, judgeWidths, largestMove, markdown, moves, reading, share } from './overview-rule.js';

/** @typedef {import('../demo/cdp.js').Cdp} Cdp */
const VIEWPORT = { width: 1366, height: 768, scale: 1 };
const LIMIT_MS = 5 * 60_000;
const [SECOND, LAST] = ENTRIES.flatMap((e) => (e.block === null ? [] : [e.block]));
const recordAt = process.argv.indexOf('--record');
const recordName = recordAt >= 0 ? process.argv[recordAt + 1] ?? '' : 'OV-01-overview-browser';
const outFile = join(REPO_DIR, 'experiments', 'results', `${recordName}.json`);
const trial = process.argv.includes('--trial');
const shotsAt = process.argv.indexOf('--shots');
const shots = shotsAt >= 0 ? resolve(process.argv[shotsAt + 1]) : null;
const text = (/** @type {unknown} */ err) => (err instanceof Error ? err.message : String(err));

/** @type {Record<string, any>} */
const record = {};
/** Keeps the record of a run; one that did not finish goes under another name. @param {boolean} finished */
function save(finished) {
  let name = outFile;
  for (let n = 1; !finished && (name === outFile || existsSync(name)); n += 1) name = outFile.replace(/\.json$/, `-unfinished-${n}.json`);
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

/** The demo's server on temporary folders of its own. */
async function serve() {
  res.samples = mkdtempSync(join(tmpdir(), 'ov01-overview-'));
  const dir = join(res.samples, 'samples');
  mkdirSync(dir);
  writeFileSync(join(dir, SAMPLE), markdown());
  writeFileSync(join(dir, SAMPLE.replace(/\.md$/, '.moves.json')), JSON.stringify(moves()));
  copyFileSync(join(DEFAULT_DIR, 'genre.json'), join(dir, 'genre.json'));
  const run = await startServer({ dir, correctionsDir: join(res.samples, 'corrections'), sectionCorrectionsDir: join(res.samples, 'section-corrections') });
  res.server = run;
  return run.url;
}

/** Runs in the page: what is read there. A thing that is not there is read as null. @param {any} demo the module demo/app.js */
function pageSide(demo) {
  const one = (/** @type {string} */ css) => document.querySelector(css);
  const { view } = demo.demoState.editor;
  const box = (/** @type {Element | Range} */ el) => { const r = el.getBoundingClientRect(); return [r.left, r.top, r.right, r.bottom]; };
  const toggle = () => one('#minimap > button.minimap-toggle');
  const strip = () => one('#minimap-strip');
  const entries = () => [...document.querySelectorAll('.issues-mount > .issues > li')];
  const entryButton = (/** @type {number} */ block) => entries().map((li) => li.querySelector('button')).find((b) => b?.dataset.block === String(block)) ?? null;
  const middle = (/** @type {Element | null} */ el) => {
    if (!el?.getClientRects().length) return null;
    const [l, t, r, b] = box(el);
    const at = [(l + r) / 2, (t + b) / 2];
    return { at, hit: document.elementFromPoint(at[0], at[1]) === el };
  };
  /** @param {number} index */
  const blockElement = (index) => {
    let pos = 0;
    for (let i = 0; i < index; i += 1) pos += view.state.doc.child(i).nodeSize;
    return view.nodeDOM(pos);
  };
  /** @type {number[]} */
  const sent = [];
  return {
    info: () => ({ viewport: { width: innerWidth, height: innerHeight, scale: devicePixelRatio }, theme: matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light',
      blocks: view.state.doc.childCount, types: [...new Set(Array.from({ length: view.state.doc.childCount }, (_, i) => `${i ? 'others' : 'first'} ${view.state.doc.child(i).type.name}`))],
      strip: !!strip(), list: !!one('.issues-mount > .issues'), scroll: scrollY }),
    /** Records the steps of every later transaction; says whether the wrapper sees one. */
    wrap: () => {
      const { dispatch } = view;
      view.dispatch = (/** @type {any} */ tr) => { sent.push(tr.steps.length); return dispatch.call(view, tr); };
      view.dispatch(view.state.tr);
      return sent.splice(0).length === 1;
    },
    toggle: () => (toggle() ? { label: toggle()?.textContent, expanded: toggle()?.getAttribute('aria-expanded'), strip_boxes: strip()?.getClientRects().length ?? null } : null),
    strip: () => {
      const s = strip();
      if (!s?.getClientRects().length) return { box: null, inner: 0, pieces: [] };
      const b = box(s);
      return { box: b, inner: b[2] - b[0] - 2, pieces: [...document.querySelectorAll('#minimap-strip > .minimap-segment')].map((p) => {
        const r = box(p);
        return { move: p.classList.contains('minimap-unlabeled') ? 'unlabeled' : p.getAttribute('data-signal-kind'), start: Number(p.getAttribute('data-start')), count: Number(p.getAttribute('data-count')), left: r[0], width: r[2] - r[0] };
      }) };
    },
    blocks: () => Array.from({ length: view.state.doc.childCount }, (_, i) => box(blockElement(i))),
    list: () => entries().map((li) => {
      const button = li.querySelector('button');
      return { kind: li.dataset.kind ?? '', text: li.textContent, button: !!button, block: button ? Number(button.dataset.block) : null };
    }),
    toggleAt: () => middle(toggle()),
    entryAt: (/** @type {number} */ block) => middle(entryButton(block)),
    /** The click handler, with the button out of view. @param {number} block */
    callEntry: (block) => {
      const button = entryButton(block);
      const bottom = button?.getBoundingClientRect().bottom ?? null;
      button?.click();
      return bottom;
    },
    scroll: (/** @type {'top' | 'bottom'} */ to) => { window.scrollTo(0, to === 'top' ? 0 : document.documentElement.scrollHeight); return scrollY; },
    arrival: (/** @type {number} */ block) => {
      const el = blockElement(block);
      const first = el && document.createTreeWalker(el, NodeFilter.SHOW_TEXT).nextNode();
      const range = document.createRange();
      if (first) range.selectNodeContents(first);
      const r = first ? range.getClientRects()[0] : null;
      const hit = r ? document.elementFromPoint((r.left + r.right) / 2, (r.top + r.bottom) / 2) : null;
      const { $from, $to } = view.state.selection;
      return { selection: [$from.index(0), $to.index(0)], focus: document.activeElement === view.dom, line: r ? [r.left, r.top, r.right, r.bottom] : null,
        viewport: [innerWidth, innerHeight], inside: !!hit && el.contains(hit), at_point: hit ? `${hit.tagName.toLowerCase()}${hit.id ? `#${hit.id}` : ''}${hit.className ? `.${String(hit.className).trim().replace(/\s+/g, '.')}` : ''}` : null,
        scroll: scrollY, top_bar_bottom: one('header.bar')?.getBoundingClientRect().bottom ?? null };
    },
    style: (/** @type {string} */ css) => { const s = document.createElement('style'); s.textContent = css; document.head.append(s); },
    settle: () => new Promise((done) => { requestAnimationFrame(() => requestAnimationFrame(() => done(true))); }),
    markdown: () => demo.demoState.editor.getMarkdown(),
    sent: () => sent,
  };
}

/** @param {Cdp} cdp @param {string} fn @param {any[]} args */
const call = (cdp, fn, ...args) => cdp.eval(`window.overviewCheck.${fn}(${args.map((a) => JSON.stringify(a)).join(',')})`);

/** Stops the run on any page error but the expected 404 answers. @param {string[]} errors */
function pageErrors(errors) {
  const other = errors.filter((e) => !expected404(e));
  if (other.length) throw new Error(`page error: ${other[0]}`);
}

/** A fresh load of the demo at its default address. @param {Cdp} cdp @param {string[]} errors @param {string} url @param {string} theme */
async function open(cdp, errors, url, theme) {
  await cdp.send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value: theme }] });
  await cdp.send('Page.navigate', { url: 'about:blank' });
  await cdp.send('Page.navigate', { url });
  const ready = `location.href === ${JSON.stringify(url)} && document.readyState === 'complete' && import('/@app/demo/app.js').then((m) => !!m.demoState.editor && document.getElementById('samples').value === ${JSON.stringify(SAMPLE)} && !!document.querySelector('.issues-mount > .issues'))`;
  await waitFor(cdp, async () => errors.some((e) => !expected404(e)) || await cdp.eval(ready), 'the page', 60_000);
  pageErrors(errors);
  await cdp.eval(`import('/@app/demo/app.js').then((m) => { window.overviewCheck = (${pageSide})(m); })`);
  await call(cdp, 'settle');
  const info = await call(cdp, 'info');
  const stated = { viewport: VIEWPORT, theme, blocks: BLOCKS, types: ['first heading', 'others paragraph'], strip: true, list: true, scroll: 0 };
  if (JSON.stringify(info) !== JSON.stringify(stated)) throw new Error(`blocked, a premise is false: ${JSON.stringify(info)}`);
  if (!await call(cdp, 'wrap')) throw new Error('blocked, a premise is false: the view\'s dispatch cannot be wrapped');
}

/** A real mouse click at the middle of a button; says whether the button was the topmost element there. @param {Cdp} cdp @param {{ at: number[], hit: boolean } | null} target */
async function click(cdp, target) {
  if (!target) return null;
  const at = { x: target.at[0], y: target.at[1], button: 'left', clickCount: 1 };
  await cdp.send('Input.dispatchMouseEvent', { ...at, type: 'mouseMoved', button: 'none', clickCount: 0 });
  await cdp.send('Input.dispatchMouseEvent', { ...at, type: 'mousePressed' });
  await cdp.send('Input.dispatchMouseEvent', { ...at, type: 'mouseReleased' });
  await call(cdp, 'settle');
  return target;
}
const clickToggle = async (/** @type {Cdp} */ cdp) => click(cdp, await call(cdp, 'toggleAt'));
const clickEntry = async (/** @type {Cdp} */ cdp, /** @type {number} */ block) => click(cdp, await call(cdp, 'entryAt', block));

/** The open strip with the pixel in the middle of each piece and the page's beside the strip. @param {Cdp} cdp @param {string} name */
async function readStrip(cdp, name) {
  const strip = await call(cdp, 'strip');
  const file = Buffer.from((await cdp.send('Page.captureScreenshot', { format: 'png' })).data, 'base64');
  if (shots) writeFileSync(join(shots, `overview-${name}.png`), file);
  const shot = decodePng(file);
  if (shot.width !== VIEWPORT.width || shot.height !== VIEWPORT.height) throw new Error(`the screenshot is ${shot.width}x${shot.height}`);
  const pixel = (/** @type {number} */ x, /** @type {number} */ y) => { try { return shot.at(Math.floor(x), Math.floor(y)); } catch { return null; } };
  if (!strip.box) return { ...strip, beside: null };
  const y = (strip.box[1] + strip.box[3]) / 2;
  for (const p of strip.pieces) p.pixel = pixel(p.left + p.width / 2, y);
  return { ...strip, beside: pixel(strip.box[0] - 8, y) };
}

/** @param {Cdp} cdp @param {string[]} errors @param {string} url @param {string} theme @param {Record<string, string>} colours */
async function inTheme(cdp, errors, url, theme, colours) {
  await open(cdp, errors, url, theme);
  const before = await call(cdp, 'markdown');
  const boxes = await call(cdp, 'blocks');
  const closed = await call(cdp, 'toggle');

  const firstClick = await clickToggle(cdp);
  const opened = await call(cdp, 'toggle');
  const strip = await readStrip(cdp, `${theme}-open`);
  const pushed = largestMove(boxes, await call(cdp, 'blocks'));

  const secondClick = await clickToggle(cdp);
  const back = await call(cdp, 'blocks');
  const closedAgain = await call(cdp, 'toggle');
  const list = await call(cdp, 'list');

  const lastClick = await clickEntry(cdp, LAST);
  const toLast = await call(cdp, 'arrival', LAST);
  await call(cdp, 'scroll', 'top');
  await call(cdp, 'settle');
  const thirdClick = await clickEntry(cdp, SECOND);
  const toSecond = await call(cdp, 'arrival', SECOND);
  const bottom = await call(cdp, 'scroll', 'bottom');
  await call(cdp, 'settle');
  const buttonBottom = await call(cdp, 'callEntry', SECOND);
  await call(cdp, 'settle');
  const up = await call(cdp, 'arrival', SECOND);
  if (shots) writeFileSync(join(shots, `overview-${theme}-up.png`), Buffer.from((await cdp.send('Page.captureScreenshot', { format: 'png' })).data, 'base64'));
  const steps = await call(cdp, 'sent');
  const after = await call(cdp, 'markdown');
  pageErrors(errors);
  const parts = { closed: judgeClosed(closed), 'open: toggle': judgeOpen(opened), pieces: judgePieces(strip.pieces), widths: judgeWidths(strip), colours: judgeColours(strip, colours),
    'closed again': judgeReturn(boxes, back), list: judgeList(list), 'go to last': judgeGoTo(LAST, toLast), 'go to second': judgeGoTo(SECOND, toSecond), 'go up': judgeGoTo(SECOND, up), document: judgeDocument(before, after, steps) };

  await open(cdp, errors, url, theme);
  await call(cdp, 'style', controlCss.open);
  await call(cdp, 'settle');
  const a = judgeClosed(await call(cdp, 'toggle'));
  await open(cdp, errors, url, theme);
  await call(cdp, 'style', controlCss.widths);
  await clickToggle(cdp);
  const b = judgeWidths(await readStrip(cdp, `${theme}-control-widths`));
  await open(cdp, errors, url, theme);
  await clickEntry(cdp, LAST);
  await call(cdp, 'style', controlCss.cover);
  await call(cdp, 'settle');
  const c = await call(cdp, 'arrival', LAST);
  await open(cdp, errors, url, theme);
  await call(cdp, 'style', controlCss.colours);
  await clickToggle(cdp);
  const d = judgeColours(await readStrip(cdp, `${theme}-control-colours`), colours);
  pageErrors(errors);

  return { theme, page: strip.beside, results: Object.fromEntries(PARTS.map((p) => [p, /** @type {Record<string, any[]>} */ (parts)[p].length ? 'fail' : 'pass'])),
    controls: { open: caught.open(a), widths: caught.widths(b), cover: caught.cover(LAST, toLast, c), colours: caught.colours(d) },
    cover_already_failed_without_the_control: !toLast.inside,
    parts,
    figures: { closed, opened, strip: { box: strip.box, inner: strip.inner, beside: strip.beside, pieces: strip.pieces.map((/** @type {any} */ p, /** @type {number} */ i) => ({ ...p, share: RUNS[i] ? share(strip.inner, i) : null })) },
      closed_again: { toggle: closedAgain, largest_move_px: largestMove(boxes, back), largest_move_while_open_px: pushed }, list,
      go_to: { last: toLast, second: toSecond, up: { ...up, from_scroll: bottom, button_bottom_before: buttonBottom } },
      button_hit: { toggle: [firstClick, secondClick].map((t) => t?.hit ?? null), entries: [lastClick, thirdClick].map((t) => t?.hit ?? null) },
      steps_per_transaction: steps, markdown_characters: [before.length, after.length] },
    controls_detail: { open: a, widths: b, cover: c, colours: d } };
}

async function main() {
  if (!/^(?!--)[A-Za-z0-9-]+$/.test(recordName)) throw new Error('--record needs a name of letters, digits and -');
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
  const colours = JSON.parse(readFileSync(join(DEFAULT_DIR, 'genre.json'), 'utf8')).legend.colors;
  const url = await serve();
  const started = new Date().toISOString();
  const { cdp, errors } = await connect(bin, 'ov01-overview-chrome-');
  const { product: browser } = await cdp.send('Browser.getVersion');
  await cdp.send('Inspector.enable');
  await cdp.send('Emulation.setDeviceMetricsOverride', { width: VIEWPORT.width, height: VIEWPORT.height, deviceScaleFactor: VIEWPORT.scale, mobile: false });
  const died = new Promise((_, reject) => { // a dead page or browser never answers the request that is waiting
    cdp.listeners.push((method) => { if (method === 'Inspector.targetCrashed') reject(new Error('the page crashed')); });
    res.ws?.addEventListener('close', () => reject(new Error('the browser connection closed')));
    setTimeout(() => reject(new Error(`the run did not end in ${LIMIT_MS / 60_000} minutes`)), LIMIT_MS).unref();
  });
  Object.assign(record, {
    item: 'OV-01, OV-04 and the demo half of OV-03: the overview strip, its toggle and the open-issues list of the demo', environment: 'headless Chromium over CDP; made-up labels, no analysis produced them; no person judged whether the strip is useful (G-09)',
    document: 'LLM-built synthetic, generated deterministically (bench/overview-rule.js): block 0 a heading of five words, blocks 1 to 39 paragraphs of 60 words',
    page: 'the demo\'s own page at its default address, served by startServer on temporary folders',
    stated: { pieces: RUNS, entries: ENTRIES, width_px: WIDTH_PX, place_px: PLACE_PX, colour_of_255: TOLERANCE, colours, viewport: VIEWPORT, themes: THEMES, controls: controlCss },
    notes: {
      parts: 'the faults of each part; none is a pass',
      strip: 'inner: the strip\'s box without its two 1 px borders; pixel: in the middle of the piece; beside: the page 8 px left of the strip',
      closed_again: 'largest_move_while_open_px is how far the open strip pushed the blocks; it is not judged',
      go_to: 'line: the box of the block\'s first text line in the window; at_point: the topmost element in its middle; scroll and top_bar_bottom are not judged',
      controls: 'true: the reading the control is meant for failed (widths and colours: for every piece; cover: with selection, focus and line as in the run proper)',
      cover_already_failed_without_the_control: 'not judged; true: the cover reading of this click failed in the run proper too, so the cover control meets its rule without showing that a cover is seen',
    },
    commit, browser, node: process.version, os: `${platform()} ${release()}`,
    math_threads: Object.fromEntries(['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'].map((k) => [k, process.env[k] ?? null])),
    started, reading: 'not finished', expected_404: [], runs: [],
  });
  await Promise.race([(async () => {
    for (const theme of THEMES) {
      const run = await inTheme(cdp, errors, url, theme, colours);
      record.runs.push(run);
      console.log(theme, JSON.stringify({ results: run.results, controls: run.controls, cover_already_failed_without_the_control: run.cover_already_failed_without_the_control, page: run.page }));
    }
  })(), died]);
  pageErrors(errors);
  const counts = /** @type {Record<string, number>} */ ({});
  for (const e of errors) { const { pathname } = new URL(/** @type {string} */ (e.split(' ').pop())); counts[pathname] = (counts[pathname] ?? 0) + 1; }
  record.expected_404 = counts;
  const result = reading(record.runs);
  await stopBrowser();
  record.ended = new Date().toISOString();
  record.reading = result;
  if (!trial) save(true);
  else if (shots) writeFileSync(join(shots, 'trial.json'), JSON.stringify(record, null, 1) + '\n');
  console.log(record.reading);
  return record.reading === PASS ? 0 : 1;
}

/** @param {number} code */
async function finish(code) {
  await stopBrowser();
  res.server?.server.closeAllConnections();
  if (res.samples) removeDir(res.samples);
  process.exit(code);
}
for (const sig of /** @type {const} */ (['SIGINT', 'SIGTERM'])) process.on(sig, () => finish(1));
try {
  await finish(await main());
} catch (err) {
  console.error(`bench failed: ${text(err)}`);
  if (!trial && record.reading === 'not finished') {
    record.reading = `not finished: ${text(err)}`;
    save(false);
  }
  await finish(1);
}
