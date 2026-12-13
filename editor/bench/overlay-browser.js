// @ts-check
// RE-13: whether the demo's overlay button, its overlay and level selectors and its legend can be reached, mark the
// stated passages, can be seen and can be read, in both themes, in real headless Chromium. Synthetic LLM-built text,
// made-up labels; whether a person understands the marks is G-09's. Rule: docs/todo-05-visualization.md, in
// overlay-rule.js. Developer bench, unwired by design; CI has no browser.
// Usage, under a cpu:2 lease: npm run bench:overlay                the one full run, at a clean commit
//                             npm run bench:overlay -- --trial     the same without a record
//                             ... --premises                       with --trial: reads the premises alone
//                             ... --record NAME                    name of the recorded run (default RE-13-overlay-browser)
//                             ... --shots DIR                      also saves the screenshots, outside the repository
// save, stopBrowser, pageErrors, mouse, pressAt, place and the shutdown are copied from inspector-browser.js, which
// runs on import.
import { execFileSync } from 'node:child_process';
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { platform, release, tmpdir } from 'node:os';
import { join, resolve, sep } from 'node:path';
import { connect, findChrome, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';
import { DEFAULT_DIR, REPO_DIR, startServer } from '../demo/server.js';
import { THEMES } from './provenance-rule.js';
import { decodePng } from './state-rule.js';
import { BLOCKS, FIRST, KEPT, MARKED_PAIRS, NAMED, PAIRS, PARTS, PASS, SAMPLES, alreadyFailed, caught, controlCss, expected404, firstInView, judgeDocument, judgeKept, judgeLegend, judgeNeutral, judgeOffOn, judgeOffSentence, judgePremises, judgeReach, judgeReachAt, judgeSeen, judgeSelection, markdown, moves, nameOf, reading, referenceCss, stated } from './overlay-rule.js';

/** @typedef {import('../demo/cdp.js').Cdp} Cdp @typedef {import('./overlay-rule.js').Pair} Pair */
const VIEWPORT = { width: 1366, height: 768, scale: 1 };
const TOP_PX = 200;
const WHEEL_PX = 100;
const OPEN_MS = 10_000;
const LIMIT_MS = 10 * 60_000;
const recordAt = process.argv.indexOf('--record');
const recordName = recordAt >= 0 ? process.argv[recordAt + 1] ?? '' : 'RE-13-overlay-browser';
const outFile = join(REPO_DIR, 'experiments', 'results', `${recordName}.json`);
const trial = process.argv.includes('--trial');
const premisesOnly = trial && process.argv.includes('--premises');
const shotsAt = process.argv.indexOf('--shots');
const shots = shotsAt >= 0 ? resolve(process.argv[shotsAt + 1]) : null;
const text = (/** @type {unknown} */ err) => (err instanceof Error ? err.message : String(err));
/** The bench's own: no caret and no focus ring in the screenshots. */
const QUIET = '.editor .ProseMirror { caret-color: transparent !important; outline: none !important }';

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

/** The demo's server on temporary folders of its own, with the two samples and their labels. */
async function serve() {
  res.samples = mkdtempSync(join(tmpdir(), 're13-overlay-'));
  const dir = join(res.samples, 'samples');
  const corrections = join(res.samples, 'corrections');
  mkdirSync(dir);
  mkdirSync(corrections);
  for (const sample of SAMPLES) {
    writeFileSync(join(dir, sample), markdown());
    writeFileSync(join(dir, sample.replace(/\.md$/, '.moves.json')), JSON.stringify(moves()));
  }
  copyFileSync(join(DEFAULT_DIR, 'genre.json'), join(dir, 'genre.json'));
  const run = await startServer({ dir, correctionsDir: corrections, sectionCorrectionsDir: join(res.samples, 'section-corrections') });
  res.server = run;
  for (const sample of SAMPLES) {
    const answer = await fetch(new URL(`/api/moves/${sample}`, run.url));
    if (!answer.ok || JSON.stringify(await answer.json()) !== JSON.stringify(moves())) throw new Error(`blocked, a premise is false: the demo does not serve the sidecar of ${sample} (HTTP ${answer.status})`);
  }
  return run.url;
}

/** Runs in the page: what is read there. A thing that is not there is read as null. @param {any} demo the module demo/app.js */
function pageSide(demo) {
  const one = (/** @type {string} */ css) => /** @type {any} */ (document.querySelector(css));
  const view = () => demo.demoState.editor.view;
  const box = (/** @type {Element | Range | DOMRect} */ el) => { const r = el instanceof DOMRect ? el : el.getBoundingClientRect(); return [r.left, r.top, r.right, r.bottom]; };
  const win = () => ({ width: innerWidth, height: innerHeight, bar: one('header.bar')?.getBoundingClientRect().bottom ?? null });
  const name = (/** @type {Element | null} */ el) => (el ? `${el.tagName.toLowerCase()}${el.id ? `#${el.id}` : ''}${el.className ? `.${String(el.className).trim().replace(/\s+/g, '.')}` : ''}` : null);
  const place = (/** @type {Element | null | undefined} */ el) => {
    if (!el) return null;
    const b = box(el);
    const hit = document.elementFromPoint((b[0] + b[2]) / 2, (b[1] + b[3]) / 2);
    return { box: b, hit: !!hit && el.contains(hit), at_point: name(hit), text: el.matches('select') ? null : el.textContent };
  };
  const bar = { button: '#overlay-btn', overlay: '#overlay-select', level: '#granularity-select' };
  const blocks = () => { const v = view(); /** @type {HTMLElement[]} */ const out = []; v.state.doc.forEach((/** @type {any} */ _, /** @type {number} */ pos) => out.push(v.nodeDOM(pos))); return out; };
  const marked = () => [...view().dom.querySelectorAll('*')].filter((el) => el.getAttributeNames().some((/** @type {string} */ a) => a.startsWith('data-signal-')));
  const blockOf = (/** @type {Element} */ el) => blocks().findIndex((b) => b.contains(el));
  const marks = () => marked().map((el) => ({ block: blockOf(el), text: el.textContent, overlay: el.getAttribute('data-signal-overlay'), level: el.getAttribute('data-signal-level'), kind: el.getAttribute('data-signal-kind') }));
  const lines = (/** @type {Element | Range} */ el) => [...el.getClientRects()].map(box);
  const frame = () => new Promise((done) => { requestAnimationFrame(() => done(true)); });
  const column = () => one('aside.legend');
  /** @type {number[]} */
  const sent = [];
  /** @type {any} */
  let opened = null;
  return {
    info: () => ({ viewport: { width: innerWidth, height: innerHeight, scale: devicePixelRatio }, theme: matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light',
      blocks: blocks().length, sample: one('#samples').value, scroll: scrollY }),
    premises: () => ({ overlay_on: one('#overlay-btn')?.getAttribute('aria-pressed') === 'false', page_height: document.documentElement.scrollHeight, window_height: innerHeight }),
    /** Where the last text line of each paragraph ends, as a share of its block's width. */
    lastLines: () => blocks().flatMap((el, block) => {
      if (!el.matches('p')) return [];
      const range = document.createRange();
      range.selectNodeContents(el);
      const rects = lines(range);
      const low = Math.max(...rects.map((r) => r[3]));
      const b = box(el);
      return [{ block, share: (Math.max(...rects.filter((r) => r[3] > low - 2).map((r) => r[2])) - b[0]) / (b[2] - b[0]), height: b[3] - b[1], characters: el.textContent?.length }];
    }),
    /** Records the steps of every later transaction; says whether the wrapper sees one. */
    wrap: () => {
      const v = view();
      const { dispatch } = v;
      v.dispatch = (/** @type {any} */ tr) => { sent.push(tr.steps.length); return dispatch.call(v, tr); };
      v.dispatch(v.state.tr);
      return sent.splice(0).length === 1;
    },
    sent: () => sent,
    markdown: () => demo.demoState.editor.getMarkdown(),
    settle: () => frame().then(frame),
    scrollTo: (/** @type {number | 'end'} */ y) => { window.scrollTo(0, y === 'end' ? document.documentElement.scrollHeight : y); return scrollY; },
    reach: () => ({ places: Object.fromEntries(Object.entries(bar).map(([k, css]) => [k, place(one(css))])), window: win(), scroll: scrollY }),
    options: () => Object.fromEntries(['overlay', 'level'].map((k) => { const s = one(/** @type {any} */ (bar)[k]); return [k, s ? [...s.options].map((o) => o.value) : null]; })),
    choose: (/** @type {'overlay' | 'level'} */ which, /** @type {string} */ value) => { const s = one(bar[which]); s.value = value; s.dispatchEvent(new Event('change', { bubbles: true })); },
    shown: () => ({ marks: marks(), selects: { overlay: one(bar.overlay)?.value ?? null, level: one(bar.level)?.value ?? null }, status: one('#status')?.textContent ?? null }),
    /** Scrolls the first marked element's top to `top` px, or as near as the page can. @param {number} top */
    bring: (top) => {
      const first = marked()[0];
      if (first) window.scrollTo(0, scrollY + first.getClientRects()[0].top - top);
      return scrollY;
    },
    neutral: () => {
      const first = marked()[0];
      if (!first) return null;
      const style = getComputedStyle(first);
      return { outline: style.outlineColor, colour: style.color };
    },
    seen: () => {
      const elements = marked();
      return { window: win(), scroll: scrollY, editor: one('#editor') ? box(one('#editor')) : null, elements: elements.map((el) => ({ block: blockOf(el), lines: lines(el) })),
        blocks: [...new Set(elements.map(blockOf))].map((i) => box(blocks()[i])) };
    },
    state: () => {
      const block = blocks()[1];
      const range = document.createRange();
      range.selectNodeContents(block);
      const b = one('#overlay-btn');
      return { marks: marks(), label: b?.textContent ?? null, pressed: b?.getAttribute('aria-pressed') ?? null, boxes: blocks().map((el) => box(el)), text_left_in_block_1: range.getClientRects()[0].left, scroll: scrollY, window: win() };
    },
    open: (/** @type {string} */ sample) => { opened = demo.demoState.editor; const s = one('#samples'); s.value = sample; s.dispatchEvent(new Event('change', { bubbles: true })); },
    isOpen: (/** @type {string} */ sample) => !!demo.demoState.editor && demo.demoState.editor !== opened && one('#samples').value === sample && !!one('#status').textContent.startsWith(`Loaded ${sample}`),
    legend: () => {
      const entry = (/** @type {string} */ id) => one(`.legend-panel .legend-entry[data-signal-kind="${id}"]`);
      return { scroll_top: column()?.scrollTop ?? 0, page_scroll: scrollY, window: win(), column: column() ? box(column()) : null,
        places: Object.fromEntries(['context', 'gap', 'method', 'finding', 'other'].flatMap((id) => ['swatch', 'name', ...(id === 'other' ? [] : ['definition'])].map((part) => [`${id} ${part}`, place(entry(id)?.querySelector(`.legend-${part}`))]))) };
    },
    /** The column's scroll once it has stood still for ten frames, so that an animated scroll is over. */
    still: async () => {
      let [last, frames] = [column()?.scrollTop, 0];
      while (frames < 10) { await frame(); const now = column()?.scrollTop; frames = now === last ? frames + 1 : 0; last = now; }
      return last;
    },
    columnTop: () => { if (column()) column().scrollTop = 0; },
    style: (/** @type {string} */ css) => { const s = document.createElement('style'); s.textContent = css; document.head.append(s); },
    /** The reference stylesheet, appended last or, for null, removed. @param {string | null} css */
    reference: (css) => {
      one('#overlay-reference')?.remove();
      if (css === null) return;
      const s = document.createElement('style');
      s.id = 'overlay-reference';
      s.textContent = css;
      document.head.append(s);
    },
    stopChoosing: () => window.addEventListener('change', (e) => e.stopImmediatePropagation(), true),
  };
}

/** @param {Cdp} cdp @param {string} fn @param {any[]} args */
const call = (cdp, fn, ...args) => cdp.eval(`window.overlayCheck.${fn}(${args.map((a) => JSON.stringify(a)).join(',')})`);

/** Stops the run on any page error but the expected 404 answers. @param {string[]} errors */
function pageErrors(errors) {
  const other = errors.filter((e) => !expected404(e));
  if (other.length) throw new Error(`page error: ${other[0]}`);
}

/** @param {Cdp} cdp @param {'mouseMoved' | 'mousePressed' | 'mouseReleased'} type @param {number[]} at */
const mouse = (cdp, type, [x, y]) => cdp.send('Input.dispatchMouseEvent', { type, x, y, button: type === 'mouseMoved' ? 'none' : 'left', clickCount: type === 'mouseMoved' ? 0 : 1 });
const middle = (/** @type {number[]} */ [l, t, r, b]) => [(l + r) / 2, (t + b) / 2];

/** A fresh load of the demo at its default address with an empty storage; the mouse waits in the window's corner.
 * @param {Cdp} cdp @param {string[]} errors @param {string} url @param {string} theme */
async function open(cdp, errors, url, theme) {
  await cdp.send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value: theme }] });
  await cdp.send('Page.navigate', { url: 'about:blank' });
  await mouse(cdp, 'mouseMoved', [0, 0]);
  await cdp.send('Storage.clearDataForOrigin', { origin: new URL(url).origin, storageTypes: 'all' });
  await cdp.send('Page.navigate', { url });
  const ready = `location.href === ${JSON.stringify(url)} && document.readyState === 'complete' && import('/@app/demo/app.js').then((m) => !!m.demoState.editor && document.getElementById('status').textContent.startsWith(${JSON.stringify(`Loaded ${SAMPLES[0]}`)}))`;
  await waitFor(cdp, async () => errors.some((e) => !expected404(e)) || await cdp.eval(ready), 'the page', 60_000);
  pageErrors(errors);
  await cdp.eval(`import('/@app/demo/app.js').then((m) => { window.overlayCheck = (${pageSide})(m); })`);
  await call(cdp, 'style', QUIET);
  await call(cdp, 'settle');
  const info = await call(cdp, 'info');
  const want = { viewport: VIEWPORT, theme, blocks: BLOCKS, sample: SAMPLES[0], scroll: 0 };
  if (JSON.stringify(info) !== JSON.stringify(want)) throw new Error(`blocked, the page is not as stated: ${JSON.stringify(info)}`);
  if (!await call(cdp, 'wrap')) throw new Error('blocked: the view\'s dispatch cannot be wrapped');
}

/** Presses the overlay button with the mouse, which then goes back to its corner. @param {Cdp} cdp */
async function pressButton(cdp) {
  const { button } = (await call(cdp, 'reach')).places;
  const at = middle(button.box);
  await mouse(cdp, 'mouseMoved', at);
  await mouse(cdp, 'mousePressed', at);
  await mouse(cdp, 'mouseReleased', at);
  await mouse(cdp, 'mouseMoved', [0, 0]);
  await call(cdp, 'settle');
}
/** @param {Cdp} cdp @param {Pair} pair */
async function choose(cdp, pair) {
  for (const which of /** @type {const} */ (['overlay', 'level'])) {
    await call(cdp, 'choose', which, pair[which]);
    await call(cdp, 'settle');
  }
}

/** A screenshot of the window. @param {Cdp} cdp @param {string} [name] saved under this name with --shots */
async function shoot(cdp, name) {
  const file = Buffer.from((await cdp.send('Page.captureScreenshot', { format: 'png' })).data, 'base64');
  if (shots && name) writeFileSync(join(shots, `overlay-${name}.png`), file);
  return decodePng(file);
}

/** @param {Cdp} cdp @param {'top' | 'end'} where */
async function reachAt(cdp, where) {
  await call(cdp, 'scrollTo', where === 'end' ? 'end' : 0);
  await call(cdp, 'settle');
  return call(cdp, 'reach');
}

/** Every pair chosen and read. @param {Cdp} cdp */
async function selection(cdp) {
  /** @type {Record<string, any>} */
  const read = {};
  for (const pair of PAIRS) { await choose(cdp, pair); read[nameOf(pair)] = await call(cdp, 'shown'); }
  return { read, faults: PAIRS.flatMap((pair) => judgeSelection(pair, read[nameOf(pair)])) };
}

/** Pairs looked at with the overlay on and off, a sentence pair also with its look taken off in between. @param {Cdp} cdp @param {Pair[]} pairs @param {string} label @param {boolean} readNeutral */
async function seen(cdp, pairs, label, readNeutral = false) {
  /** @type {any[]} */
  const mark = [];
  /** @type {any[]} */
  const elsewhere = [];
  /** @type {any[]} */
  const offSentence = [];
  /** @type {Record<string, any>} */
  const figures = {};
  for (const pair of pairs) {
    const name = nameOf(pair);
    await choose(cdp, pair);
    await call(cdp, 'bring', TOP_PX);
    await call(cdp, 'settle');
    const on = await call(cdp, 'seen');
    const neutral = readNeutral && pair.level !== 'section' ? { neutral: await call(cdp, 'neutral') } : {};
    const first = await shoot(cdp, `${label}-${pair.overlay}-${pair.level}-on`);
    /** @type {any} */
    let reference = null;
    if (pair.level === 'sentence') {
      await call(cdp, 'reference', referenceCss);
      await call(cdp, 'settle');
      const under = await call(cdp, 'seen');
      const r1 = await shoot(cdp, `${label}-${pair.overlay}-${pair.level}-reference-1`);
      const r2 = await shoot(cdp, `${label}-${pair.overlay}-${pair.level}-reference-2`);
      await call(cdp, 'reference', null);
      await call(cdp, 'settle');
      reference = { first: r1, second: r2, lines: under.elements[0]?.lines ?? null, scroll: under.scroll };
    }
    await pressButton(cdp);
    const scrolled = await call(cdp, 'scrollTo', on.scroll);
    await call(cdp, 'settle');
    const off = await call(cdp, 'seen');
    const second = await shoot(cdp, `${label}-${pair.overlay}-${pair.level}-off`);
    const offMarks = reference && (await call(cdp, 'shown')).marks;
    await pressButton(cdp);
    const marks = reference && { off: offMarks, again: (await call(cdp, 'shown')).marks };
    if (marks) offSentence.push(...judgeOffSentence(pair, marks));
    const bars = [on.window.bar, off.window.bar];
    const judged = judgeSeen(pair, first, second, { ...on, window: { ...on.window, bar: bars.includes(null) ? null : Math.max(...bars) } }, reference);
    mark.push(...judged.mark);
    elsewhere.push(...judged.elsewhere);
    figures[name] = { ...judged.figures, ...neutral, first_element: on.elements[0] ?? null, editor: on.editor, scroll: [on.scroll, scrolled], bar_lower_edge: bars,
      ...(reference ? { under_the_reference: { lines: reference.lines, scroll: reference.scroll }, marks_off_and_again: marks } : {}) };
  }
  return { mark, elsewhere, offSentence, figures };
}

/** The legend at the page's present place, at `scrollTop` 0 and, with `wheel`, after each turn of the wheel. @param {Cdp} cdp @param {boolean} wheel @param {string} [label] */
async function legend(cdp, wheel, label) {
  /** @type {any[]} */
  const steps = [];
  const read = async () => {
    const step = await call(cdp, 'legend');
    const shot = await shoot(cdp, label && `${label}-${steps.length}`);
    const pixels = Object.fromEntries(Object.entries(step.places).filter(([name]) => name.endsWith('swatch')).map(([name, p]) => {
      const [x, y] = p ? middle(p.box).map(Math.floor) : [-1, -1];
      return [name, x >= 0 && y >= 0 && x < VIEWPORT.width && y < VIEWPORT.height ? shot.at(x, y) : null];
    }));
    steps.push({ ...step, pixels });
    return step;
  };
  const { column, window } = await read();
  if (!wheel || !column) return steps;
  const at = middle([column[0], Math.max(column[1], window.bar ?? 0), column[2], Math.min(column[3], VIEWPORT.height)]);
  await mouse(cdp, 'mouseMoved', at);
  for (let turns = 0; ; turns += 1) {
    if (turns === 100) throw new Error('the side column does not come to its end');
    const before = steps[steps.length - 1].scroll_top;
    await cdp.send('Input.dispatchMouseEvent', { type: 'mouseWheel', x: at[0], y: at[1], deltaX: 0, deltaY: WHEEL_PX });
    await call(cdp, 'settle');
    await call(cdp, 'still');
    if ((await read()).scroll_top === before) break;
  }
  await mouse(cdp, 'mouseMoved', [0, 0]);
  await call(cdp, 'columnTop');
  await call(cdp, 'settle');
  return steps;
}

/** The premises that are read in the page, on a load of their own. @param {Cdp} cdp @param {string[]} errors @param {string} url @param {string} theme */
async function premises(cdp, errors, url, theme) {
  await open(cdp, errors, url, theme);
  const info = await call(cdp, 'premises');
  await pressButton(cdp);
  const last_lines = await call(cdp, 'lastLines');
  const state = await call(cdp, 'state');
  pageErrors(errors);
  const read = { ...info, last_lines };
  const faults = judgePremises(read);
  if (state.marks.length) faults.push('the overlay button does not turn the overlay off');
  if (premisesOnly) console.log(theme, JSON.stringify(read), faults);
  else if (faults.length) throw new Error(`blocked, a premise is false: ${faults.join('; ')}`);
  return read;
}

/** @param {Cdp} cdp @param {string[]} errors @param {string} url @param {string} theme @param {any} genre */
async function inTheme(cdp, errors, url, theme, genre) {
  const fixed = await premises(cdp, errors, url, theme);

  await open(cdp, errors, url, theme);
  const before = await call(cdp, 'markdown');
  // 1
  const reach = { top: await reachAt(cdp, 'top'), end: await reachAt(cdp, 'end'), options: await call(cdp, 'options') };
  await call(cdp, 'scrollTo', 0);
  await call(cdp, 'settle');
  // 2
  const selected = await selection(cdp);
  // 3
  const looked = await seen(cdp, MARKED_PAIRS, theme, true);
  const neutral = MARKED_PAIRS.filter((p) => p.level !== 'section').flatMap((p) =>
    judgeNeutral(p, looked.figures[nameOf(p)].neutral, genre, theme));
  // 4
  await choose(cdp, FIRST);
  await call(cdp, 'scrollTo', 0);
  await call(cdp, 'settle');
  /** @type {Record<string, any>} */
  const states = {};
  for (const state of ['before', 'off', 'again']) {
    if (state !== 'before') await pressButton(cdp);
    states[state] = await call(cdp, 'state');
  }
  // 7
  const after = await call(cdp, 'markdown');
  const steps = await call(cdp, 'sent');
  // 5
  await choose(cdp, KEPT);
  const asked = performance.now();
  await call(cdp, 'open', SAMPLES[1]);
  let opened = false;
  while (!opened && performance.now() - asked < OPEN_MS) opened = await call(cdp, 'isOpen', SAMPLES[1]) || (await call(cdp, 'settle'), false);
  const kept = { ...await call(cdp, 'shown'), opened, ms: Math.round(performance.now() - asked) };
  pageErrors(errors);
  // 6
  await open(cdp, errors, url, theme);
  const atTop = await legend(cdp, false, `${theme}-legend-top`);
  await call(cdp, 'scrollTo', 'end');
  await call(cdp, 'settle');
  const atEnd = await legend(cdp, true, `${theme}-legend-end`);
  pageErrors(errors);
  /** @type {Record<string, any[]>} */
  const parts = { neutral, 'controls in reach': judgeReach(reach), selection: selected.faults, 'seen: the mark': looked.mark, 'seen: elsewhere': looked.elsewhere, 'off at the sentence level': looked.offSentence,
    'off and on': judgeOffOn(/** @type {any} */ (states)), kept: judgeKept(kept), legend: judgeLegend(atEnd, genre), document: judgeDocument(before, after, steps) };

  /** @type {Record<string, any>} */
  const under = {};
  await open(cdp, errors, url, theme);
  await call(cdp, 'style', controlCss.look);
  await call(cdp, 'settle');
  const a = await seen(cdp, MARKED_PAIRS.filter((p) => p.overlay === 'moves'), `${theme}-control-look`);
  under.look = { faults: a.mark, figures: a.figures };
  await open(cdp, errors, url, theme);
  await call(cdp, 'stopChoosing');
  const b = await selection(cdp);
  under.choice = { faults: b.faults };
  await open(cdp, errors, url, theme);
  await call(cdp, 'style', controlCss.legend);
  await call(cdp, 'scrollTo', 'end');
  await call(cdp, 'settle');
  under.legend = { faults: judgeLegend(await legend(cdp, true), genre) };
  await open(cdp, errors, url, theme);
  await call(cdp, 'style', controlCss.bar);
  await call(cdp, 'settle');
  const d = await reachAt(cdp, 'end');
  under.bar = { faults: judgeReachAt(d, 'end'), read: d };
  await open(cdp, errors, url, theme);
  await call(cdp, 'style', controlCss.transparent);
  await call(cdp, 'settle');
  const transparentPairs = MARKED_PAIRS.filter((p) => NAMED.transparent.names.includes(nameOf(p)));
  const e = await seen(cdp, transparentPairs, `${theme}-control-transparent`);
  under.transparent = { faults: e.mark, figures: e.figures };
  pageErrors(errors);

  const first = firstInView(atEnd);
  const topFaults = judgeLegend(atTop, genre);
  const names = (/** @type {any[]} */ faults) => [...new Set(faults.map((f) => f.of ?? f.fault))];
  return { theme, results: Object.fromEntries(PARTS.map((p) => [p, parts[p].length ? 'fail' : 'pass'])), failed: Object.fromEntries(PARTS.filter((p) => parts[p].length).map((p) => [p, names(parts[p])])),
    controls: Object.fromEntries(Object.keys(NAMED).map((c) => [c, caught(c, parts, under[c].faults)])), already_failed: alreadyFailed(parts), parts,
    figures: { premises: fixed, controls_in_reach: reach, selection: selected.read, seen: looked.figures, off_and_on: states, kept,
      legend: { at_the_end: atEnd, first_in_view_at_step: first, wheel_needed: Object.values(first).some((s) => s !== null && s > 0), at_the_top_not_judged: { not_readable: names(topFaults), faults: topFaults, read: atTop } },
      document: { steps_per_transaction: steps, markdown_characters: [before.length, after.length] } },
    controls_detail: under };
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
  const genre = JSON.parse(readFileSync(join(DEFAULT_DIR, 'genre.json'), 'utf8'));
  const url = await serve();
  const started = new Date().toISOString();
  const { cdp, errors } = await connect(bin, 're13-overlay-chrome-');
  const { product: browser } = await cdp.send('Browser.getVersion');
  await cdp.send('Inspector.enable');
  await cdp.send('Emulation.setDeviceMetricsOverride', { width: VIEWPORT.width, height: VIEWPORT.height, deviceScaleFactor: VIEWPORT.scale, mobile: false });
  const died = new Promise((_, reject) => { // a dead page or browser never answers the request that is waiting
    cdp.listeners.push((method) => { if (method === 'Inspector.targetCrashed') reject(new Error('the page crashed')); });
    res.ws?.addEventListener('close', () => reject(new Error('the browser connection closed')));
    setTimeout(() => reject(new Error(`the run did not end in ${LIMIT_MS / 60_000} minutes`)), LIMIT_MS).unref();
  });
  if (premisesOnly) {
    await Promise.race([(async () => { for (const theme of THEMES) await premises(cdp, errors, url, theme); })(), died]);
    return 0;
  }
  Object.assign(record, {
    item: recordName, bench: 'RE-13 overlay and legend checks with RE-14 neutral marks', environment: 'headless Chromium over CDP; made-up labels, no analysis produced them; no person judged whether the marks are understood (G-09)',
    document: 'LLM-built synthetic, generated deterministically (bench/overlay-rule.js): 12 blocks, level-2 headings at 0, 4 and 8, paragraphs of two sentences of 20 words',
    page: 'the demo\'s own page at its default address, served by startServer on temporary folders; an empty browser storage at each load',
    stated: { viewport: VIEWPORT, themes: THEMES, block_top_px: TOP_PX, wheel_px: WHEEL_PX, open_ms: OPEN_MS, sidecar: moves(), marks: Object.fromEntries(PAIRS.map((p) => [nameOf(p), stated(p)])), bench_style: QUIET,
      reference_style: referenceCss, controls: { ...controlCss, choice: 'a capturing change listener on window that stops the event' } },
    notes: {
      parts: 'the faults of each part; none is a pass; failed: what failed, by name',
      boxes: '[left, top, right, bottom] in CSS pixels of the window; window.bar: the top bar\'s lower edge; at_point: the topmost element in the middle of a box',
      seen: 'elements: per marked element the pixels read (its line boxes, 12 px wider to the left, in the window below the bar), how many differ by more than 2 of 255 between on and off, and the largest difference; at the sentence level those two figures are on against the first reference shot (the overlay on, reference_style in place) and are judged, on_against_off is recorded and not judged, and reference_shots_differing counts any difference at all between the two reference shots; elsewhere: the rest of #editor without the marked blocks; scroll: with the overlay on and off; bar_lower_edge: the same; the lower one is used',
      neutral: 'under each paragraph and sentence pair of seen: computed outline and text colours of the first mark; compare outline RGB to text RGB, or the stored move colour for this theme, within 2 of 255 per channel, with positive alpha',
      off_at_the_sentence_level: 'under each sentence pair of seen, marks_off_and_again: the marks after the press for the off shot and after the second press; no browser control',
      legend: 'one entry per scroll position of the side column; first_in_view_at_step: 0 is without the wheel',
      controls: 'true: every reading the control names that had passed in the run proper failed under it; already_failed: those that had failed there too, for which the control shows nothing',
      not_judged: 'text_left_in_block_1 (the first line of block 1 moves sideways with its mark), everything under at_the_top_not_judged, the mark\'s status line in kept',
    },
    commit, lease: process.env.GQ_LEASE ?? null, browser, node: process.version, os: `${platform()} ${release()}`,
    math_threads: Object.fromEntries(['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'].map((k) => [k, process.env[k] ?? null])),
    started, reading: 'not finished', expected_404: {}, runs: [],
  });
  await Promise.race([(async () => {
    for (const theme of THEMES) {
      const run = await inTheme(cdp, errors, url, theme, genre);
      record.runs.push(run);
      console.log(theme, JSON.stringify({ results: run.results, failed: run.failed, controls: run.controls, already_failed: run.already_failed, legend_at_the_top_not_readable: run.figures.legend.at_the_top_not_judged.not_readable, wheel_needed: run.figures.legend.wheel_needed }, null, 1));
    }
  })(), died]);
  pageErrors(errors);
  for (const e of errors) { const { pathname } = new URL(/** @type {string} */ (e.split(' ').pop())); record.expected_404[pathname] = (record.expected_404[pathname] ?? 0) + 1; }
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
