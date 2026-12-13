// @ts-check
// IN-01 and the demo halves of IN-02 to IN-05: whether pointing at or clicking a marked block of the demo's page
// shows the stated facts where the reader can see them, whether the "Method" link brings its text into view, and
// whether a correction reaches the mark, the store and a fresh load without changing the document, in both themes,
// in real headless Chromium. Synthetic LLM-built text, made-up labels and flags; whether a person understands the
// panel is G-09's. Rule: docs/todo-05-visualization.md, in inspector-rule.js. Developer bench, unwired by design;
// CI has no browser.
// Usage, under a cpu:2 lease: npm run bench:inspector                the one full run, at a clean commit
//                             npm run bench:inspector -- --trial     the same without a record
//                             ... --record NAME                      names the record file (letters, digits and -)
//                             ... --shots DIR                        also saves the screenshots, outside the repository
// save, stopBrowser, serve, open and the shutdown are copied from overview-browser.js, which runs on import.
import { execFileSync } from 'node:child_process';
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { platform, release, tmpdir } from 'node:os';
import { join, resolve, sep } from 'node:path';
import { connect, findChrome, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';
import { DEFAULT_DIR, REPO_DIR, startServer } from '../demo/server.js';
import { THEMES } from './provenance-rule.js';
import { BLOCKS, SAMPLE, markdown, moves } from './overview-rule.js';
import { PARTS, PASS, STATED, STORE_FILE, WAIT_MS, alreadyFailed, caught, controlCss, expected404, judgeClick, judgeCorrect, judgeDocument, judgeInView, judgeKept, judgeMethod, judgeNothing, judgePanel, judgePoint, marked, reading, register, support } from './inspector-rule.js';

/** @typedef {import('../demo/cdp.js').Cdp} Cdp */
const VIEWPORT = { width: 1366, height: 768, scale: 1 };
const TOP_PX = 200;
const LIMIT_MS = 5 * 60_000;
const recordAt = process.argv.indexOf('--record');
const recordName = recordAt >= 0 ? process.argv[recordAt + 1] ?? '' : 'IN-01-inspector-browser';
const outFile = join(REPO_DIR, 'experiments', 'results', `${recordName}.json`);
const trial = process.argv.includes('--trial');
const shotsAt = process.argv.indexOf('--shots');
const shots = shotsAt >= 0 ? resolve(process.argv[shotsAt + 1]) : null;
const text = (/** @type {unknown} */ err) => (err instanceof Error ? err.message : String(err));
let storeDir = '';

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

/** The demo's server on temporary folders of its own, with the two made-up files beside the sample. */
async function serve() {
  res.samples = mkdtempSync(join(tmpdir(), 'in01-inspector-'));
  const dir = join(res.samples, 'samples');
  storeDir = join(res.samples, 'corrections');
  mkdirSync(dir);
  mkdirSync(storeDir);
  const beside = (/** @type {string} */ kind) => SAMPLE.replace(/\.md$/, `.${kind}.json`);
  writeFileSync(join(dir, SAMPLE), markdown());
  for (const [kind, data] of Object.entries({ moves: moves(), support: support(), register: register() })) writeFileSync(join(dir, beside(kind)), JSON.stringify(data));
  copyFileSync(join(DEFAULT_DIR, 'genre.json'), join(dir, 'genre.json'));
  const run = await startServer({ dir, correctionsDir: storeDir, sectionCorrectionsDir: join(res.samples, 'section-corrections') });
  res.server = run;
  for (const [kind, data] of Object.entries({ support: support(), register: register() })) {
    const answer = await fetch(new URL(`/api/${kind}/${SAMPLE}`, run.url));
    if (!answer.ok || JSON.stringify(await answer.json()) !== JSON.stringify(data)) throw new Error(`blocked, a premise is false: the demo does not serve the ${kind} file (HTTP ${answer.status})`);
  }
  return run.url;
}

/** What the correction store holds now. */
function readStore() {
  const files = readdirSync(storeDir).sort();
  let records = null;
  try { records = JSON.parse(readFileSync(join(storeDir, STORE_FILE), 'utf8')); } catch { /* no file, or not JSON */ }
  return { files, records };
}

/** Runs in the page: what is read there. A thing that is not there is read as null. @param {any} demo the module demo/app.js */
function pageSide(demo) {
  const one = (/** @type {string} */ css) => document.querySelector(css);
  const { view } = demo.demoState.editor;
  const box = (/** @type {Element | Range | DOMRect} */ el) => { const r = el instanceof DOMRect ? el : el.getBoundingClientRect(); return [r.left, r.top, r.right, r.bottom]; };
  const bar = () => one('header.bar')?.getBoundingClientRect().bottom ?? null;
  const win = () => ({ width: innerWidth, height: innerHeight, bar: bar() });
  const said = (/** @type {Element | null | undefined} */ el) => el?.textContent ?? null;
  const name = (/** @type {Element | null} */ el) => (el ? `${el.tagName.toLowerCase()}${el.id ? `#${el.id}` : ''}${el.className ? `.${String(el.className).trim().replace(/\s+/g, '.')}` : ''}` : null);
  const place = (/** @type {Element | null | undefined} */ el) => {
    if (!el) return null;
    const b = box(el);
    const hit = document.elementFromPoint((b[0] + b[2]) / 2, (b[1] + b[3]) / 2);
    return { box: b, hit: !!hit && el.contains(hit), at_point: name(hit), text: el.matches('select') ? null : said(el) };
  };
  const panel = () => one('.inspector');
  const inPanel = (/** @type {string} */ css) => panel()?.querySelector(css) ?? null;
  /** @type {Record<string, () => Element | null | undefined>} */
  const elements = {
    signal: () => inPanel('dd[data-field="signal"]'), value: () => inPanel('dd[data-field="value"]'), confidence: () => inPanel('dd[data-field="confidence"]'), layer: () => inPanel('dd[data-field="layer"]'),
    evidence: () => inPanel('.inspector-evidence-text'), 'candidate 1': () => panel()?.querySelectorAll('.inspector-support-candidate')[0], 'candidate 2': () => panel()?.querySelectorAll('.inspector-support-candidate')[1],
    feature: () => inPanel('.inspector-register-feature'), 'method link': () => inPanel('a[href^="#method-"]'), select: () => inPanel('.inspector-correct-select'), save: () => inPanel('.inspector-correct-save'),
  };
  /** @param {number} index @returns {HTMLElement} */
  const blockElement = (index) => {
    let pos = 0;
    for (let i = 0; i < index; i += 1) pos += view.state.doc.child(i).nodeSize;
    return view.nodeDOM(pos);
  };
  const mark = (/** @type {number} */ index) => { const el = blockElement(index); return el.matches('[data-signal-kind]') ? el : el.querySelector('[data-signal-kind]'); };
  const facts = () => {
    const p = panel();
    if (!p) return null;
    const section = p.querySelector('.inspector-register');
    return { empty: said(p.querySelector('.inspector-empty')), values: [...p.querySelectorAll('dd[data-field]')].map((dd) => [dd.getAttribute('data-field') ?? '', dd.textContent ?? '']),
      evidence: said(p.querySelector('.inspector-evidence-text')), candidates: [...p.querySelectorAll('.inspector-support-candidate')].map((li) => li.textContent ?? ''), none: said(p.querySelector('.inspector-support-none')),
      register: section ? ['feature', 'detail', 'distance'].map((k) => said(section.querySelector(`.inspector-register-${k}`))) : null, corrected: said(p.querySelector('.inspector-corrected')) };
  };
  const frame = () => new Promise((done) => { requestAnimationFrame(() => done(true)); });
  /** @type {number[]} */
  const sent = [];
  return {
    info: () => ({ viewport: { width: innerWidth, height: innerHeight, scale: devicePixelRatio }, theme: matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light',
      blocks: view.state.doc.childCount, overlay_on: one('#overlay-btn')?.getAttribute('aria-pressed') === 'false' /* pressed = off */, panel: !!panel(), scroll: scrollY,
      marks: Array.from({ length: view.state.doc.childCount }, (_, i) => i).filter((i) => mark(i)) }),
    /** Records the steps of every later transaction; says whether the wrapper sees one. */
    wrap: () => {
      const { dispatch } = view;
      view.dispatch = (/** @type {any} */ tr) => { sent.push(tr.steps.length); return dispatch.call(view, tr); };
      view.dispatch(view.state.tr);
      return sent.splice(0).length === 1;
    },
    /** Scrolls the block's top to `top` px, or as near as the page can; the middle of its first text line. @param {number} index @param {number} top */
    bring: (index, top) => {
      const el = blockElement(index);
      window.scrollTo(0, scrollY + el.getBoundingClientRect().top - top);
      const first = document.createTreeWalker(el, NodeFilter.SHOW_TEXT).nextNode();
      if (!first) return null;
      const range = document.createRange();
      range.selectNodeContents(first);
      const r = range.getClientRects()[0];
      return { at: [(r.left + r.right) / 2, (r.top + r.bottom) / 2], block_top: el.getBoundingClientRect().top };
    },
    facts,
    win,
    places: () => Object.fromEntries(Object.entries(elements).map(([k, find]) => [k, place(find())])),
    control: (/** @type {string} */ which) => place(elements[which]()),
    /** Whether the topmost element at a point is the control. @param {string} which @param {number[]} at */
    isAt: (which, at) => { const hit = document.elementFromPoint(at[0], at[1]); return !!hit && !!elements[which]()?.contains(hit); },
    /** The panel's box cut to the window below the top bar; its middle. */
    panelPart: () => {
      const p = panel();
      if (!p) return null;
      const [l, t, r, b] = box(p);
      const cut = [Math.max(l, 0), Math.max(t, bar() ?? 0), Math.min(r, innerWidth), Math.min(b, innerHeight)];
      return cut[2] > cut[0] && cut[3] > cut[1] ? [(cut[0] + cut[2]) / 2, (cut[1] + cut[3]) / 2] : null;
    },
    callClick: (/** @type {string} */ which) => { const el = /** @type {HTMLElement | null | undefined} */ (elements[which]()); el?.click(); return !!el; },
    choose: (/** @type {string} */ id) => { const s = /** @type {HTMLSelectElement | null} */ (elements.select()); if (s) s.value = id; return s?.value ?? null; },
    boxes: () => ({ panel: panel() ? box(/** @type {Element} */ (panel())) : null, side_column: one('aside.legend') ? box(/** @type {Element} */ (one('aside.legend'))) : null, window: win(), scroll: scrollY }),
    method: () => { const dt = one('#method-finding'); return { name: place(dt), definition: place(dt?.matches('dt') && dt.nextElementSibling?.matches('dd') ? dt.nextElementSibling : null) }; },
    after: () => frame().then(() => {
      const m = mark(10);
      return { facts: facts(), kind: m?.getAttribute('data-signal-kind') ?? null, colour: m ? getComputedStyle(m).getPropertyValue('--signal-color').trim() : null,
        beside: [9, 11].map((i) => mark(i)?.getAttribute('data-signal-kind') ?? null) };
    }),
    blockTop: (/** @type {number} */ index) => blockElement(index).getBoundingClientRect().top,
    selection: () => { const { $from, $to } = view.state.selection; return [$from.index(0), $to.index(0)]; },
    style: (/** @type {string} */ css) => { const s = document.createElement('style'); s.textContent = css; document.head.append(s); },
    stopPointing: () => window.addEventListener('mouseover', (e) => e.stopImmediatePropagation(), true),
    refuse: () => {
      const { fetch } = window;
      window.fetch = (url, init) => {
        const method = String(init?.method ?? (url instanceof Request ? url.method : 'GET')).toUpperCase();
        const { pathname } = new URL(url instanceof Request ? url.url : String(url), location.href);
        return method === 'PUT' && pathname.startsWith('/api/corrections/') ? Promise.resolve(new Response('', { status: 500 })) : fetch.call(window, url, init);
      };
    },
    settle: () => frame().then(frame),
    markdown: () => demo.demoState.editor.getMarkdown(),
    sent: () => sent,
  };
}

/** @param {Cdp} cdp @param {string} fn @param {any[]} args */
const call = (cdp, fn, ...args) => cdp.eval(`window.inspectorCheck.${fn}(${args.map((a) => JSON.stringify(a)).join(',')})`);

/** Stops the run on any page error but the expected 404 answers. @param {string[]} errors */
function pageErrors(errors) {
  const other = errors.filter((e) => !expected404(e));
  if (other.length) throw new Error(`page error: ${other[0]}`);
}

/** @param {Cdp} cdp @param {'mouseMoved' | 'mousePressed' | 'mouseReleased'} type @param {number[]} at */
const mouse = (cdp, type, [x, y]) => cdp.send('Input.dispatchMouseEvent', { type, x, y, button: type === 'mouseMoved' ? 'none' : 'left', clickCount: type === 'mouseMoved' ? 0 : 1 });
/** @param {Cdp} cdp @param {number[]} at */
async function pressAt(cdp, at) {
  await mouse(cdp, 'mousePressed', at);
  await mouse(cdp, 'mouseReleased', at);
}

/**
 * A fresh load of the demo at its default address. The mouse waits in the window's corner, and unless `kept` the
 * correction file is deleted first. @param {Cdp} cdp @param {string[]} errors @param {string} url @param {string} theme @param {boolean} [kept]
 */
async function open(cdp, errors, url, theme, kept = false) {
  await cdp.send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value: theme }] });
  await cdp.send('Page.navigate', { url: 'about:blank' });
  await mouse(cdp, 'mouseMoved', [0, 0]);
  if (!kept) rmSync(join(storeDir, STORE_FILE), { force: true });
  await cdp.send('Page.navigate', { url });
  const ready = `location.href === ${JSON.stringify(url)} && document.readyState === 'complete' && import('/@app/demo/app.js').then((m) => !!m.demoState.editor && document.getElementById('samples').value === ${JSON.stringify(SAMPLE)} && !!document.querySelector('.issues-mount > .issues'))`;
  await waitFor(cdp, async () => errors.some((e) => !expected404(e)) || await cdp.eval(ready), 'the page', 60_000);
  pageErrors(errors);
  await cdp.eval(`import('/@app/demo/app.js').then((m) => { window.inspectorCheck = (${pageSide})(m); })`);
  await call(cdp, 'settle');
  const info = await call(cdp, 'info');
  const stated = { viewport: VIEWPORT, theme, blocks: BLOCKS, overlay_on: true, panel: true, scroll: 0, marks: marked() };
  if (JSON.stringify(info) !== JSON.stringify(stated)) throw new Error(`blocked, a premise is false: ${JSON.stringify(info)}`);
  if (!await call(cdp, 'wrap')) throw new Error('blocked, a premise is false: the view\'s dispatch cannot be wrapped');
}

/** Points at the middle of a block's first text line. @param {Cdp} cdp @param {number} block */
async function point(cdp, block) {
  const target = await call(cdp, 'bring', block, TOP_PX);
  if (!target) throw new Error(`block ${block} has no text`);
  await mouse(cdp, 'mouseMoved', target.at);
  await call(cdp, 'settle');
  return target;
}
/** @param {Cdp} cdp @param {number} block */
async function click(cdp, block) {
  const target = await point(cdp, block);
  await pressAt(cdp, target.at);
  await call(cdp, 'settle');
  return { ...target, selection: await call(cdp, 'selection') };
}

/** Where the mouse goes for a control: the middle of its box, or of the panel's part in the window. @param {Cdp} cdp @param {{ box: number[] } | null} control */
async function aim(cdp, control) {
  if (control) {
    const [l, t, r, b] = control.box;
    const at = [(l + r) / 2, (t + b) / 2];
    if (at[0] >= 0 && at[1] >= 0 && at[0] < VIEWPORT.width && at[1] < VIEWPORT.height) return { at, to: 'the control' };
  }
  return { at: await call(cdp, 'panelPart'), to: 'the panel' };
}

/** Presses a control of the panel as the row says. @param {Cdp} cdp @param {string} which @param {() => Promise<any>} [between] what is done after the move */
async function pressControl(cdp, which, between) {
  const before = await call(cdp, 'control', which);
  const { at, to } = await aim(cdp, before);
  if (at) await mouse(cdp, 'mouseMoved', at);
  await call(cdp, 'settle');
  const after = await call(cdp, 'control', which);
  const outOfView = judgeInView(after, await call(cdp, 'win'), which);
  const chosen = between ? await between() : undefined;
  const mouse_on_control = at ? await call(cdp, 'isAt', which, at) : false;
  const by = outOfView.length || !at ? 'its own click()' : 'mouse';
  if (by === 'mouse') await pressAt(cdp, at);
  else await call(cdp, 'callClick', which);
  return { by, mouse_at: at, mouse_moved_to: at ? to : null, mouse_on_control, box_before: before?.box ?? null, box_after_move: after?.box ?? null, out_of_view: outOfView, ...(between ? { select_set_to: chosen } : {}) };
}

/** Corrects block 10 from a click to the last reading. @param {Cdp} cdp @param {string} colour */
async function correct(cdp, colour) {
  const clicked = await click(cdp, 10);
  const press = await pressControl(cdp, 'save', () => call(cdp, 'choose', STATED.record.label));
  const pressed = performance.now();
  for (;;) { // read again every animation frame until it reads as stated or the time is over
    const page = await call(cdp, 'after');
    const r = { ...page, store: readStore(), ms: Math.round((performance.now() - pressed) * 10) / 10 };
    if (!judgeCorrect(r, colour).length || r.ms > WAIT_MS) return { clicked, press, r };
  }
}

/** @param {Cdp} cdp @param {string} name */
async function shoot(cdp, name) {
  if (shots) writeFileSync(join(shots, `inspector-${name}.png`), Buffer.from((await cdp.send('Page.captureScreenshot', { format: 'png' })).data, 'base64'));
}

/** @param {Cdp} cdp @param {string[]} errors @param {string} url @param {string} theme @param {any} genre */
async function inTheme(cdp, errors, url, theme, genre) {
  const colour = genre.legend.colors.finding;
  const finding = genre.moves.find((/** @type {any} */ m) => m.id === 'finding');
  const facts = () => call(cdp, 'facts');
  const valueOf = (/** @type {any} */ f) => f?.values.find((/** @type {string[]} */ v) => v[0] === 'value')?.[1] ?? f?.empty ?? null;

  await open(cdp, errors, url, theme);
  const before = await call(cdp, 'markdown');
  const afterLoading = valueOf(await facts());
  // 1
  const nothingClick = await click(cdp, 7);
  const nothing = await facts();
  // 2
  /** @type {Record<number, any>} */
  const pointed = {};
  /** @type {Record<number, any>} */
  const pointedAt = {};
  for (const block of [10, 11, 7]) { pointedAt[block] = await point(cdp, block); pointed[block] = await facts(); }
  // 3: clicked, since IN-10 offers the select and Save on the selected passage only
  await click(cdp, 10);
  const places = await call(cdp, 'places');
  const boxes = await call(cdp, 'boxes');
  const selectionThen = await call(cdp, 'selection');
  await shoot(cdp, `${theme}-point-10`);
  // 4
  const contextClick = await click(cdp, 21);
  const onBlock = await facts();
  const part = await call(cdp, 'panelPart');
  if (part) await mouse(cdp, 'mouseMoved', part);
  await call(cdp, 'settle');
  const onPanel = part ? await facts() : null;
  // recorded, not judged: the way from block 10 towards Save with the selection elsewhere; nothing is clicked.
  // Since IN-10 there is no Save with block 10 only pointed at, so the mouse goes to the panel.
  await point(cdp, 10);
  const valueAt10 = valueOf(await facts());
  const saveThere = await call(cdp, 'control', 'save');
  const way = await aim(cdp, saveThere);
  if (way.at) await mouse(cdp, 'mouseMoved', way.at);
  await call(cdp, 'settle');
  const fallback = { selection: await call(cdp, 'selection'), value_at_block_10: valueAt10, mouse_moved_to: way.to === 'the control' ? 'where Save stood' : saveThere ? 'the panel (Save stood outside the window)' : 'the middle of the panel\'s part in the window (no Save in the panel with block 10 only pointed at)', mouse_at: way.at, value_then: valueOf(await facts()) };
  // 5
  const findingClick = await click(cdp, 30);
  const link = await pressControl(cdp, 'method link');
  await call(cdp, 'settle');
  const methodText = await call(cdp, 'method');
  const methodWindow = { ...await call(cdp, 'boxes'), block_30_top: { before: findingClick.block_top, after: await call(cdp, 'blockTop', 30) } };
  await shoot(cdp, `${theme}-method`);
  // 6
  const correction = await correct(cdp, colour);
  await shoot(cdp, `${theme}-corrected`);
  // 7
  const steps = await call(cdp, 'sent');
  const after = await call(cdp, 'markdown');
  pageErrors(errors);
  // 8
  await open(cdp, errors, url, theme, true);
  const keptStore = readStore();
  const keptClick = await click(cdp, 10);
  const kept = await facts();
  pageErrors(errors);
  /** @type {Record<string, any[]>} */
  const parts = { 'nothing there': judgeNothing(nothing, 'block 7'), point: judgePoint(pointed), 'panel in view': judgePanel(places, boxes.window), click: judgeClick(onBlock, onPanel),
    'method text': judgeMethod(methodText, methodWindow.window, finding), correct: judgeCorrect(correction.r, colour), document: judgeDocument(before, after, steps), kept: judgeKept(kept) };

  await open(cdp, errors, url, theme);
  await click(cdp, 10);
  await call(cdp, 'style', controlCss.panel);
  await call(cdp, 'settle');
  const a = { places: await call(cdp, 'places'), window: await call(cdp, 'win') };
  await open(cdp, errors, url, theme);
  await click(cdp, 7);
  await call(cdp, 'stopPointing');
  await point(cdp, 10);
  const b = await facts();
  await open(cdp, errors, url, theme);
  await click(cdp, 30);
  await call(cdp, 'style', controlCss.method);
  const cPress = await pressControl(cdp, 'method link');
  await call(cdp, 'settle');
  const c = { text: await call(cdp, 'method'), window: await call(cdp, 'win') };
  await open(cdp, errors, url, theme);
  await call(cdp, 'refuse');
  const d = await correct(cdp, colour);
  pageErrors(errors);

  return { theme, results: Object.fromEntries(PARTS.map((p) => [p, parts[p].length ? 'fail' : 'pass'])),
    controls: { panel: caught.panel(a.places, a.window), point: caught.point(b), method: caught.method(c.text, c.window), correct: caught.correct(d.r, colour) },
    already_failed: alreadyFailed(parts), parts,
    figures: { value_after_loading: afterLoading, nothing_there: { click: nothingClick, facts: nothing }, point: { at: pointedAt, facts: pointed },
      panel_in_view: { places, ...boxes, selection: selectionThen }, click: { click: contextClick, on_block: onBlock, mouse_on_panel_at: part, on_panel: onPanel }, from_block_10_to_save: fallback,
      method_text: { click: findingClick, press: link, text: methodText, ...methodWindow },
      correct: correction, document: { steps_per_transaction: steps, markdown_characters: [before.length, after.length] }, kept: { store_before_the_click: keptStore, click: keptClick, facts: kept } },
    controls_detail: { panel: a, point: b, method: { press: cPress, ...c }, correct: d } };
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
  const { cdp, errors } = await connect(bin, 'in01-inspector-chrome-');
  const { product: browser } = await cdp.send('Browser.getVersion');
  await cdp.send('Inspector.enable');
  await cdp.send('Emulation.setDeviceMetricsOverride', { width: VIEWPORT.width, height: VIEWPORT.height, deviceScaleFactor: VIEWPORT.scale, mobile: false });
  const died = new Promise((_, reject) => { // a dead page or browser never answers the request that is waiting
    cdp.listeners.push((method) => { if (method === 'Inspector.targetCrashed') reject(new Error('the page crashed')); });
    res.ws?.addEventListener('close', () => reject(new Error('the browser connection closed')));
    setTimeout(() => reject(new Error(`the run did not end in ${LIMIT_MS / 60_000} minutes`)), LIMIT_MS).unref();
  });
  Object.assign(record, {
    item: 'IN-01 and the demo halves of IN-02 to IN-05: the demo\'s inspector, its "Method" link and its correction', environment: 'headless Chromium over CDP; made-up labels and flags, no analysis produced them; no person judged whether the panel is understood (G-09)',
    document: 'LLM-built synthetic, generated deterministically (bench/overview-rule.js): block 0 a heading of five words, blocks 1 to 39 paragraphs of 60 words',
    page: 'the demo\'s own page at its default address, served by startServer on temporary folders, corrections included',
    stated: { texts: STATED, support: support(), register: register(), colour_of_finding: genre.legend.colors.finding, method_text: { name: 'Finding', definition: genre.moves.find((/** @type {any} */ m) => m.id === 'finding').definition }, wait_ms: WAIT_MS, block_top_px: TOP_PX, viewport: VIEWPORT, themes: THEMES,
      controls: { panel: controlCss.panel, point: 'a capturing mouseover listener on window that stops the event', method: controlCss.method, correct: 'a PUT under /api/corrections/ gets new Response(\'\', { status: 500 })' } },
    notes: {
      parts: 'the faults of each part; none is a pass',
      boxes: '[left, top, right, bottom] in CSS pixels of the window; window.bar: the top bar\'s lower edge; at_point: the topmost element in the middle of a box',
      press: 'by: how a control of the panel was pressed; out_of_view: why not with the mouse; the link\'s is recorded, not judged',
      correct: 'ms: from the press to the last reading, read every animation frame until it reads as stated or 5 s are over',
      controls: 'true: the reading the control is meant for failed as stated',
      already_failed: 'the readings of each control that had failed in the run proper too; for those the control shows nothing',
      not_judged: 'value_after_loading, the boxes of panel and side_column, from_block_10_to_save, block_30_top (how far the press on the link moved the text), every selection',
      mouse: 'it waits at the window\'s corner, on the top bar, during each load',
    },
    commit, browser, node: process.version, os: `${platform()} ${release()}`,
    math_threads: Object.fromEntries(['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'].map((k) => [k, process.env[k] ?? null])),
    started, reading: 'not finished', expected_404: {}, runs: [],
  });
  await Promise.race([(async () => {
    for (const theme of THEMES) {
      const run = await inTheme(cdp, errors, url, theme, genre);
      record.runs.push(run);
      console.log(theme, JSON.stringify({ results: run.results, controls: run.controls, already_failed: run.already_failed }));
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
