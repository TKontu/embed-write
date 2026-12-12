// @ts-check
// RE-12: the judging code of the provenance-mark check (provenance-browser.js), free of the browser: where the
// bar is read, the frozen lines of docs/todo-05-visualization.md and the controls' stylesheets. Boxes are
// [left, top, right, bottom] in CSS pixels, which are screenshot pixels at scale 1.

/** @typedef {number[]} Rgb @typedef {number[]} Box @typedef {'human' | 'machine' | 'machine-edited'} Kind */
/** @typedef {{ at: (x: number, y: number) => Rgb }} Shot @typedef {Array<Record<string, any>>} Faults */
export const KINDS = /** @type {Kind[]} */ (['human', 'machine', 'machine-edited']);
/** The blocks of the page: each form once per kind, in this order. */
export const FORMS = ['paragraph', 'heading', 'paragraph in a list item', 'code block'];
export const THEMES = ['light', 'dark'];
export const PARTS = ['shape', 'off', 'place', 'signals', 'live'];
export const CONTROLS = ['solid', 'border', 'all'];
export const PASS = 'all parts pass';
/** Stated before any run, in px: the bar is read at the block's right edge + `column`, the page `page` further right. */
export const BAR = { on: 6, off: 4, column: 6.5, page: 4, skip: 2 };
/** Largest difference per channel, of 255. */
export const TOLERANCE = 2;

const distance = (/** @type {number[]} */ a, /** @type {number[]} */ b) => Math.max(...a.map((v, i) => Math.abs(v - b[i])));
const near = (/** @type {Rgb} */ a, /** @type {Rgb} */ b) => distance(a, b) <= TOLERANCE;

/**
 * The pixels of the bar's middle column and of the page beside it, per row of the block.
 * @param {Shot} shot @param {Box} box @param {{ column?: number, page?: number }} [where] elsewhere than stated (a table cell)
 */
export function readBar(shot, box, { column = BAR.column, page = BAR.page } = {}) {
  const [top, bottom] = [Math.round(box[1]), Math.round(box[3])];
  const x = Math.floor(box[2] + column);
  const rows = Array.from({ length: Math.max(0, bottom - top - 2 * BAR.skip) }, (_, i) => top + BAR.skip + i);
  if (rows.length < BAR.on + BAR.off) throw new Error(`a block of ${rows.length} rows is too low to read`);
  return { bar: rows.map((y) => shot.at(x, y)), beside: rows.map((y) => shot.at(x + page, y)) };
}

/** @param {string} value */
function opaque(value) {
  const m = /^rgb\((\d+), (\d+), (\d+)\)$/.exec(value);
  if (!m) throw new Error(`not an opaque computed rgb colour: ${value}`);
  return m.slice(1).map(Number);
}

/**
 * One block. `text_colour` is its computed colour, `page` the page's own colour away from the text. In a broken
 * bar the row on either side of each change may be bar, page or a mix of the two; every other row is fixed.
 * @param {{ kind: Kind, text_colour: string, page: Rgb, bar: Rgb[], beside: Rgb[] }} s
 */
export function judgeBar({ kind, text_colour, page, bar, beside }) {
  /** @type {Faults} */
  const faults = [];
  const ink = opaque(text_colour);
  if (near(ink, page)) faults.push({ fault: 'text colour like the page', text_colour, page });
  const strip = beside.findIndex((p) => !near(p, page));
  if (strip >= 0) faults.push({ fault: 'no page beside the bar', row: strip + BAR.skip, read: beside[strip], page });
  /** @type {Record<string, Array<[number, Rgb]>>} */
  const wrong = { 'bar missing': [], 'gap missing': [], 'bar drawn': [] };
  const seen = { text: 0, page: 0, other: 0 };
  bar.forEach((read, i) => {
    const row = i + BAR.skip;
    const [isInk, isPage] = [near(read, ink), near(read, beside[i])];
    seen[isInk ? 'text' : isPage ? 'page' : 'other'] += 1;
    const phase = row % (BAR.on + BAR.off);
    if (kind === 'human') { if (!isPage) wrong['bar drawn'].push([row, read]); return; }
    if (kind === 'machine' || (phase >= 1 && phase < BAR.on - 1)) { if (!isInk) wrong['bar missing'].push([row, read]); return; }
    if (phase > BAR.on && phase < BAR.on + BAR.off - 1 && !isPage) wrong['gap missing'].push([row, read]);
  });
  for (const [fault, rows] of Object.entries(wrong)) if (rows.length) faults.push({ fault, rows: rows.length, first: rows[0][0], read: rows[0][1] });
  return { rows: bar.length, rows_text_colour: seen.text, rows_page: seen.page, rows_other: seen.other, page_read: page, text_colour, faults };
}

/**
 * The states of the page in one go: before the first toggle, on, off and on again; each is compared with the
 * first. `lines` holds the text lines per block, `nodes` a number per DOM node, `shifts` the layout-shift entries
 * since the state before, `marked` the places of the marked blocks.
 * @typedef {{ boxes: Box[], lines: Box[][], nodes: number[], scroll: number[], shifts: number[] }} Place
 * @param {Place[]} states @param {number[]} marked
 */
export function judgePlace(states, marked) {
  /** @type {Faults} */
  const faults = [];
  let largest = 0;
  const moved = (/** @type {Box[]} */ a, /** @type {Box[]} */ b) => {
    const steps = a.map((box, i) => (b[i] ? Math.round(distance(box, b[i]) * 100) / 100 : 0)); // 0 px at 0.01 px
    largest = Math.max(largest, ...steps);
    return steps.filter((d) => d > 0).length + Math.abs(a.length - b.length);
  };
  const [first, ...rest] = states;
  const lineMoved = first.lines.map(() => false);
  rest.forEach((s, i) => {
    const after = i + 1;
    const boxes = moved(first.boxes, s.boxes);
    if (boxes) faults.push({ fault: 'moved box', after, boxes });
    const lines = first.lines.map((own, k) => moved(own, s.lines[k] ?? []));
    lines.forEach((n, k) => { if (n) lineMoved[k] = true; });
    if (lines.some(Boolean)) faults.push({ fault: 'moved line', after, blocks: lines.filter(Boolean).length });
    if (first.nodes.length !== s.nodes.length || first.nodes.some((n, k) => n !== s.nodes[k])) faults.push({ fault: 'rebuilt', after, before: first.nodes.length, now: s.nodes.length });
    if (distance(first.scroll, s.scroll) > 0) faults.push({ fault: 'scroll size', after, before: first.scroll, now: s.scroll });
    if (s.shifts.length) faults.push({ fault: 'layout-shift', after, entries: s.shifts });
  });
  return { states: states.length, boxes: first.boxes.length, text_lines: first.lines.flat().length, nodes: first.nodes.length, scroll_size: first.scroll,
    largest_box_difference_px: largest, layout_shift_entries: states.flatMap((s) => s.shifts), marked_lines_moved: marked.map((k) => lineMoved[k]), faults };
}

/** The pixels of a block's own box with the marks off and on. @param {Shot} off @param {Shot} on @param {Box} box */
export function judgeInside(off, on, box) {
  const [left, top, right, bottom] = box.map(Math.round);
  let differing = 0;
  for (let y = top; y < bottom; y += 1) for (let x = left; x < right; x += 1) if (distance(off.at(x, y), on.at(x, y)) > 0) differing += 1;
  return { pixels: (right - left) * (bottom - top), differing, faults: differing ? [{ fault: 'pixels differ', differing }] : [] };
}

/** @typedef {{ kind: Kind, faults: Faults }} Judged */
const caught = (/** @type {Judged[]} */ blocks, /** @type {Kind} */ kind, /** @type {string} */ fault) =>
  blocks.filter((b) => b.kind === kind).map((b) => b.faults.some((f) => f.fault === fault));
/** Control (a): a solid bar on every machine-edited block has to fail for its missing gaps. @param {Judged[]} blocks */
export const solidCaught = (blocks) => caught(blocks, 'machine-edited', 'gap missing');
/** Control (c): a bar on every textblock has to fail on every human one. @param {Judged[]} blocks */
export const allCaught = (blocks) => caught(blocks, 'human', 'bar drawn');

/** A control's stylesheet, put after all others. @param {string} name @returns {string} */
export function controlCss(name) {
  if (name === 'solid') return '[data-provenance="machine-edited"]::after { background: currentColor; }';
  if (name === 'border') return '[data-provenance] { border-left: 3px solid; }';
  if (name === 'all') {
    const all = (/** @type {string} */ more) => ['p', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'pre'].map((t) => `.ProseMirror ${t}${more}`).join(', ');
    return `${all('')} { position: relative; }\n${all('::after')} { content: ""; position: absolute; top: 0; bottom: 0; right: -8px; width: 3px; pointer-events: none; background: currentColor; }`;
  }
  throw new Error(`unknown control: ${name}`);
}

/**
 * The check's reading over both themes; the controls come first.
 * @param {Array<{ theme: string, faults: Record<string, number>, shift_observer_alive: boolean, controls: Record<string, boolean[]> }>} runs
 */
export function reading(runs) {
  if (runs.map((r) => r.theme).sort().join() !== [...THEMES].sort().join()) throw new Error('the reading needs both themes, once each');
  /** @type {Record<string, number>} */
  const blocks = { solid: FORMS.length, border: 2 * FORMS.length, all: FORMS.length };
  const said = runs.every((r) => r.shift_observer_alive && CONTROLS.every((c) => r.controls[c].length === blocks[c] && r.controls[c].every(Boolean)));
  if (!said) return 'the check says nothing: a control was not caught';
  const failed = PARTS.filter((p) => runs.some((r) => r.faults[p] !== 0));
  return failed.length ? `fails: ${failed.join(', ')}` : PASS;
}
