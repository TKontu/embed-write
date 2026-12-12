// @ts-check
// RE-05: the judging code of the fit-underline check (fit-browser.js), free of the browser: the bands under
// the text, the bar, the controls' stylesheets and the frozen lines of docs/todo-05-visualization.md.
// Screenshot decoding, the fill's place and the stated mix are state-rule.js's.
import { FITS } from '../src/index.js';
import { KIND_COLOURS, MIX, TOLERANCE, fillPoints, mix } from './state-rule.js';

/** @typedef {import('./state-rule.js').Rgb} Rgb @typedef {import('./state-rule.js').Box} Box @typedef {import('./state-rule.js').State} State */
/** @typedef {{ at: (x: number, y: number) => Rgb }} Shot @typedef {number[][]} Band grey values, row by row */
export const KINDS = ['m0', 'm4'];
export const STATES = /** @type {State[]} */ (['provisional', 'confirmed']);
export const LEVELS = ['paragraph', 'sentence'];
/** Two grey values further apart than this are different; a band reaches this far under its line of text (px). */
export const GREY_STEP = 16;
export const BELOW = 6;
/** The bar, in pixels per line: max(BAR_TIMES x the largest no-fit against no-fit difference, BAR_FLOOR). */
export const BAR_TIMES = 4;
export const BAR_FLOOR = 50;
/** Space between blocks on the bench's page (px), so that no other block falls in a band. */
export const SPACING = 24;
/** The page's background in the light theme; the run checks it. */
export const PAPER = [255, 255, 255];
/** The one other hue of the colour control (teal; the two kinds are a red and a purple). */
export const OTHER_HUE = [0, 128, 160];

const luma = (/** @type {Rgb} */ [r, g, b]) => 0.2126 * r + 0.7152 * g + 0.0722 * b;
export const grey = (/** @type {Rgb} */ c) => Math.round(luma(c));
const furthest = (/** @type {number[]} */ a, /** @type {number[]} */ b) => Math.max(...a.map((v, i) => Math.abs(v - b[i])));
/** The fill RE-06 states for a kind and state, over a background. @param {string} kind @param {State} state @param {Rgb} under */
const statedFill = (kind, state, under) => mix(KIND_COLOURS[kind], MIX[state].fill, under);

/** OTHER_HUE over PAPER, as strong as gives the grey value of `fill`. @param {Rgb} fill @returns {Rgb} */
export const sameGrey = (fill) => mix(OTHER_HUE, (luma(PAPER) - luma(fill)) / (luma(PAPER) - luma(OTHER_HUE)), PAPER).map(Math.round);

/**
 * One band per line of text at least half as wide as the block, relative to the block's top left pixel,
 * as [left, top, right, bottom) in whole pixels. The last line has to be among them.
 * @param {Box} box @param {Box[]} lines @returns {Box[]}
 */
export function bandsOf(box, lines) {
  const [left, top, right] = box;
  const wide = (/** @type {Box} */ l) => l[2] - l[0] >= (right - left) / 2;
  if (!lines.length || !wide(lines[lines.length - 1])) throw new Error('the last line of text is too short to be read');
  return lines.filter(wide).map(([, t, , b]) => [0, Math.round((t + b) / 2 - top), Math.round(right) - Math.round(left), Math.round(b - top) + BELOW]);
}

/** What a screenshot shows of one block: its bands in grey and its fill. @param {Shot} shot @param {Box} box @param {Box[]} lines */
export function readBlock(shot, box, lines) {
  const [x0, y0] = [Math.round(box[0]), Math.round(box[1])];
  const bands = bandsOf(box, lines).map(([l, t, r, b]) => Array.from({ length: b - t }, (_, y) =>
    Array.from({ length: r - l }, (__, x) => grey(shot.at(x0 + l + x, y0 + t + y)))));
  const fill = fillPoints(box, lines.map(([l, t, r, b]) => [l, t, r, b + BELOW])).map(([x, y]) => shot.at(x, y));
  return { bands, fill };
}

/** Per line, the pixels at the same place whose grey values differ by more than GREY_STEP. @param {Band[]} a @param {Band[]} b */
export function differing(a, b) {
  const size = (/** @type {Band[]} */ bands) => bands.map((rows) => rows.map((r) => r.length).join()).join(';');
  if (size(a) !== size(b)) throw new Error('the bands are not of one size');
  return a.map((rows, i) => rows.reduce((n, row, y) => n + row.filter((v, x) => Math.abs(v - b[i][y][x]) > GREY_STEP).length, 0));
}

/** @param {number[]} noFit every no-fit against no-fit count, per line */
export function barFrom(noFit) {
  if (!noFit.length) throw new Error('no no-fit against no-fit reading');
  return Math.max(BAR_TIMES * Math.max(...noFit), BAR_FLOOR);
}

/**
 * The blocks of one kind, one state and one level: two or more without fit and one per fit value.
 * @param {{ kind: string, state: State, background: Rgb, bar: number, blocks: Array<{ fit: string | null, bands: Band[], fill: Rgb[] }> }} s
 */
export function judgeGroup({ kind, state, background, bar, blocks }) {
  /** @type {Array<Record<string, any>>} */
  const faults = [];
  const plain = blocks.filter((b) => b.fit === null);
  const fitted = FITS.map((fit) => {
    const b = blocks.find((c) => c.fit === fit);
    if (!b) throw new Error(`no block with fit ${fit}`);
    return b;
  });
  if (plain.length < 2) throw new Error('two blocks without fit are needed');
  /** @param {string} pair @param {Band[]} a @param {Band[]} b */
  const compare = (pair, a, b) => {
    const counts = differing(a, b);
    const passes = counts.every((n) => n > bar);
    if (!passes) faults.push({ fault: 'shape', pair, differing_per_line: counts, bar });
    return { pair, differing_per_line: counts, passes };
  };
  const against = fitted.flatMap((f) => plain.map((p, i) => compare(`${f.fit} / no fit ${i + 1}`, f.bands, p.bands)));
  const between = fitted.flatMap((f, i) => fitted.slice(i + 1).map((g) => compare(`${f.fit} / ${g.fit}`, f.bands, g.bands)));
  const want = statedFill(kind, state, background);
  const fills = blocks.map(({ fit, fill }) => {
    const read = fill.reduce((a, b) => (furthest(b, want) > furthest(a, want) ? b : a));
    if (furthest(read, want) > TOLERANCE) faults.push({ fault: 'fill', fit, read, expected: want.map(Math.round) });
    return { fit, read };
  });
  return { kind, state, background_read: background, fill_expected: want.map(Math.round), fills,
    no_fit_per_line: differing(plain[0].bands, plain[1].bands), against_no_fit: against, between_fits: between, faults };
}

/**
 * One change of fit in one setSignals. `shown` and `want` hold each block's fit or null.
 * @param {{ before: { blocks: Box[], lines: Box[] }, after: { blocks: Box[], lines: Box[] }, nodesBefore: number[], nodesAfter: number[], shifts: number[],
 *   wantBefore: Array<string | null>, wantAfter: Array<string | null>, shownBefore: Array<string | null>, shownAfter: Array<string | null> }} s
 */
export function judgePlace(s) {
  /** @type {Array<Record<string, any>>} */
  const faults = [];
  let largest = 0;
  for (const what of /** @type {const} */ (['blocks', 'lines'])) {
    const [a, b] = [s.before[what], s.after[what]];
    const moved = a.flatMap((box, i) => {
      const d = b[i] ? Math.round(furthest(box, b[i]) * 100) / 100 : 0;
      largest = Math.max(largest, d);
      return d > 0 ? [i] : [];
    });
    if (moved.length || a.length !== b.length) faults.push({ fault: 'moved', what, moved: moved.length, first: moved[0] ?? null, before: a.length, after: b.length });
  }
  const equal = (/** @type {any[]} */ a, /** @type {any[]} */ b) => a.length === b.length && a.every((v, i) => v === b[i]);
  const same = equal(s.nodesBefore, s.nodesAfter);
  if (!same) faults.push({ fault: 'rebuilt', before: s.nodesBefore.length, after: s.nodesAfter.length });
  if (s.shifts.length) faults.push({ fault: 'layout-shift', entries: s.shifts });
  if (equal(s.wantBefore, s.wantAfter) || !equal(s.shownBefore, s.wantBefore) || !equal(s.shownAfter, s.wantAfter)) faults.push({ fault: 'no effect' });
  return { blocks: s.before.blocks.length, text_lines: s.before.lines.length, nodes: s.nodesBefore.length,
    largest_box_difference_px: largest, layout_shift_entries: s.shifts, same_nodes: same, faults };
}

/**
 * A control's stylesheet, put after signals.css. `colour` needs a colour per kind and state, so its
 * background rules add those two attributes to the same selectors.
 * @param {string} name @returns {string}
 */
export function controlCss(name) {
  const rule = (/** @type {string} */ more, /** @type {string} */ body) => `${LEVELS.map((l) => `.signal[data-signal-level="${l}"][data-signal-fit${more}`).join(', ')} { ${body} }`;
  if (name === 'same') return FITS.map((f) => rule(`="${f}"]`, 'text-decoration-style: dashed;')).join('\n');
  if (name === 'border') return rule(']', 'text-decoration-line: none; border-bottom: 2px solid;');
  if (name === 'colour') {
    return [rule(']', 'text-decoration-line: none;'), ...KINDS.flatMap((kind) => STATES.map((state) =>
      rule(`][data-signal-kind="${kind}"][data-signal-layer="${state}"]`, `background-color: rgb(${sameGrey(statedFill(kind, state, PAPER)).join(', ')});`)))].join('\n');
  }
  throw new Error(`unknown control: ${name}`);
}

/**
 * The check's reading over both levels; the controls come first.
 * @param {Array<{ shape_faults: number, place_faults: number, shift_observer_alive: boolean, controls: Record<'same' | 'colour' | 'border', boolean[]> }>} levels
 */
export function reading(levels) {
  if (levels.length !== 2) throw new Error('the reading needs both levels');
  const caught = (/** @type {boolean[]} */ c) => c.length > 0 && c.every(Boolean);
  if (!levels.every((l) => caught(l.controls.same) && caught(l.controls.colour) && caught(l.controls.border) && l.shift_observer_alive)) return 'the check says nothing: a control was not caught';
  const failed = [levels.some((l) => l.shape_faults > 0) && 'shape', levels.some((l) => l.place_faults > 0) && 'place'].filter(Boolean);
  return failed.length ? `fails: ${failed.join(', ')}` : 'both parts pass';
}
