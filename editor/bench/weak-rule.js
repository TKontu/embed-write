// @ts-check
// RE-08 (and LG-04's floor for weak signals): the judging code of the weak-signal check (weak-browser.js), free
// of the browser: contrast, what is read of a block, the controls' stylesheets and the frozen lines of
// docs/todo-05-visualization.md. Screenshot decoding, the places of fill and edge and the colour mix are
// state-rule.js's; the edge reading is copied from its judgeLook, which knows the strong mixes only.
import { KIND_COLOURS, MIX, TOLERANCE, edgePoints, fillPoints, mix } from './state-rule.js';

/** @typedef {import('./state-rule.js').Rgb} Rgb @typedef {import('./state-rule.js').Box} Box @typedef {import('./state-rule.js').State} State */
/** @typedef {'strong' | 'weak'} Strength @typedef {'light' | 'dark'} Theme @typedef {Array<Record<string, any>>} Faults */
export const KINDS = Object.keys(KIND_COLOURS);
export const STATES = /** @type {State[]} */ (['confirmed', 'provisional']);
export const STRENGTHS = /** @type {Strength[]} */ (['strong', 'weak']);
export const LEVELS = ['paragraph', 'sentence'];
export const THEMES = /** @type {Theme[]} */ (['light', 'dark']);
/** The four stated mixes: weak is 0.55 of strong. @type {Record<Strength, Record<State, { fill: number, edge?: number }>>} */
export const MIXES = { strong: MIX, weak: { confirmed: { fill: 0.099 }, provisional: { fill: 0.044, edge: 0.33 } } };
/** LG-04's floor, provisional under G-09. */
export const FLOOR = 4.5;
/** As in state-rule.js: a side with fewer clear pixels need not show a gap as well as a dash. */
const GAP_FROM = 10;

const distance = (/** @type {Rgb} */ a, /** @type {Rgb} */ b) => Math.max(...a.map((v, i) => Math.abs(v - b[i])));
const luminance = (/** @type {Rgb} */ c) => {
  const [r, g, b] = c.map((v) => (v / 255 <= 0.04045 ? v / 255 / 12.92 : ((v / 255 + 0.055) / 1.055) ** 2.4));
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
};
/** The WCAG 2 contrast ratio of two opaque colours. @param {Rgb} a @param {Rgb} b */
export function contrast(a, b) {
  const [low, high] = [luminance(a), luminance(b)].sort((x, y) => x - y);
  return (high + 0.05) / (low + 0.05);
}

/** A computed colour over an opaque one. @param {string} value @param {Rgb} under @returns {Rgb} */
function computed(value, under) {
  const m = /^rgba?\((\d+), (\d+), (\d+)(?:, ([\d.]+))?\)$/.exec(value);
  if (!m) throw new Error(`not a computed rgb colour: ${value}`);
  return mix(m.slice(1, 4).map(Number), m[4] === undefined ? 1 : Number(m[4]), under);
}

/**
 * What a screenshot shows of one block: its fill, its edge and every colour inside its lines of text. The
 * outermost pixel ring is left out of the text, so that an outline cannot stand in for it.
 * @param {{ at: (x: number, y: number) => Rgb }} shot @param {Box} box @param {Box[]} lines
 */
export function readBlock(shot, box, lines) {
  const read = (/** @type {number[][]} */ points) => points.map(([x, y]) => shot.at(x, y));
  const [left, top, right, bottom] = box.map(Math.round);
  /** @type {Map<string, Rgb>} */
  const text = new Map();
  for (const [l, t, r, b] of lines) {
    for (let y = Math.max(top + 1, Math.ceil(t)); y < Math.min(bottom - 1, Math.floor(b)); y += 1) {
      for (let x = Math.max(left + 1, Math.ceil(l)); x < Math.min(right - 1, Math.floor(r)); x += 1) {
        const c = shot.at(x, y);
        text.set(c.join(), c);
      }
    }
  }
  if (!text.size) throw new Error('no text line in the block');
  const edges = Object.fromEntries(Object.entries(edgePoints(box, lines)).map(([side, points]) => [side, read(points)]));
  return { fill: read(fillPoints(box, lines)), edges, text: [...text.values()] };
}

/**
 * One block. `kind`, `state`, `strength` and `colour` are null for the block without a signal. `opacity` holds
 * the block's computed opacity and every value other than 1 among its ancestors and descendants; `plain_colour`
 * is the computed text colour of the block without a signal.
 * @typedef {{ kind: string | null, state: State | null, strength: Strength | null, colour: Rgb | null, background: Rgb, fill: Rgb[], edges: Record<string, Rgb[]>,
 *   text: Rgb[], opacity: { own: string, other: string[] }, text_colour: string, plain_colour: string }} Seen
 * @param {Seen} s
 */
export function judgeBlock({ kind, state, strength, colour, background, fill, edges, text, opacity, text_colour, plain_colour }) {
  /** @type {Faults} */
  const textFaults = [];
  /** @type {Faults} */
  const markFaults = [];
  const stated = colour && state && strength ? MIXES[strength][state] : null;
  const want = colour && stated ? mix(colour, stated.fill, background) : background;
  const fillRead = fill.reduce((a, b) => (distance(b, want) > distance(a, want) ? b : a));

  if (opacity.own !== '1' || opacity.other.length) textFaults.push({ fault: 'opacity', ...opacity });
  if (text_colour !== plain_colour) textFaults.push({ fault: 'text colour', read: text_colour, expected: plain_colour });
  const colourContrast = contrast(computed(text_colour, fillRead), fillRead);
  if (!(colourContrast >= FLOOR)) textFaults.push({ fault: 'colour contrast', contrast: colourContrast, floor: FLOOR });
  const from = luminance(fillRead);
  const pixel = text.reduce((a, b) => (Math.abs(luminance(b) - from) > Math.abs(luminance(a) - from) ? b : a));
  const pixelContrast = contrast(pixel, fillRead);
  if (!(pixelContrast >= FLOOR)) textFaults.push({ fault: 'pixel contrast', contrast: pixelContrast, floor: FLOOR });

  if (distance(fillRead, want) > TOLERANCE) markFaults.push({ fault: 'fill', read: fillRead, expected: want.map(Math.round) });
  const dashed = stated?.edge !== undefined;
  /** @type {Record<string, { dash: number, gap: number }>} */
  const counts = {};
  /** @type {Rgb | null} */
  let edge = null;
  for (const [side, pixels] of Object.entries(edges)) {
    const dash = pixels.filter((p) => distance(p, want) > TOLERANCE);
    counts[side] = { dash: dash.length, gap: pixels.length - dash.length };
    for (const p of dash) if (!edge || distance(p, want) > distance(edge, want)) edge = p;
    const ok = pixels.length > 0 && (dashed ? dash.length > 0 && (dash.length < pixels.length || pixels.length < GAP_FROM) : dash.length === 0);
    if (!ok) markFaults.push({ fault: 'edge', side, ...counts[side], expected: dashed ? 'dash and gap' : 'fill only' });
  }
  return { kind, state, strength, opacity: opacity.own, opacity_not_1_around_or_inside: opacity.other, text_colour, background_read: background,
    fill_read: fillRead, fill_expected: want.map(Math.round), colour_contrast: colourContrast, pixel_read: pixel, pixel_contrast: pixelContrast,
    edge_read: edge, edge_expected: colour && stated?.edge !== undefined ? mix(colour, stated.edge, want).map(Math.round) : null, edge_pixels: counts,
    text_faults: textFaults, mark_faults: markFaults };
}

/** The weak fill of one kind and state has to be nearer to the page than the strong one. @param {Pick<Seen, 'fill' | 'background'>} strong @param {Pick<Seen, 'fill' | 'background'>} weak */
export function judgeWeaker(strong, weak) {
  const [s, w] = [strong, weak].map(({ fill, background }) => fill.map((p) => p.reduce((n, v, i) => n + Math.abs(v - background[i]), 0)));
  const [strongFromPage, weakFromPage] = [Math.min(...s), Math.max(...w)];
  return { strong_from_page: strongFromPage, weak_from_page: weakFromPage,
    faults: weakFromPage < strongFromPage ? [] : [{ fault: 'not weaker', strong_from_page: strongFromPage, weak_from_page: weakFromPage }] };
}

/** @typedef {{ kind: string, state: State, strong: ReturnType<typeof judgeBlock>, weak: ReturnType<typeof judgeBlock>, weaker: ReturnType<typeof judgeWeaker> }} Pair */
const has = (/** @type {Faults} */ faults, /** @type {string} */ name) => faults.some((f) => f.fault === name);

/**
 * Control (a), the old rule, per kind and state: every weak block has to fail by its opacity, and in the light
 * theme every weak confirmed one by its pixels too.
 * @param {Theme} theme @param {Pair[]} pairs
 */
export const oldRuleCaught = (theme, pairs) => pairs.map(({ kind, state, weak }) => ({ kind, state,
  caught: has(weak.text_faults, 'opacity') && (theme === 'dark' || state !== 'confirmed' || has(weak.text_faults, 'pixel contrast')) }));
/** Control (b), weak drawn as strong, per kind and state: the mark check has to see that weak is not weaker. @param {Pair[]} pairs */
export const sameLookCaught = (pairs) => pairs.map(({ kind, state, weaker }) => ({ kind, state, caught: has(weaker.faults, 'not weaker') }));

/**
 * A control's stylesheet, put after signals.css: `old` is the rule before RE-08 (the strong mark, the whole
 * block at opacity 0.55), `same` draws weak as strong. Three more class selectors put it over every rule there.
 * @param {string} name @returns {string}
 */
export function controlCss(name) {
  if (name !== 'old' && name !== 'same') throw new Error(`unknown control: ${name}`);
  const tint = (/** @type {number} */ percent) => `color-mix(in srgb, var(--signal-color, transparent) ${percent}%, transparent)`;
  const rule = (/** @type {string} */ more, /** @type {string} */ body) =>
    `${LEVELS.map((l) => `.signal.signal.signal.signal[data-signal-level="${l}"]${more}[data-signal-strength="weak"]`).join(', ')} { ${body} }`;
  return [rule('', `background-color: ${tint(18)};${name === 'old' ? ' opacity: 0.55;' : ''}`),
    rule('[data-signal-layer="provisional"]', `background-color: ${tint(8)}; outline: 1px dashed ${tint(60)}; outline-offset: -1px;`)].join('\n');
}

/**
 * The check's reading over both themes and both levels; the controls come first.
 * @param {Array<{ theme: string, level: string, text_faults: number, mark_faults: number, controls: Record<'old' | 'same', boolean[]> }>} runs
 */
export function reading(runs) {
  const wanted = THEMES.flatMap((t) => LEVELS.map((l) => `${t} ${l}`)).sort().join();
  if (runs.map((r) => `${r.theme} ${r.level}`).sort().join() !== wanted) throw new Error('the reading needs both themes and both levels, once each');
  const caught = (/** @type {boolean[]} */ c) => c.length === KINDS.length * STATES.length && c.every(Boolean);
  if (!runs.every((r) => caught(r.controls.old) && caught(r.controls.same))) return 'the check says nothing: a control was not caught';
  const failed = [runs.some((r) => r.text_faults > 0) && 'text', runs.some((r) => r.mark_faults > 0) && 'mark'].filter(Boolean);
  return failed.length ? `fails: ${failed.join(', ')}` : 'both parts pass';
}
