// @ts-check
// RE-13: the judging code of the demo's overlay check (overlay-browser.js), free of the browser: the made-up sample
// and its labels, the frozen lines of docs/todo-05-visualization.md and the controls' stylesheets.
// Each judge returns its faults and takes an empty or missing reading as a fault; `of` names what failed.
// Boxes are [left, top, right, bottom] in CSS pixels, which are screenshot pixels at scale 1.
import { judgeInView } from './inspector-rule.js';
import { judgeDocument } from './overview-rule.js';
import { THEMES } from './provenance-rule.js';
import { parseColour } from './ribbon-rule.js';

export { judgeDocument };
/** @typedef {number[]} Rgb @typedef {number[]} Box @typedef {Array<{ fault: string, of?: string, [figure: string]: any }>} Faults */
/** @typedef {{ overlay: string, level: string }} Pair @typedef {{ at: (x: number, y: number) => Rgb }} Shot */
/** @typedef {import('./inspector-rule.js').Place} Place @typedef {import('./inspector-rule.js').Win} Win */
/** An element that carries a `data-signal-` attribute, and the block it lies in. @typedef {{ block: number, text: string, overlay: string | null, level: string | null, kind: string | null }} Mark */
/** @typedef {{ marks: Mark[] | null, selects: { overlay: string | null, level: string | null } | null, status: string | null }} Shown */

export const SAMPLES = ['overlay-1.md', 'overlay-2.md'];
export const BLOCKS = 12;
export const HEADINGS = [0, 4, 8];
export const OVERLAYS = ['moves', 'register', 'support', 'redundancy', 'topic'];
export const LEVELS = ['section', 'paragraph', 'sentence'];
/** @type {Pair[]} */
export const PAIRS = OVERLAYS.flatMap((overlay) => LEVELS.map((level) => ({ overlay, level })));
export const nameOf = (/** @type {Pair} */ { overlay, level }) => `${overlay}/${level}`;
/** The pair the demo opens with, and the one chosen before the second sample. */
export const FIRST = { overlay: 'moves', level: 'paragraph' };
export const KEPT = { overlay: 'register', level: 'sentence' };
export const PARTS = ['controls in reach', 'selection', 'seen: the mark', 'seen: elsewhere', 'off at the sentence level', 'off and on', 'kept', 'legend', 'document', 'neutral'];
export const CONTROLS = ['look', 'choice', 'legend', 'bar', 'transparent'];
const NEUTRAL_OVERLAYS = ['register', 'support', 'redundancy'];
export const PASS = 'all parts pass';
export const SAYS_NOTHING = 'a control was missed: the check says nothing';
export const UNEQUAL_REFERENCE = 'blocked: the two reference shots of a sentence pair differ in its mark';
/** Stated before any run: a pixel differs by more than 2 of 255; px to the left for the ribbon; largest movements. */
export const TOLERANCE = 2;
export const RIBBON_PX = 12;
export const PLACE_PX = 0.01;
export const PAGE_PX = 1;
export const LAST_LINE = 0.6;

const WORDS = ('the of model text block signal draft section evidence claim method result reader argument structure ' +
  'paragraph review revision analysis measure overlay editor writing context support topic register sample').split(' ');
/** Characters of a paragraph: two lines of the demo's column and a short third (read in the page as a premise). */
const LENGTH = [262, 282];
/** Deterministic synthetic blocks: a heading's one text, a paragraph's two sentences of 20 words. @type {string[][]} */
const TEXT = (() => {
  let seed = 253;
  const words = (/** @type {number} */ n) => Array.from({ length: n }, () => {
    seed = (seed * 1103515245 + 12345) % 2147483648;
    return WORDS[Math.floor((seed / 2147483648) * WORDS.length)];
  }).join(' ');
  return Array.from({ length: BLOCKS }, (_, block) => {
    if (HEADINGS.includes(block)) return [`## ${words(4)}`];
    for (;;) {
      const two = [`${words(20)}.`, `${words(20)}.`];
      const length = two.join(' ').length;
      if (length >= LENGTH[0] && length <= LENGTH[1]) return two;
    }
  });
})();
export const markdown = () => TEXT.map((t) => t.join(' ')).join('\n\n') + '\n';
/** The two sentences of a paragraph. @param {number} block */
export const sentences = (block) => [...TEXT[block]];

/** @type {Record<string, { kind: string, paragraph: number, section: number, sentence: [number, number] }>} */
const LABELS = {
  moves: { kind: '', paragraph: 1, section: 4, sentence: [9, 1] },
  register: { kind: 'formal', paragraph: 2, section: 8, sentence: [5, 0] },
  support: { kind: 'unsupported-claim', paragraph: 6, section: 0, sentence: [10, 1] },
  redundancy: { kind: 'repeats-earlier', paragraph: 11, section: 4, sentence: [3, 0] },
};
/** @type {Record<string, string>} */
const MOVE = { paragraph: 'context', section: 'method', sentence: 'finding' };
/** The sidecar: made-up labels, one for each pair but those of `topic`. */
export const moves = () => Object.entries(LABELS).flatMap(([overlay, l]) => {
  const kind = (/** @type {string} */ level) => (overlay === 'moves' ? { move: MOVE[level] } : { kind: l.kind });
  return [{ block: l.paragraph, overlay, level: 'paragraph', ...kind('paragraph') }, { block: l.section, overlay, level: 'section', ...kind('section') },
    { block: l.sentence[0], sentence: l.sentence[1], overlay, level: 'sentence', ...kind('sentence') }];
});
/** What a pair has to mark; null for nothing. @param {Pair} pair @returns {{ blocks: number[], kind: string, text: string | null } | null} */
export function stated({ overlay, level }) {
  const l = LABELS[overlay];
  if (!l) return null;
  const kind = overlay === 'moves' ? MOVE[level] : l.kind;
  if (level === 'paragraph') return { blocks: [l.paragraph], kind, text: null };
  if (level === 'section') return { blocks: [0, 1, 2, 3].map((i) => l.section + i), kind, text: null };
  return { blocks: [l.sentence[0]], kind, text: sentences(l.sentence[0])[l.sentence[1]] };
}
export const MARKED_PAIRS = PAIRS.filter((p) => stated(p));

const same = (/** @type {unknown} */ a, /** @type {unknown} */ b) => JSON.stringify(a) === JSON.stringify(b);
const distance = (/** @type {number[]} */ a, /** @type {number[]} */ b) => Math.max(...a.map((v, i) => Math.abs(v - b[i])));
const nothingRead = (/** @type {string} */ of) => ({ fault: 'nothing read', of });

/** @param {{ overlay_on: boolean, page_height: number, window_height: number, last_lines: Array<{ block: number, share: number }> } | null} info `share`: where the last line ends, of the block's width, with the overlay off @returns {string[]} */
export function judgePremises(info) {
  if (!info) return ['nothing read'];
  const paragraphs = TEXT.flatMap((_, i) => (HEADINGS.includes(i) ? [] : [i]));
  return [...(info.overlay_on === true ? [] : ['the overlay is not on at the default address']),
    ...(info.page_height > info.window_height ? [] : ['the page is not taller than the window']),
    ...(same(info.last_lines.map((l) => l.block), paragraphs) ? [] : ['not every paragraph was read']),
    ...info.last_lines.filter((l) => !(typeof l.share === 'number' && l.share < LAST_LINE)).map((l) => `the last line of block ${l.block} ends at ${l.share} of its width`)];
}

export const BAR_ITEMS = ['button', 'overlay', 'level'];
/** @typedef {{ places: Record<string, Place | null>, window: Win | null } | null} AtPlace */
/** The three controls in one place of the page; they belong to the top bar, so they need not lie below it. @param {AtPlace} read @param {string} where @returns {Faults} */
export const judgeReachAt = (read, where) => BAR_ITEMS.flatMap((item) => (read?.places && read.window
  ? judgeInView(read.places[item], { ...read.window, bar: -Infinity }, `${item} at the ${where}`) : [nothingRead(`${item} at the ${where}`)]));
/** @param {{ top: AtPlace, end: AtPlace, options: Record<string, string[] | null> } | null} r @returns {Faults} */
export const judgeReach = (r) => [...judgeReachAt(r?.top ?? null, 'top'), ...judgeReachAt(r?.end ?? null, 'end'),
  ...Object.entries({ overlay: OVERLAYS, level: LEVELS }).flatMap(([which, all]) => {
    const read = r?.options?.[which] ?? null;
    return read && same([...read].sort(), [...all].sort()) ? [] : [{ fault: 'options', of: `${which} options`, read }];
  })];

/** The marks alone. @param {Pair} pair @param {Mark[] | null | undefined} marks @param {string} [of] @returns {Faults} */
function judgeMarks(pair, marks, of = nameOf(pair)) {
  if (!marks) return [nothingRead(of)];
  const want = stated(pair);
  if (!want) return marks.length ? [{ fault: 'marks where none is stated', of, read: marks.map((m) => m.block) }] : [];
  /** @type {Faults} */
  const faults = [];
  const blocks = [...new Set(marks.map((m) => m.block))].sort((a, b) => a - b);
  const text = marks.map((m) => m.text).join('');
  if (want.text !== null) {
    if (text !== want.text) faults.push({ fault: 'sentence', of, read: text, blocks });
  } else if (!same(blocks, want.blocks)) faults.push({ fault: 'blocks', of, read: blocks, stated: want.blocks });
  for (const [key, value] of Object.entries({ overlay: pair.overlay, level: pair.level, kind: want.kind })) {
    const read = [...new Set(marks.map((m) => m[/** @type {'overlay' | 'level' | 'kind'} */ (key)]))];
    if (read.some((r) => r !== value)) faults.push({ fault: key, of, read, stated: value });
  }
  return faults;
}
/** @param {Pair} pair @param {Shown['selects'] | undefined} selects @returns {Faults} */
const judgeSelects = (pair, selects) => /** @type {const} */ (['overlay', 'level'])
  .flatMap((which) => (selects?.[which] === pair[which] ? [] : [{ fault: `${which} selector`, of: nameOf(pair), read: selects?.[which] ?? null }]));

/** @param {Pair} pair @param {Shown | null} r @returns {Faults} */
export function judgeSelection(pair, r) {
  if (!r) return [nothingRead(nameOf(pair))];
  const says = [stated(pair) ? `${pair.overlay} overlay` : `${pair.overlay} overlay has no entries in this sample`, `${pair.level} level`];
  return [...judgeMarks(pair, r.marks), ...judgeSelects(pair, r.selects),
    ...(says.every((s) => r.status?.includes(s)) ? [] : [{ fault: 'status line', of: nameOf(pair), read: r.status }])];
}

/** The pixels a box touches in the window below the bar, as [left, top, right, bottom]; null for none. @param {Box} box @param {Win} win @returns {Box | null} */
function cut([left, top, right, bottom], win) {
  if (!(right > left && bottom > top)) return null;
  const c = [Math.max(0, Math.floor(left)), Math.max(0, Math.floor(top), Math.ceil(win.bar ?? 0)), Math.min(win.width, Math.ceil(right)), Math.min(win.height, Math.ceil(bottom))];
  return c[2] > c[0] && c[3] > c[1] ? c : null;
}
const widened = (/** @type {Box} */ [left, ...rest]) => [left - RIBBON_PX, ...rest];

/**
 * A pair with the overlay on and off. `elements`: the marked elements with their line boxes, `blocks`: the boxes of
 * the blocks they lie in, `editor`: the box of #editor, all with the overlay on; `window.bar`: the bar's lower edge.
 * @param {Pair} pair @param {Shot | null} on @param {Shot | null} off
 * @param {{ window: Win | null, editor: Box | null, elements: Array<{ block: number, lines: Box[] }>, blocks: Box[] } | null} r
 * @param {{ first: Shot | null, second: Shot | null } | null} [reference] at the sentence level, whose first clause is read
 *   against it: switching off takes the span away and Chromium draws the same letters anew. Two shots with the overlay
 *   on and the mark's look taken off (`referenceCss`); they must be equal in the mark, or the pair is not judged.
 * @returns {{ mark: Faults, elsewhere: Faults, figures: Record<string, any> }} the two clauses apart
 */
export function judgeSeen(pair, on, off, r, reference = null) {
  const of = nameOf(pair);
  if (!on || !off || !r?.window || r.window.bar === null || !r.elements.length) return { mark: [nothingRead(of)], elsewhere: [nothingRead(of)], figures: {} };
  const win = r.window;
  const differs = (/** @type {number} */ x, /** @type {number} */ y) => distance(on.at(x, y), off.at(x, y));
  const inLine = pair.level === 'sentence';
  const [r1, r2] = [reference?.first ?? null, reference?.second ?? null];
  const inside = (/** @type {Box[]} */ boxes, /** @type {number} */ x, /** @type {number} */ y) => boxes.some((b) => x >= b[0] && x < b[2] && y >= b[1] && y < b[3]);
  const cutAll = (/** @type {Box[]} */ boxes) => /** @type {Box[]} */ (boxes.map((b) => cut(b, win) && cut(widened(b), win)).filter(Boolean));
  /** @type {Faults} */
  const mark = [];
  /** @type {number[]} */
  const unseen = [];
  /** @type {Array<Record<string, any>>} */
  const elements = [];
  if (inLine && !(r1 && r2)) mark.push({ fault: 'no reference shot', of });
  r.elements.forEach(({ block, lines }, i) => {
    const parts = cutAll(lines);
    if (!parts.length) {
      unseen.push(block);
      if (i === 0) mark.push({ fault: 'no part in the window', of, block });
      return;
    }
    let [pixels, differing, largest] = [0, 0, 0];
    let [offDiffering, offLargest, unequal] = [0, 0, 0];
    parts.forEach((b, k) => {
      for (let y = b[1]; y < b[3]; y += 1) for (let x = b[0]; x < b[2]; x += 1) {
        if (inside(parts.slice(0, k), x, y)) continue;
        const toOff = differs(x, y);
        const d = !inLine ? toOff : r1 ? distance(on.at(x, y), r1.at(x, y)) : 0;
        pixels += 1;
        largest = Math.max(largest, d);
        if (d > TOLERANCE) differing += 1;
        offLargest = Math.max(offLargest, toOff);
        if (toOff > TOLERANCE) offDiffering += 1;
        if (inLine && r1 && r2 && distance(r1.at(x, y), r2.at(x, y)) > 0) unequal += 1;
      }
    });
    if (inLine && !(r1 && r2)) {
      elements.push({ block, pixels, on_against_off: { differing: offDiffering, largest_difference: offLargest } });
      return;
    }
    elements.push({ block, pixels, differing, largest_difference: largest,
      ...(inLine ? { on_against_off: { differing: offDiffering, largest_difference: offLargest }, reference_shots_differing: unequal } : {}) });
    if (unequal) mark.push({ fault: 'the reference shots differ', of, block, differing: unequal });
    else if (!differing) mark.push({ fault: 'no pixel differs', of, block, pixels, largest_difference: largest });
  });
  const area = r.editor && cut(r.editor, win);
  const own = cutAll(r.blocks);
  let [pixels, differing, largest] = [0, 0, 0];
  /** @type {Box | null} */
  let where = null;
  if (area) for (let y = area[1]; y < area[3]; y += 1) for (let x = area[0]; x < area[2]; x += 1) {
    if (inside(own, x, y)) continue;
    const d = differs(x, y);
    pixels += 1;
    largest = Math.max(largest, d);
    if (d <= TOLERANCE) continue;
    differing += 1;
    where = where ? [Math.min(where[0], x), Math.min(where[1], y), Math.max(where[2], x + 1), Math.max(where[3], y + 1)] : [x, y, x + 1, y + 1];
  }
  /** @type {Faults} */
  const elsewhere = !pixels ? [nothingRead(of)] : differing ? [{ fault: 'pixels differ elsewhere', of, differing, within: where, largest_difference: largest }] : [];
  return { mark, elsewhere, figures: { elements, not_in_the_window: unseen, elsewhere: { pixels, differing, largest_difference: largest, within: where } } };
}

/** @typedef {{ marks: Mark[] | null, label: string | null, pressed: string | null, boxes: Box[] } | null} State */
/** The button pressed twice from (`moves`, `paragraph`); the places are compared with the state before each press. @param {{ before: State, off: State, again: State } | null} r @returns {Faults} */
export function judgeOffOn(r) {
  /** @param {State | undefined} was @param {State | undefined} now @param {string} of @param {string} label @param {string} pressed @returns {Faults} */
  const step = (was, now, of, label, pressed) => {
    if (!was || !now) return [nothingRead(of)];
    /** @type {Faults} */
    const faults = [];
    if (label === 'Overlay off') faults.push(...judgeMarks(FIRST, now.marks, of));
    else if (!now.marks) faults.push(nothingRead(of));
    else if (now.marks.length) faults.push({ fault: 'a mark while off', of, read: now.marks.map((m) => m.block) });
    if (now.label !== label) faults.push({ fault: 'label', of, read: now.label });
    if (now.pressed !== pressed) faults.push({ fault: 'aria-pressed', of, read: now.pressed });
    if (was.boxes.length !== BLOCKS || now.boxes.length !== BLOCKS) return [...faults, { fault: 'number of blocks', of, read: [was.boxes.length, now.boxes.length] }];
    const moved = now.boxes.flatMap((b, block) => (distance(was.boxes[block], b) <= PLACE_PX ? [] : [{ block, before: was.boxes[block], after: b }]));
    return moved.length ? [...faults, { fault: 'block moved', of, moved }] : faults;
  };
  return [...step(r?.before, r?.off, 'off', 'Overlay on', 'true'), ...step(r?.off, r?.again, 'on again', 'Overlay off', 'false')];
}

/** A sentence pair's marks after the press for the off shot and after the second press. @param {Pair} pair @param {{ off: Mark[] | null, again: Mark[] | null } | null} r @returns {Faults} */
export function judgeOffSentence(pair, r) {
  const of = nameOf(pair);
  if (!r?.off || !r.again) return [nothingRead(of)];
  return [...(r.off.length ? [{ fault: 'a mark while off', of, read: r.off.map((m) => m.block) }] : []), ...judgeMarks(pair, r.again)];
}

/** (`register`, `sentence`) after the second sample was chosen. @param {(Shown & { opened: boolean }) | null} r `opened`: the new sample's editor, name and status line came within 10 s @returns {Faults} */
export const judgeKept = (r) => (r ? [...(r.opened === true ? [] : [{ fault: 'the second sample did not open', of: nameOf(KEPT), status: r.status }]), ...judgeMarks(KEPT, r.marks), ...judgeSelects(KEPT, r.selects)]
  : [nothingRead(nameOf(KEPT))]);

/** The fourteen things of "Legend". */
export const LEGEND_ITEMS = ['context', 'gap', 'method', 'finding', 'other'].flatMap((id) => ['swatch', 'name', ...(id === 'other' ? [] : ['definition'])].map((part) => ({ name: `${id} ${part}`, id, part })));
/** The column at one scroll position. `pixels`: the middle pixel of each swatch that is in view. @typedef {{ scroll_top: number, page_scroll: number, window: Win | null, places: Record<string, Place | null> | null, pixels: Record<string, Rgb | null> }} Step */
/** Where each thing of the legend was first in view: the number of the step, or null. @param {Step[] | null} steps */
export const firstInView = (steps) => Object.fromEntries(LEGEND_ITEMS.map(({ name }) => {
  const at = (steps ?? []).findIndex((s) => Math.abs(s.page_scroll - /** @type {Step[]} */ (steps)[0].page_scroll) <= PAGE_PX && !!s.places && !judgeInView(s.places[name], s.window, name).length);
  return [name, at < 0 ? null : at];
}));
/** @param {Step[] | null} steps the first at `scrollTop` 0, then one per turn of the wheel @param {any} genre genre.json @returns {Faults} */
export function judgeLegend(steps, genre) {
  const first = firstInView(steps);
  return LEGEND_ITEMS.flatMap(({ name, id, part }) => {
    if (!steps?.[0]?.places) return [nothingRead(name)];
    const step = first[name] === null ? null : steps[first[name]];
    if (!step) return judgeInView(steps[0].places[name], steps[0].window, name);
    if (part === 'swatch') {
      const [read, hex] = [step.pixels[name], id === 'other' ? genre.legend.other : genre.legend.colors[id]];
      if (!read) return [nothingRead(name)];
      return distance(read, parseColour(hex)) <= TOLERANCE ? [] : [{ fault: 'colour', of: name, read, stated: hex }];
    }
    const [read, text] = [step.places?.[name]?.text, id === 'other' ? 'Other' : genre.moves.find((/** @type {any} */ m) => m.id === id)[part]];
    return read === text ? [] : [{ fault: 'another text', of: name, read, stated: text }];
  });
}

// The two computed forms Chromium emits for this fixture. Preserve sub-channel precision.
const component = String.raw`(\d*\.?\d+(?:e[+-]?\d+)?)`;
const outlineForm = new RegExp(`^color\\(srgb ${component} ${component} ${component} / ${component}\\)$`);
const textForm = /^rgb\((\d+), (\d+), (\d+)\)$/;

/** The first marked paragraph or sentence compared with its text colour or stored move colour.
 * @param {Pair} pair @param {{ outline: string, colour: string } | null} mark @param {any} genre @param {string} theme @returns {Faults} */
export function judgeNeutral(pair, mark, genre, theme) {
  const of = nameOf(pair);
  const mix = outlineForm.exec(mark?.outline ?? '');
  const text = textForm.exec(mark?.colour ?? '');
  if (!mix || !text) return [nothingRead(of)];
  const [r, g, b, alpha] = mix.slice(1).map(Number);
  const rgb = text.slice(1).map(Number);
  if ([r, g, b, alpha].some((v) => !(v >= 0 && v <= 1)) || rgb.some((v) => v > 255)) return [nothingRead(of)];
  if (alpha === 0) return [{ fault: 'transparent', of }];
  let expected = rgb;
  if (pair.overlay === 'moves') {
    const colors = theme === 'dark' ? genre.legend.dark?.colors ?? genre.legend.colors : genre.legend.colors;
    const kind = stated(pair)?.kind;
    if (!kind || !colors[kind]) return [nothingRead(of)];
    expected = parseColour(colors[kind]);
  }
  const read = [r, g, b].map((v) => v * 255);
  return distance(read, expected) <= TOLERANCE ? [] : [{ fault: 'colour', of, read, expected }];
}

/** The controls' stylesheets, appended last; `choice` is a listener that stops the event. */
export const controlCss = {
  look: '.signal, .move { background: none !important; outline: none !important; box-shadow: none !important; padding-left: 0 !important }\n.signal::before { content: none !important }',
  legend: '.legend-panel { display: none }',
  bar: '.bar { position: static }',
  transparent: NEUTRAL_OVERLAYS.map((overlay) => `.signal[data-signal-overlay="${overlay}"]`).join(', ') + ' { --signal-color: transparent !important }',
};
/** The reference at the sentence level: the mark's look taken off, its padding and so every letter's place kept. */
export const referenceCss = '.signal, .move { background: none !important; outline: none !important; box-shadow: none !important; text-decoration: none !important }\n.signal::before { content: none !important }';
/** The readings each control has to fail: the part and their names. @type {Record<string, { part: string, names: string[] }>} */
export const NAMED = {
  transparent: { part: 'seen: the mark', names: MARKED_PAIRS.filter((p) => NEUTRAL_OVERLAYS.includes(p.overlay)).map(nameOf) },
  look: { part: 'seen: the mark', names: LEVELS.map((level) => nameOf({ overlay: 'moves', level })) },
  choice: { part: 'selection', names: PAIRS.map(nameOf).filter((n) => n !== nameOf(FIRST)) },
  legend: { part: 'legend', names: LEGEND_ITEMS.map((i) => i.name) },
  bar: { part: 'controls in reach', names: BAR_ITEMS.map((i) => `${i} at the end`) },
};
/** Which named readings of each control had failed in the run proper: for those the control shows nothing. @param {Record<string, Faults>} parts @returns {Record<string, string[]>} */
export const alreadyFailed = (parts) => Object.fromEntries(CONTROLS.map((c) => [c, NAMED[c].names.filter((n) => parts[NAMED[c].part].some((f) => f.of === n))]));
/** A reading that is missing shows nothing. */
const MISSING = ['nothing read', 'not there', 'no part in the window', 'no reference shot', 'the reference shots differ'];
/** Whether every named reading that passed in the run proper fails under the control. @param {string} control @param {Record<string, Faults>} parts of the run proper @param {Faults} faults under the control */
export function caught(control, parts, faults) {
  const before = alreadyFailed(parts)[control];
  return NAMED[control].names.filter((n) => !before.includes(n)).every((n) => faults.some((f) => f.of === n && !MISSING.includes(f.fault)));
}

/**
 * The sentence of the whole run. Throws when the run did not judge what it has to: that is no reading.
 * @param {Array<{ theme: string, parts: Record<string, Faults>, controls: Record<string, boolean> }>} runs
 */
export function reading(runs) {
  if (!same(runs.map((r) => r.theme).sort(), [...THEMES].sort())) throw new Error('not both themes, once each');
  for (const r of runs) for (const p of PARTS) if (!Array.isArray(r.parts[p])) throw new Error(`not judged: ${r.theme}: ${p}`);
  if (runs.some((r) => r.parts['seen: the mark'].some((f) => f.fault === 'the reference shots differ'))) return UNEQUAL_REFERENCE;
  if (runs.some((r) => CONTROLS.some((c) => r.controls[c] !== true))) return SAYS_NOTHING;
  const failed = runs.flatMap((r) => PARTS.filter((p) => r.parts[p].length).map((p) => `${r.theme}: ${p}`));
  return failed.length ? `failed: ${failed.join(', ')}` : PASS;
}

/** The fixture has no such files, so the demo's server answers 404 and Chromium logs it. @param {string} error */
export const expected404 = (error) => new RegExp(`^log: Failed to load resource: the server responded with a status of 404 .*/api/(sections|support|register|placement)/(${SAMPLES.map((s) => s.replace('.', '\\.')).join('|')})$`).test(error);
