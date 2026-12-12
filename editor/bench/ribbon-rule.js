// @ts-check
// RE-03, first part: the judging code of the ribbon check (ribbon-browser.js), free of the browser: the signals of
// the page, where the ribbon is read, the frozen lines of docs/todo-05-visualization.md and the controls'
// stylesheets. Boxes are [left, top, right, bottom] in CSS pixels, which are screenshot pixels at scale 1.
import { TOLERANCE, mix } from './state-rule.js';
import { BAR, THEMES, judgeBar, judgeInside, readBar } from './provenance-rule.js';
import { judgeDocument, judgePlace } from './select-rule.js';

/** @typedef {number[]} Rgb @typedef {number[]} Box @typedef {{ at: (x: number, y: number) => Rgb }} Shot */
/** @typedef {{ kind: string, layer: string, strength: string, level: string }} Mark */
/** @typedef {Array<Record<string, any>>} Faults @typedef {{ faults: Faults }} Judged */
export const BLOCKS = 12;
export const SIGNALLED = 10;
export const PARTS = ['shape', 'tint', 'levels', 'place', 'provenance', 'document'];
export const CONTROLS = ['solid', 'border', 'level'];
export const PASS = 'all parts pass';
/** Stated before any run, in px: the ribbon is read at the block's left edge + `column`, the background at + `page`. */
export const RIBBON = { on: 6, off: 4, column: -10, page: -16, skip: BAR.skip, weak: 0.55 };
/** The selections in their order; the first is the state the page starts in. */
export const STEPS = [
  { name: 'off', on: false, level: 'section' }, { name: 'section', on: true, level: 'section' }, { name: 'paragraph', on: true, level: 'paragraph' },
  { name: 'section again', on: true, level: 'section' }, { name: 'off again', on: false, level: 'section' }];

/** The made-up signal of block i at a level, or null. @param {number} i @param {string} level @returns {Mark | null} */
export function markOf(i, level) {
  if (i >= SIGNALLED) return null;
  if (level === 'paragraph') return { kind: `m${(i + 1) % 5}`, layer: 'confirmed', strength: 'strong', level };
  return { kind: `m${i % 5}`, layer: i % 2 ? 'provisional' : 'confirmed', strength: Math.floor(i / 2) % 2 ? 'weak' : 'strong', level };
}
/** Every signal of the page, with the place of its block instead of the node id. */
export const signals = () => ['section', 'paragraph'].flatMap((level) => Array.from({ length: SIGNALLED }, (_, block) => {
  const { kind, layer, strength } = /** @type {Mark} */ (markOf(block, level));
  return { block, overlay: 'moves', level, kind, layer, confidence: strength === 'weak' ? 0.3 : 0.9 };
}));

const distance = (/** @type {number[]} */ a, /** @type {number[]} */ b) => Math.max(...a.map((v, i) => Math.abs(v - b[i])));
const near = (/** @type {Rgb} */ a, /** @type {Rgb} */ b) => distance(a, b) <= TOLERANCE;
const same = (/** @type {unknown} */ a, /** @type {unknown} */ b) => JSON.stringify(a) === JSON.stringify(b);
export const count = (/** @type {Judged[]} */ list) => list.reduce((n, x) => n + x.faults.length, 0);

/** A computed `--signal-color`, which is the text of the stylesheet: #rgb or #rrggbb. @param {string} value @returns {Rgb} */
export function parseColour(value) {
  const hex = /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(value)?.[1];
  if (!hex) throw new Error(`not a hex colour: ${JSON.stringify(value)}`);
  const full = hex.length === 3 ? [...hex].map((c) => c + c).join('') : hex;
  return [0, 2, 4].map((at) => parseInt(full.slice(at, at + 2), 16));
}

/** The ribbon's middle column and the background beside it, per row of the block without the first and last 2. @param {Shot} shot @param {Box} box */
export function readRibbon(shot, box) {
  const { bar, beside } = readBar(shot, [0, box[1], box[0], box[3]], { column: RIBBON.column, page: RIBBON.page - RIBBON.column });
  return { ribbon: bar, beside };
}

/**
 * One block: `want` is the ribbon it has to show, null for none; `colour` its computed `--signal-color`; `page` the
 * page's own colour. In a broken ribbon the row on either side of each change may be colour, background or a mix of
 * the two; every other row is fixed.
 * @param {{ want: Mark | null, colour: string, page: Rgb, ribbon: Rgb[], beside: Rgb[] }} s
 */
export function judgeRibbon({ want, colour, page, ribbon, beside }) {
  /** @type {Faults} */
  const faults = [];
  if (!ribbon.length || ribbon.length !== beside.length) faults.push({ fault: 'nothing read' });
  const strip = beside.findIndex((p) => !near(p, page));
  if (strip >= 0) faults.push({ fault: 'no page beside the ribbon', row: strip + RIBBON.skip, read: beside[strip], page });
  const own = want && parseColour(colour);
  const ink = (/** @type {Rgb} */ under) => (own && (want.strength === 'weak' ? mix(own, RIBBON.weak, under) : own));
  if (own && near(/** @type {Rgb} */ (ink(page)), page)) faults.push({ fault: 'kind colour like the page', colour, page });
  /** @type {Record<string, Array<[number, Rgb]>>} */
  const wrong = { 'ribbon missing': [], 'gap missing': [], 'ribbon drawn': [], 'another colour at a change': [] };
  const seen = { colour: 0, background: 0, other: 0 };
  let largest = 0;
  ribbon.forEach((read, i) => {
    const row = i + RIBBON.skip;
    const under = beside[i] ?? page;
    const top = ink(under);
    const isInk = top !== null && near(read, top);
    const isPage = near(read, under);
    seen[isInk ? 'colour' : isPage ? 'background' : 'other'] += 1;
    /** @param {Rgb} expected @param {string} fault */
    const fixed = (expected, fault) => {
      largest = Math.max(largest, distance(read, expected));
      if (!near(read, expected)) wrong[fault].push([row, read]);
    };
    if (!want || !top) return fixed(under, 'ribbon drawn');
    const phase = row % (RIBBON.on + RIBBON.off);
    if (want.layer !== 'provisional' || (phase >= 1 && phase < RIBBON.on - 1)) return fixed(top, 'ribbon missing');
    if (phase > RIBBON.on && phase < RIBBON.on + RIBBON.off - 1) return fixed(under, 'gap missing');
    const between = read.every((v, c) => v >= Math.min(top[c], under[c]) - TOLERANCE && v <= Math.max(top[c], under[c]) + TOLERANCE);
    if (!between) wrong['another colour at a change'].push([row, read]);
  });
  for (const [fault, rows] of Object.entries(wrong)) if (rows.length) faults.push({ fault, rows: rows.length, first: rows[0][0], read: rows[0][1] });
  const expected = ink(page);
  return { rows: ribbon.length, rows_colour: seen.colour, rows_background: seen.background, rows_other: seen.other,
    colour_expected: expected && expected.map(Math.round), background_read: page, largest_difference_of_fixed_rows: largest, faults };
}

/**
 * @typedef {{ box: Box, shown: Mark | null, colour: string, text_colour: string, page: Rgb, shot: Shot }} Seen
 * Every block of one step: its attributes and its ribbon, which only the section level shows.
 * @param {typeof STEPS[number]} step @param {Seen[]} blocks
 */
export function judgeStep(step, blocks) {
  const judged = blocks.map((b, i) => {
    const mark = step.on ? markOf(i, step.level) : null;
    const read = judgeRibbon({ want: step.level === 'section' ? mark : null, colour: b.colour, page: b.page, ...readRibbon(b.shot, b.box) });
    const faults = [...(same(b.shown, mark) ? [] : [{ fault: 'attributes', read: b.shown, expected: mark }]), ...read.faults];
    return { step: step.name, block: i, shown: b.shown, box: b.box, ...read, faults };
  });
  return all(judged, { step: step.name });
}
/** A part that read anything but the twelve blocks has a fault of its own. @template {Judged} T @param {T[]} judged @param {Record<string, any>} what @returns {Array<T | Judged>} */
const all = (judged, what) => (judged.length === BLOCKS ? judged : [...judged, { ...what, faults: [{ fault: 'block count', read: judged.length, expected: BLOCKS }] }]);

/** The pixels inside each block's own box with the overlay off and with the section level. @param {Seen[]} off @param {Seen[]} on */
export function judgeTint(off, on) {
  return all(on.map((b, i) => {
    const other = off[i];
    if (!other) return { block: i, faults: [{ fault: 'no block to compare with' }] };
    const inside = judgeInside(other.shot, b.shot, b.box);
    return { block: i, ...inside, faults: [...inside.faults, ...(inside.pixels > 0 ? [] : [{ fault: 'nothing read' }]),
      ...(same(other.box, b.box) ? [] : [{ fault: 'another place', off: other.box, on: b.box }])] };
  }), {});
}

/** RE-12's bar of each block, all machine, with the overlay off and with the section level: there both times, the same pixels. @param {Seen[]} off @param {Seen[]} on */
export function judgeProvenance(off, on) {
  return all(on.map((b, i) => {
    const other = off[i];
    if (!other) return { block: i, faults: [{ fault: 'no block to compare with' }] };
    const [was, now] = [other, b].map((s) => ({ ...readBar(s.shot, s.box), text_colour: s.text_colour, page: s.page }));
    const differing = now.bar.filter((p, row) => !same(p, was.bar[row])).length + Math.abs(now.bar.length - was.bar.length);
    const bars = [was, now].flatMap((s) => judgeBar({ kind: 'machine', ...s }).faults);
    return { block: i, rows: now.bar.length, differing, faults: [...bars, ...(differing ? [{ fault: 'bar column differs', differing }] : []),
      ...(same(other.box, b.box) ? [] : [{ fault: 'another place', off: other.box, on: b.box }])] };
  }), {});
}

/**
 * Each step against the one before. @typedef {Parameters<typeof judgePlace>[0]} Place
 * @param {any[]} states one per entry of STEPS
 */
export function judgeSteps(states) {
  const steps = states.slice(1).map((after, i) => {
    const { faults, ...figures } = judgePlace(states[i], after);
    const found = faults.map((fault) => ({ fault }));
    if ([states[i], after].some((s) => s.blocks.length !== BLOCKS || s.blocks.some((/** @type {any} */ b) => !b.lines.length))) found.push({ fault: 'block count or lines' });
    return { step: STEPS[i + 1]?.name, ...figures, faults: found };
  });
  return states.length === STEPS.length ? steps : [...steps, { step: 'all', faults: [{ fault: 'step count' }] }];
}

/** The serialised text before and after, and for each selection the number of steps of every transaction it sent. @param {string} before @param {string} after @param {number[][]} sent */
export function judgeText(before, after, sent) {
  const faults = judgeDocument(before, after, sent.flat()).map((fault) => ({ fault }));
  if (!before) faults.push({ fault: 'no Markdown' });
  if (sent.length !== STEPS.length - 1 || sent.some((s) => s.length !== 1)) faults.push({ fault: 'transaction count' });
  return { characters: after.length, steps_per_transaction: sent, faults };
}

const has = (/** @type {Judged} */ b, /** @type {string} */ fault) => b.faults.some((f) => f.fault === fault);
/** Control (a): per block, a provisional one fails for its missing gaps and every other one passes. @param {Judged[]} blocks */
export const solidCaught = (blocks) => blocks.map((b, i) => (markOf(i, 'section')?.layer === 'provisional' ? has(b, 'gap missing') : !b.faults.length));
/** Control (b): per step (each changes whether the section level shows), text lines were reported moved. @param {Judged[]} steps */
export const borderCaught = (steps) => steps.map((s) => has(s, 'line'));
/** Control (c), at the paragraph level: per block, a ribbon was reported on one with a signal and on no other. @param {Judged[]} blocks */
export const levelCaught = (blocks) => blocks.map((b, i) => has(b, 'ribbon drawn') === (i < SIGNALLED));

/** A control's stylesheet, put after all others. @param {string} name @param {string} signalsCss the text of signals.css @returns {string} */
export function controlCss(name, signalsCss) {
  const section = '.signal[data-signal-level="section"]';
  const provisional = `${section}[data-signal-layer="provisional"]`;
  if (name === 'solid') {
    return `${provisional}::before { background: var(--signal-color, transparent); }
${provisional}[data-signal-strength="weak"]::before { background: color-mix(in srgb, var(--signal-color, transparent) 55%, transparent); }`;
  }
  if (name === 'border') return `${section} { border-left: 4px solid currentColor; }\n${section}::before { display: none; }`;
  if (name === 'level') {
    const rules = signalsCss.replace(/\/\*[\s\S]*?\*\//g, '').match(/[^{}]+::before\s*\{[^}]*\}/g) ?? [];
    if (rules.length !== 4) throw new Error(`${rules.length} ribbon rules, not four`);
    return rules.map((r) => r.trim().replace('[data-signal-level="section"]', '[data-signal-level="paragraph"]')).join('\n');
  }
  throw new Error(`unknown control: ${name}`);
}

/**
 * The check's reading over both themes; the controls come first.
 * @param {Array<{ theme: string, faults: Record<string, number>, shift_observer_alive: boolean, controls: Record<string, boolean[]> }>} runs
 */
export function reading(runs) {
  if (!same(runs.map((r) => r.theme).sort(), [...THEMES].sort())) throw new Error('the reading needs both themes, once each');
  /** @type {Record<string, number>} */
  const parts = { solid: BLOCKS, border: STEPS.length - 1, level: BLOCKS };
  const said = runs.every((r) => r.shift_observer_alive && CONTROLS.every((c) => r.controls[c]?.length === parts[c] && r.controls[c].every(Boolean)));
  if (!said) return 'the check says nothing: a control was not caught';
  const failed = PARTS.filter((p) => runs.some((r) => r.faults[p] !== 0));
  return failed.length ? `fails: ${failed.join(', ')}` : PASS;
}
