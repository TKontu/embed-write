// @ts-check
// EP-03: the memory bench's session arithmetic and its frozen reading rule (memory-browser.js drives the
// browser). The rule is the planner's (D-031), in docs/todo-06-editor.md, set before any figure. Pure.
import { median, minus } from './typing-stats.js';

/** base: overlay off, no analysis; signals: overlay on, new signals each block; planted: the positive control. */
export const ARMS = ['base', 'signals', 'planted'];
/** A block is these 20 letters, then 20 backspaces. */
export const LETTERS = 'abcdefghijklmnopqrst';
export const FULL_KEYS = 20000;
export const FULL_WORDS = 10000;
export const LOADS = 3;
/** Bytes per key: signals over base (1 MB over the session), and the range of base's slopes. */
export const BAR = 50;
export const PLANTED_BAR = 2 * BAR;
export const COUNTERS = /** @type {const} */ (['nodes', 'listeners', 'decorations']);

/** @typedef {{ keys: number, heap: number, nodes: number, listeners: number, decorations: number }} Checkpoint */

/**
 * Ten checkpoints, each at the end of a block; the first 30 % of the keys are warm-up (2 000 and 6 000 at 20 000).
 * @param {number} keys @returns {{ blocks: number, warmup: number, checkpoints: number[] }}
 */
export function session(keys) {
  const block = 2 * LETTERS.length;
  if (!(keys > 0) || keys % (10 * block) !== 0) throw new Error(`the number of keys must be a multiple of ${10 * block}: ${keys}`);
  return { blocks: keys / block, warmup: (3 * keys) / 10, checkpoints: Array.from({ length: 10 }, (_, i) => ((i + 1) * keys) / 10) };
}

/** Least-squares slope. @param {number[][]} points [x, y] */
export function slope(points) {
  const mean = (/** @type {number} */ k) => points.reduce((s, p) => s + p[k], 0) / points.length;
  const mx = mean(0);
  const my = mean(1);
  return points.reduce((s, [x, y]) => s + (x - mx) * (y - my), 0) / points.reduce((s, [x]) => s + (x - mx) ** 2, 0);
}

/** Bytes per key over the checkpoints from `warmup` on. @param {Checkpoint[]} checkpoints @param {number} warmup */
export const heapSlope = (checkpoints, warmup) =>
  minus(slope(checkpoints.filter((c) => c.keys >= warmup).map((c) => [c.keys, c.heap])), 0);

/** Counters that end more than 1 % above their count at `warmup`. @param {Checkpoint[]} checkpoints @param {number} warmup */
export function grown(checkpoints, warmup) {
  const at = /** @type {Checkpoint} */ (checkpoints.find((c) => c.keys === warmup));
  const end = checkpoints[checkpoints.length - 1];
  return COUNTERS.filter((k) => end[k] * 100 > at[k] * 101);
}

/**
 * The frozen rule, its readings in order. A run with a void reason is not read.
 * @param {Record<string, Checkpoint[][]>} loads by arm @param {number} warmup @param {string[]} voids
 * @returns {Record<string, any> & { reading: string }}
 */
export function memoryReading(loads, warmup, voids) {
  if (voids.length) return { reading: 'void', void_reasons: voids };
  for (const a of ARMS) if (loads[a].length !== LOADS) throw new Error(`${a} needs ${LOADS} loads, has ${loads[a].length}`);
  const slopes = Object.fromEntries(ARMS.map((a) => [a, loads[a].map((l) => heapSlope(l, warmup))]));
  const mid = Object.fromEntries(ARMS.map((a) => [a, median(slopes[a])]));
  const planted = minus(mid.planted, mid.signals);
  const range = minus(Math.max(...slopes.base), Math.min(...slopes.base));
  const signals = minus(mid.signals, mid.base);
  const perLoad = loads.signals.map((l) => grown(l, warmup));
  const counters = COUNTERS.filter((k) => perLoad.filter((g) => g.includes(k)).length >= 2);
  let text = 'no leak shown';
  if (signals > BAR || counters.length) text = 'memory grows with the analysis overlay';
  if (range > BAR) text = 'cannot tell: the base is too noisy';
  if (planted < PLANTED_BAR) text = 'cannot tell: the planted leak was not found';
  return { reading: text, planted_minus_signals: planted, base_slope_range: range, signals_minus_base: signals,
    counters_grown: counters, counters_grown_per_signals_load: perLoad,
    slopes_bytes_per_key: slopes, median_slope_bytes_per_key: mid };
}
