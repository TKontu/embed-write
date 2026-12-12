// @ts-check
// EP-01: statistics and the frozen reading rule of the typing bench (typing-latency.js). Pure.

/** plain: bare ProseMirror; off / on: createEditor with the signal plugin, overlay off / on. */
export const ARMS = ['plain', 'off', 'on'];
/** Set by the planner (D-031) before any browser figure existed: one 60 Hz frame. */
export const MARGIN_MS = 16.7;

/** @param {number[]} xs */
const sorted = (xs) => [...xs].sort((a, b) => a - b);

/** @param {number[]} xs */
export function median(xs) {
  const s = sorted(xs);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/** Nearest-rank 95th percentile. @param {number[]} xs */
export const p95 = (xs) => sorted(xs)[Math.ceil(xs.length * 0.95) - 1];

/** `arms` in the order of repetition `rep`, rotated by one each time. @param {string[]} arms @param {number} rep */
export const rotate = (arms, rep) => arms.map((_, i) => arms[(i + rep) % arms.length]);
/** @param {number} rep */
export const armOrder = (rep) => rotate(ARMS, rep);

/**
 * @param {number[][]} loads one list of key latencies per page load
 * @returns {{ keys: number, median_ms: number, p95_ms: number, max_ms: number, load_p95_ms: number[], decision_ms: number }}
 *   decision_ms: the median over the loads of the per-load p95
 */
export function armFigures(loads) {
  const all = loads.flat();
  const per = loads.map(p95);
  return { keys: all.length, median_ms: median(all), p95_ms: p95(all), max_ms: Math.max(...all),
    load_p95_ms: per, decision_ms: median(per) };
}

/** A difference without binary rounding noise, so a value at the limit is at the limit. @param {number} a @param {number} b */
export const minus = (a, b) => Math.round((a - b) * 1e6) / 1e6;

/**
 * The frozen rule. @param {Record<string, { load_p95_ms: number[], decision_ms: number }>} figures by arm
 * @returns {{ reading: string, off_minus_plain_ms: number, on_minus_plain_ms: number, plain_load_p95_range_ms: number }}
 */
export function reading({ plain, off, on }) {
  const range = minus(Math.max(...plain.load_p95_ms), Math.min(...plain.load_p95_ms));
  const diff = { off: minus(off.decision_ms, plain.decision_ms), on: minus(on.decision_ms, plain.decision_ms) };
  const over = [...(diff.off > MARGIN_MS ? ['off'] : []), ...(diff.on > MARGIN_MS ? ['on'] : [])];
  let text = over.length ? `outside the margin: ${over.join(', ')}` : 'within the margin';
  if (range > MARGIN_MS) text = 'cannot tell: the machine is too noisy';
  return { reading: text, off_minus_plain_ms: diff.off, on_minus_plain_ms: diff.on, plain_load_p95_range_ms: range };
}

/**
 * Why a load voids the run; empty for a good load.
 * @param {{ sent: number, latencies: number[], textOk: boolean, errors: number }} load @param {number} want measured keys
 * @returns {string[]}
 */
export function voidReasons({ sent, latencies, textOk, errors }, want) {
  const out = [];
  if (!textOk) out.push(`the document does not hold exactly the ${sent} sent keys`);
  if (latencies.length !== want || !latencies.every(Number.isFinite)) out.push(`${latencies.filter(Number.isFinite).length} of ${want} keys measured`);
  if (errors > 0) out.push(`${errors} page error(s)`);
  return out;
}
