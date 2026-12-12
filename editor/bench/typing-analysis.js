// @ts-check
// IA-03: the analysis arms of the typing bench (`typing-latency.js --analysis`): the stub service, the
// check that an arm did what it names, and the frozen reading rule (assignment R313/A226). No DOM here.
import { MARGIN_MS, minus } from './typing-stats.js';

/** All are createEditor with the overlay on; base has no analysisRequestPlugin, the others name their stub service. */
export const ANALYSIS_ARMS = ['base', 'answering', 'slow', 'erroring', 'stopped'];
export const ANALYSIS_PATH = '/bench-analysis';
export const SLOW_MS = 3000;
/** Of a load's 150 keys, how many must have met a request (and an answer, or an error). */
export const MIN_EVENTS = 100;

/**
 * The frozen rule. @param {Record<string, { load_p95_ms: number[], decision_ms: number }>} figures by arm
 * @returns {{ reading: string, minus_base_ms: Record<string, number>, base_load_p95_range_ms: number }}
 */
export function analysisReading(figures) {
  const { base } = figures;
  const range = minus(Math.max(...base.load_p95_ms), Math.min(...base.load_p95_ms));
  const arms = ANALYSIS_ARMS.slice(1);
  const diff = Object.fromEntries(arms.map((a) => [a, minus(figures[a].decision_ms, base.decision_ms)]));
  const over = arms.filter((a) => diff[a] > MARGIN_MS);
  let text = over.length ? `outside the margin: ${over.join(', ')}` : 'typing not blocked: every arm within the margin';
  if (range > MARGIN_MS) text = 'cannot tell: the machine is too noisy';
  return { reading: text, minus_base_ms: diff, base_load_p95_range_ms: range };
}

/**
 * Why a load did not do what its arm names; empty when it did.
 * @typedef {{ requests_during_keys: number, answers_applied: number, answers_applied_during_keys: number,
 *   on_error: number, unhandled_rejections: number }} Counts
 * @param {string} arm @param {Counts} c @returns {string[]}
 */
export function armFaults(arm, c) {
  const out = [];
  const fails = arm === 'erroring' || arm === 'stopped';
  if (arm !== 'base' && c.requests_during_keys < MIN_EVENTS) out.push(`${c.requests_during_keys} requests during the keys, ${MIN_EVENTS} needed`);
  if (arm === 'answering' && c.answers_applied < MIN_EVENTS) out.push(`${c.answers_applied} answers applied, ${MIN_EVENTS} needed`);
  if (arm === 'slow' && c.answers_applied_during_keys < 1) out.push('no answer applied while keys were typed');
  if (fails && c.on_error < MIN_EVENTS) out.push(`onError called ${c.on_error} times, ${MIN_EVENTS} needed`);
  if (fails && c.answers_applied > 0) out.push(`${c.answers_applied} answers applied, none expected`);
  if (c.unhandled_rejections > 0) out.push(`${c.unhandled_rejections} unhandled rejection(s)`);
  return out;
}

/**
 * Chromium logs each failed request by itself. For the two arms whose requests must fail, that notice
 * about the analysis address is counted apart; everything else stays a page error.
 * @param {string} arm @param {string[]} messages @returns {{ errors: string[], notices: number }}
 */
export function splitErrors(arm, messages) {
  const fails = arm === 'erroring' || arm === 'stopped';
  const errors = messages.filter((m) => !(fails && m.startsWith('log: Failed to load resource') && m.includes(ANALYSIS_PATH)));
  return { errors, notices: messages.length - errors.length };
}

/**
 * The stub service: no analysis, only the arm's way of answering (`?arm=`). An answer holds one signal
 * per sent id, shaped as the page's overlay; kind and confidence change each time, so the tint is redrawn.
 * @param {number} [slowMs]
 * @returns {{ handle: (req: import('node:http').IncomingMessage, reply: import('node:http').ServerResponse) => void,
 *   received: () => number }} received: requests since it was last called
 */
export function analysisStub(slowMs = SLOW_MS) {
  let count = 0;
  let n = 0;
  return {
    handle(req, reply) {
      const arm = new URL(req.url ?? '', 'http://localhost').searchParams.get('arm');
      count += 1;
      let body = '';
      req.on('data', (d) => { body += d; });
      req.on('end', () => {
        if (arm === 'erroring') {
          reply.writeHead(500, { 'content-type': 'text/plain' });
          reply.end('stub service error');
          return;
        }
        const signals = JSON.parse(body).ids.map((/** @type {string} */ id) => {
          n += 1;
          return { node_id: id, kind: `m${n % 5}`, confidence: (n % 10) / 10, layer: n % 2 ? 'confirmed' : 'provisional', level: 'paragraph' };
        });
        const timer = setTimeout(() => {
          reply.writeHead(200, { 'content-type': 'application/json', 'cache-control': 'no-store' });
          reply.end(JSON.stringify({ signals }));
        }, arm === 'slow' ? slowMs : 0);
        reply.on('close', () => clearTimeout(timer));
      });
    },
    received() { const c = count; count = 0; return c; },
  };
}
