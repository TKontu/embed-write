// IA-03: the analysis arms' reading rule, the "did what it names" check and the stub service, on
// synthetic numbers (no browser here; `npm run bench:typing-analysis` is the browser run).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { ANALYSIS_ARMS, analysisReading, analysisStub, armFaults, splitErrors } from '../bench/typing-analysis.js';
import { armFigures, rotate } from '../bench/typing-stats.js';

/** 5 loads of 120 keys; the p95 of each load is its value. @param {number[]} p95s */
const figures = (p95s) => armFigures(p95s.map((v) => Array(120).fill(v)));
/** @param {Record<string, number>} [over] decision figure by arm, 10 where absent @param {number[]} [base] */
const read = (over = {}, base = [10, 10, 10, 10, 10]) => analysisReading(Object.fromEntries(
  ANALYSIS_ARMS.map((a) => [a, figures(a === 'base' ? base : Array(5).fill(over[a] ?? 10))])));

test('reading: not blocked when every arm is within the margin, the limit itself included', () => {
  const r = read({ answering: 26.7, slow: 12, erroring: 9 });
  assert.equal(r.reading, 'typing not blocked: every arm within the margin');
  assert.deepEqual(r.minus_base_ms, { answering: 16.7, slow: 2, erroring: -1, stopped: 0 });
});

test('reading: outside the margin names each arm over it', () => {
  for (const arm of ANALYSIS_ARMS.slice(1)) assert.equal(read({ [arm]: 26.8 }).reading, `outside the margin: ${arm}`);
  assert.equal(read({ slow: 40, stopped: 30 }).reading, 'outside the margin: slow, stopped');
});

test('reading: a noisy base gives no reading, whatever the other arms say', () => {
  const noisy = [10, 10, 10, 10, 26.8];
  assert.equal(read({}, noisy).reading, 'cannot tell: the machine is too noisy');
  assert.equal(read({ slow: 90 }, noisy).reading, 'cannot tell: the machine is too noisy');
  assert.equal(read({}, [10, 10, 10, 10, 26.7]).base_load_p95_range_ms, 16.7);
  assert.match(read({}, [10, 10, 10, 10, 26.7]).reading, /^typing not blocked/);
});

test('each of the five arms takes each position once in five repetitions', () => {
  const orders = [0, 1, 2, 3, 4].map((rep) => rotate(ANALYSIS_ARMS, rep));
  for (let p = 0; p < 5; p += 1) assert.equal(new Set(orders.map((o) => o[p])).size, 5);
});

const GOOD = {
  base: { requests_during_keys: 0, answers_applied: 0, answers_applied_during_keys: 0, on_error: 0, unhandled_rejections: 0 },
  answering: { requests_during_keys: 100, answers_applied: 100, answers_applied_during_keys: 100, on_error: 0, unhandled_rejections: 0 },
  slow: { requests_during_keys: 100, answers_applied: 1, answers_applied_during_keys: 1, on_error: 0, unhandled_rejections: 0 },
  erroring: { requests_during_keys: 100, answers_applied: 0, answers_applied_during_keys: 0, on_error: 100, unhandled_rejections: 0 },
  stopped: { requests_during_keys: 100, answers_applied: 0, answers_applied_during_keys: 0, on_error: 100, unhandled_rejections: 0 },
};

test('an arm that did what it names has no fault, at the smallest counts allowed', () => {
  for (const arm of ANALYSIS_ARMS) assert.deepEqual(armFaults(arm, GOOD[arm]), [], arm);
});

for (const [arm, change, why] of /** @type {[string, any, RegExp][]} */ ([
  ['answering', { requests_during_keys: 99 }, /99 requests/],
  ['slow', { requests_during_keys: 99 }, /99 requests/],
  ['erroring', { requests_during_keys: 99 }, /99 requests/],
  ['stopped', { requests_during_keys: 99 }, /99 requests/],
  ['answering', { answers_applied: 99 }, /99 answers applied/],
  ['slow', { answers_applied: 20, answers_applied_during_keys: 0 }, /no answer applied while keys were typed/],
  ['erroring', { on_error: 99 }, /onError called 99 times/],
  ['stopped', { on_error: 99 }, /onError called 99 times/],
  ['erroring', { answers_applied: 1 }, /1 answers applied/],
  ['stopped', { answers_applied: 1 }, /1 answers applied/],
  ...ANALYSIS_ARMS.map((a) => [a, { unhandled_rejections: 1 }, /1 unhandled rejection/]),
])) {
  test(`void: ${arm} with ${JSON.stringify(change)}`, () => {
    const out = armFaults(arm, { ...GOOD[arm], ...change });
    assert.equal(out.length, 1);
    assert.match(out[0], why);
  });
}

test("only the browser's own notice of the fault the arm is about is not a page error", () => {
  const notice = 'log: Failed to load resource: net::ERR_CONNECTION_REFUSED http://127.0.0.1:9/bench-analysis?arm=stopped';
  const other = 'log: Failed to load resource: 404 http://127.0.0.1:9/x.js';
  for (const arm of ['erroring', 'stopped']) {
    assert.deepEqual(splitErrors(arm, [notice, other, 'exception: x']), { errors: [other, 'exception: x'], notices: 1 });
  }
  for (const arm of ['base', 'answering', 'slow']) assert.deepEqual(splitErrors(arm, [notice]), { errors: [notice], notices: 0 });
});

test('the stub answers with signals for the sent ids, late when slow, and with a non-JSON 500 when erroring', async () => {
  const stub = analysisStub(80);
  const server = createServer(stub.handle);
  await new Promise((r) => server.listen(0, '127.0.0.1', () => r(undefined)));
  const { port } = /** @type {import('node:net').AddressInfo} */ (server.address());
  const post = (arm) => fetch(`http://127.0.0.1:${port}/bench-analysis?arm=${arm}`, { method: 'POST', body: JSON.stringify({ ids: ['a', 'b'] }) });
  try {
    const { signals } = await (await post('answering')).json();
    assert.deepEqual(signals.map((s) => s.node_id), ['a', 'b']);
    for (const s of signals) assert.deepEqual(Object.keys(s), ['node_id', 'kind', 'confidence', 'layer', 'level']);
    const t = performance.now();
    assert.equal((await (await post('slow')).json()).signals.length, 2);
    assert.ok(performance.now() - t >= 75);
    const bad = await post('erroring');
    assert.equal(bad.status, 500);
    await assert.rejects(bad.json(), SyntaxError);
    assert.equal(stub.received(), 3);
    assert.equal(stub.received(), 0, 'counted per load');
  } finally { server.closeAllConnections(); server.close(); }
});
