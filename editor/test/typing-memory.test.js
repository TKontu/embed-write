// EP-03: the memory bench's session arithmetic and frozen reading rule, on synthetic numbers (no browser
// here; `npm run bench:memory` is the browser run).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { ARMS, LETTERS, heapSlope, memoryReading, session, slope } from '../bench/memory-stats.js';
import { rotate } from '../bench/typing-stats.js';

const FULL = session(20000);

/** One load with heap growing `perKey` bytes a key; `end` replaces counters at the last checkpoint. */
const load = (perKey, end = {}) => FULL.checkpoints.map((keys, i, all) => ({
  keys, heap: 5e6 + perKey * keys, nodes: 1000, listeners: 100, decorations: 200, ...(i === all.length - 1 ? end : {}) }));
const three = (v) => (Array.isArray(v) ? v : [v, v, v]).map((x) => (typeof x === 'number' ? load(x) : x));
const read = ({ base = 10, signals = 10, planted = 500 } = {}, voids = []) =>
  memoryReading({ base: three(base), signals: three(signals), planted: three(planted) }, FULL.warmup, voids);

test('session: 500 blocks of 20 letters and 20 backspaces, a checkpoint every 2 000 keys, 6 000 of warm-up', () => {
  assert.equal(LETTERS.length, 20);
  assert.equal(FULL.blocks, 500);
  assert.equal(FULL.warmup, 6000);
  assert.deepEqual(FULL.checkpoints, [2000, 4000, 6000, 8000, 10000, 12000, 14000, 16000, 18000, 20000]);
  assert.ok(FULL.checkpoints.every((k) => k % 40 === 0)); // only at the end of a block, so the text is the opened one
});

test('session: the trial has the same shape; a length that splits a block is refused', () => {
  const trial = session(400);
  assert.deepEqual([trial.blocks, trial.warmup, trial.checkpoints.length, trial.checkpoints[9]], [10, 120, 10, 400]);
  for (const n of [0, 100, 410, NaN]) assert.throws(() => session(n), /multiple of 400/);
});

test('slope: least squares on known points', () => {
  assert.equal(slope([[0, 1], [1, 3], [2, 5]]), 2);
  assert.equal(slope([[0, 0], [1, 1], [2, 0], [3, 3]]), 0.8);
  assert.equal(slope([[0, 4], [5, 4]]), 0);
});

test('heap slope: from 6 000 keys on, that checkpoint included; warm-up does not count', () => {
  const warm = load(7).map((c) => (c.keys < 6000 ? { ...c, heap: 9e9 } : c));
  assert.equal(heapSlope(warm, 6000), 7);
  const at = load(7).map((c) => (c.keys === 6000 ? { ...c, heap: 0 } : c));
  assert.notEqual(heapSlope(at, 6000), 7);
});

test('each arm takes each position once in three loads', () => {
  for (let p = 0; p < 3; p += 1) assert.equal(new Set([0, 1, 2].map((rep) => rotate(ARMS, rep)[p])).size, 3);
});

test('reading 1: the planted leak not found, under 100 over signals; it comes before every other', () => {
  const text = 'cannot tell: the planted leak was not found';
  assert.equal(read({ planted: 109 }).reading, text);
  assert.notEqual(read({ planted: 110 }).reading, text);
  assert.equal(read({ base: [0, 0, 90], signals: 500, planted: 510 }).reading, text);
});

test('reading 2: a base range over 50 is too noisy; it comes before growth', () => {
  const text = 'cannot tell: the base is too noisy';
  assert.equal(read({ base: [0, 10, 51] }).reading, text);
  assert.notEqual(read({ base: [0, 10, 50] }).reading, text);
  assert.equal(read({ base: [0, 10, 51], signals: 300 }).reading, text);
});

test('reading 3: growth of the heap, signals over base by more than 50', () => {
  const text = 'memory grows with the analysis overlay';
  assert.equal(read({ signals: 61 }).reading, text);
  assert.equal(read({ signals: 60 }).reading, 'no leak shown');
  assert.equal(read({ signals: [0, 10, 900] }).reading, 'no leak shown'); // the median of the loads
});

for (const [counter, bar] of /** @type {[string, number][]} */ ([['nodes', 1010], ['listeners', 101], ['decorations', 202]])) {
  test(`reading 3: growth of ${counter} by more than 1 % in 2 of 3 loads`, () => {
    const over = () => load(10, { [counter]: bar + 1 });
    assert.equal(read({ signals: [over(), over(), load(10)] }).reading, 'memory grows with the analysis overlay');
    assert.deepEqual(read({ signals: [over(), load(10), over()] }).counters_grown, [counter]);
    assert.equal(read({ signals: [over(), load(10), load(10)] }).reading, 'no leak shown');
    const at = () => load(10, { [counter]: bar });
    assert.equal(read({ signals: [at(), at(), at()] }).reading, 'no leak shown');
    assert.equal(read({ base: [over(), over(), over()] }).reading, 'no leak shown'); // only `signals` is asked
  });
}

test('reading 4: else no leak shown; the base slope is reported and decides nothing', () => {
  const r = read({ base: 400, signals: 400, planted: 900 });
  assert.equal(r.reading, 'no leak shown');
  assert.deepEqual(r.median_slope_bytes_per_key, { base: 400, signals: 400, planted: 900 });
  assert.equal(r.signals_minus_base, 0);
  assert.equal(r.planted_minus_signals, 500);
  assert.equal(r.base_slope_range, 0);
});

test('a void run is not read, whatever its figures', () => {
  assert.deepEqual(read({ signals: 900 }, ['load 1, base: a key was lost']),
    { reading: 'void', void_reasons: ['load 1, base: a key was lost'] });
  assert.equal(memoryReading({ base: [], signals: [], planted: [] }, 6000, ['x']).reading, 'void');
  assert.throws(() => memoryReading({ base: three(1), signals: three(1), planted: [load(1)] }, 6000, []), /3 loads/);
});
