// EP-01: the typing bench's statistics and reading rule on synthetic latencies (no browser here;
// `npm run bench:typing` is the browser run).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { ARMS, MARGIN_MS, armFigures, armOrder, median, p95, reading, voidReasons } from '../bench/typing-stats.js';

/** 5 loads of 120 keys: 110 at `base`, 10 at `base + tail` (so the p95 is the tail). @param {number[]} bases */
const loads = (bases, tail = 5) => bases.map((b) => Array.from({ length: 120 }, (_, i) => (i % 12 === 0 ? b + tail : b)));
const flat = (b) => loads([b, b, b, b, b]);
const read = (plain, off, on) => reading({ plain: armFigures(plain), off: armFigures(off), on: armFigures(on) });

test('median and nearest-rank p95', () => {
  assert.equal(median([3, 1, 2]), 2);
  assert.equal(median([4, 1, 2, 3]), 2.5);
  assert.equal(p95(Array.from({ length: 120 }, (_, i) => 120 - i)), 114);
  assert.equal(p95([7]), 7);
});

test('arm figures: all keys pooled, and the decision figure is the median of the per-load p95', () => {
  const f = armFigures(loads([10, 20, 12, 14, 11]));
  assert.equal(f.keys, 600);
  assert.equal(f.median_ms, 12);
  assert.equal(f.max_ms, 25);
  assert.deepEqual(f.load_p95_ms, [15, 25, 17, 19, 16]);
  assert.equal(f.decision_ms, 17);
  assert.equal(f.p95_ms, 20);
});

test('reading: within the margin, the limit itself included', () => {
  assert.equal(MARGIN_MS, 16.7);
  assert.equal(read(flat(10), flat(12), flat(20)).reading, 'within the margin');
  assert.equal(read(flat(0), flat(16.7), flat(16.7)).reading, 'within the margin');
});

test('reading: outside the margin names the arm or arms', () => {
  assert.equal(read(flat(10), flat(12), flat(27)).reading, 'outside the margin: on');
  assert.equal(read(flat(10), flat(27), flat(12)).reading, 'outside the margin: off');
  assert.equal(read(flat(10), flat(30), flat(40)).reading, 'outside the margin: off, on');
});

test('reading: a noisy plain arm gives no reading, whatever the other arms say', () => {
  const noisy = loads([10, 10, 10, 10, 27]);
  for (const other of [flat(10), flat(90)]) {
    assert.equal(read(noisy, other, other).reading, 'cannot tell: the machine is too noisy');
  }
  assert.equal(read(loads([0, 0, 0, 0, 16.7]), flat(1), flat(1)).reading, 'within the margin');
});

test('arm order rotates each repetition', () => {
  assert.deepEqual(ARMS, ['plain', 'off', 'on']);
  assert.deepEqual([0, 1, 2, 3].map(armOrder), [['plain', 'off', 'on'], ['off', 'on', 'plain'], ['on', 'plain', 'off'], ['plain', 'off', 'on']]);
});

test('a lost key, an unmeasured key or a page error voids the load', () => {
  const good = { sent: 4, latencies: [1, 2, 3], textOk: true, errors: 0 };
  assert.deepEqual(voidReasons(good, 3), []);
  assert.match(voidReasons({ ...good, textOk: false }, 3).join(), /exactly the 4 sent keys/);
  assert.match(voidReasons({ ...good, latencies: [1, NaN, 3] }, 3).join(), /2 of 3 keys measured/);
  assert.match(voidReasons({ ...good, latencies: [1, 2] }, 3).join(), /2 of 3 keys measured/);
  assert.match(voidReasons({ ...good, errors: 2 }, 3).join(), /2 page error/);
});
