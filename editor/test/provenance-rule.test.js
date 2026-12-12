// RE-12: the judging code of the provenance check on planted inputs (no browser here; `npm run bench:provenance`
// is the browser run). Each fault it looks for has to fail, and a missed control has to say nothing.
import { test } from 'node:test';
import assert from 'node:assert/strict';

const rule = await import('../bench/provenance-rule.js');
const [PAPER, INK] = [[255, 255, 255], [0, 0, 0]];
const faultsOf = (x) => [...new Set(x.faults.map((f) => f.fault))];

// --- one drawn block: 100 wide, 60 high, at 10,20; the bar is 3 wide and starts 5 px right of it ---------------
const BOX = [10, 20, 110, 80];
/** @param {(row: number) => number[]} look the bar's colour per row of the block @param {(x: number, y: number) => number[] | null} [over] */
const drawn = (look, over = () => null) => ({ at: (x, y) => over(x, y)
  ?? (x >= 115 && x < 118 && y >= 20 && y < 80 ? look(y - 20) : PAPER) });
const SOLID = () => INK;
const NONE = () => PAPER;
const broken = (on = 6, off = 4, late = 0) => (row) => ((row - late + 10 * (on + off)) % (on + off) < on ? INK : PAPER);
const judged = (kind, look, over, box = BOX) => rule.judgeBar({ kind, text_colour: 'rgb(0, 0, 0)', page: PAPER, ...rule.readBar(drawn(look, over), box) });

test('each kind passes with its own look', () => {
  assert.deepEqual(judged('machine', SOLID).faults, []);
  assert.deepEqual(judged('machine-edited', broken()).faults, []);
  assert.deepEqual(judged('human', NONE).faults, []);
  assert.equal(judged('machine', SOLID).rows, 56, 'without the first and last 2 px');
});

test('each kind fails with the look of another', () => {
  assert.deepEqual(faultsOf(judged('machine', NONE)), ['bar missing']);
  assert.deepEqual(faultsOf(judged('machine', broken())), ['bar missing']);
  assert.deepEqual(faultsOf(judged('machine-edited', SOLID)), ['gap missing']);
  assert.deepEqual(faultsOf(judged('machine-edited', NONE)), ['bar missing']);
  assert.deepEqual(faultsOf(judged('human', SOLID)), ['bar drawn']);
  assert.deepEqual(faultsOf(judged('human', broken())), ['bar drawn']);
});

test('one wrong row is enough in a solid bar and on human text', () => {
  assert.deepEqual(faultsOf(judged('machine', (row) => (row === 30 ? PAPER : INK))), ['bar missing']);
  assert.deepEqual(faultsOf(judged('human', (row) => (row === 30 ? INK : PAPER))), ['bar drawn']);
  assert.deepEqual(judged('machine', (row) => (row < 2 || row > 57 ? PAPER : INK)).faults, [], 'the first and last 2 px are not read');
});

test('a broken bar may be one row off at each change, also with a mixed row there; not more, and not in other lengths', () => {
  for (const late of [-1, 1]) assert.deepEqual(judged('machine-edited', broken(6, 4, late)).faults, [], String(late));
  assert.deepEqual(judged('machine-edited', (row) => (row % 10 === 6 ? [128, 128, 128] : broken()(row))).faults, []);
  for (const late of [-2, 2, 5]) assert.notDeepEqual(judged('machine-edited', broken(6, 4, late)).faults, [], String(late));
  for (const [on, off] of [[4, 6], [5, 5 + 1], [3, 2], [10, 4]]) assert.notDeepEqual(judged('machine-edited', broken(on, off)).faults, [], `${on} on ${off} off`);
  assert.deepEqual(faultsOf(judged('machine-edited', (row) => (row % 10 === 3 ? [128, 128, 128] : broken()(row)))), ['bar missing']);
});

test('a bar of another colour fails; 2 of 255 is allowed, 3 is not', () => {
  assert.deepEqual(judged('machine', () => [2, 0, 2]).faults, []);
  assert.deepEqual(faultsOf(judged('machine', () => [3, 0, 0])), ['bar missing']);
  assert.deepEqual(faultsOf(judged('human', () => [252, 255, 255])), ['bar drawn']);
});

test('a bar too wide to leave the page beside it, and a text colour like the page, cannot be read', () => {
  assert.ok(faultsOf(judged('human', SOLID, (x) => (x >= 115 ? INK : null))).includes('no page beside the bar'));
  assert.ok(faultsOf(rule.judgeBar({ kind: 'machine', text_colour: 'rgb(255, 255, 255)', page: PAPER, ...rule.readBar(drawn(NONE), BOX) })).includes('text colour like the page'));
  assert.throws(() => rule.judgeBar({ kind: 'machine', text_colour: 'color(srgb 0 0 0)', page: PAPER, ...rule.readBar(drawn(SOLID), BOX) }), /colour/);
  assert.throws(() => rule.readBar(drawn(SOLID), [10, 20, 110, 24]), /rows/);
});

test('the bar is read at the right edge + 6.5 px, the page 4 px further right', () => {
  const read = [];
  rule.readBar({ at: (x, y) => { read.push([x, y]); return PAPER; } }, BOX);
  assert.deepEqual([...new Set(read.map(([x]) => x))], [116, 120]);
  assert.deepEqual([Math.min(...read.map(([, y]) => y)), Math.max(...read.map(([, y]) => y))], [22, 77]);
});

// --- place ---------------------------------------------------------------------------------------------------
const state = (over = {}) => ({ boxes: [[0, 0, 100, 40], [0, 50, 100, 90]], lines: [[[0, 0, 90, 20], [0, 20, 60, 40]], [[0, 50, 90, 70]]],
  nodes: [1, 2, 3], scroll: [1366, 900], shifts: [], ...over });
const place = (second) => rule.judgePlace([state(), state(second), state(), state()], [1]);

test('place: equal states pass; a moved box or line, a layout shift, a new node and another scroll size each fail', () => {
  assert.deepEqual(place({}).faults, []);
  assert.deepEqual(place({ boxes: [[0, 0, 100, 40], [0, 50.004, 100, 90]] }).faults, [], 'below 0.01 px');
  assert.deepEqual(faultsOf(place({ boxes: [[0, 0, 100, 40], [0, 50.01, 100, 90]] })), ['moved box']);
  const moved = place({ lines: [state().lines[0], [[3, 50, 93, 70]]] });
  assert.deepEqual(faultsOf(moved), ['moved line']);
  assert.equal(moved.largest_box_difference_px, 3);
  assert.deepEqual(faultsOf(place({ lines: [state().lines[0], [[0, 50, 90, 70], [0, 70, 9, 90]]] })), ['moved line']);
  assert.deepEqual(faultsOf(place({ boxes: [[0, 0, 100, 40]] })), ['moved box']);
  assert.deepEqual(faultsOf(place({ shifts: [0.1] })), ['layout-shift']);
  assert.deepEqual(faultsOf(place({ nodes: [1, 2, 4] })), ['rebuilt']);
  assert.deepEqual(faultsOf(place({ scroll: [1366, 901] })), ['scroll size']);
  assert.deepEqual(faultsOf(place({ scroll: [1367, 900] })), ['scroll size']);
});

test('place: says for each marked block whether its lines moved', () => {
  assert.deepEqual(place({}).marked_lines_moved, [false]);
  assert.deepEqual(place({ lines: [state().lines[0], [[3, 50, 93, 70]]] }).marked_lines_moved, [true]);
  assert.deepEqual(place({ lines: [[[3, 0, 93, 20], [3, 20, 63, 40]], state().lines[1]] }).marked_lines_moved, [false]);
});

// --- beside signals --------------------------------------------------------------------------------------------
test('beside signals: one changed pixel in the box fails, one outside does not', () => {
  const one = (px, py) => ({ at: (x, y) => (x === px && y === py ? INK : PAPER) });
  const same = (px, py) => rule.judgeInside(one(-1, -1), one(px, py), BOX);
  assert.deepEqual(same(116, 30), { pixels: 6000, differing: 0, faults: [] });
  for (const [x, y] of [[10, 20], [109, 79], [60, 50]]) assert.deepEqual(faultsOf(same(x, y)), ['pixels differ']);
  for (const [x, y] of [[9, 20], [110, 30], [60, 80]]) assert.equal(same(x, y).differing, 0);
});

// --- controls and the reading ------------------------------------------------------------------------------------
test('the controls: each has a stylesheet of its own, an unknown name throws', () => {
  const css = rule.CONTROLS.map(rule.controlCss);
  assert.deepEqual(rule.CONTROLS, ['solid', 'border', 'all']);
  assert.equal(new Set(css).size, 3);
  assert.match(css[1], /border-left: 3px solid/);
  assert.throws(() => rule.controlCss('other'), /unknown control/);
});

test('a control is caught only by the fault it plants, on every block it plants it on', () => {
  const bars = (edited, human) => [{ kind: 'human', ...judged('human', human) }, { kind: 'machine', ...judged('machine', SOLID) }, { kind: 'machine-edited', ...judged('machine-edited', edited) }];
  assert.deepEqual(rule.solidCaught(bars(SOLID, NONE)), [true]);
  assert.deepEqual(rule.solidCaught(bars(broken(), NONE)), [false]);
  assert.deepEqual(rule.solidCaught(bars(NONE, NONE)), [false], 'no bar at all is another fault');
  assert.deepEqual(rule.allCaught(bars(broken(), SOLID)), [true]);
  assert.deepEqual(rule.allCaught(bars(SOLID, NONE)), [false]);
});

const run = (theme, over = {}) => ({ theme, faults: { shape: 0, off: 0, place: 0, signals: 0, live: 0, ...over.faults }, shift_observer_alive: true,
  ...over, controls: { solid: [true, true, true, true], border: Array(8).fill(true), all: [true, true, true, true], ...over.controls } });

test('the reading: passes, names the failed parts, and says nothing when a control was missed', () => {
  assert.equal(rule.reading([run('light'), run('dark')]), rule.PASS);
  for (const part of ['shape', 'off', 'place', 'signals', 'live']) {
    assert.equal(rule.reading([run('light'), { ...run('dark'), faults: { ...run('dark').faults, [part]: 1 } }]), `fails: ${part}`);
  }
  const nothing = /says nothing/;
  for (const controls of [{ solid: [true, false, true, true] }, { border: Array(7).fill(true) }, { all: [] }, { border: [...Array(7).fill(true), false] }]) {
    assert.match(rule.reading([run('light', { controls }), run('dark')]), nothing, JSON.stringify(controls));
  }
  assert.match(rule.reading([run('light'), { ...run('dark'), shift_observer_alive: false }]), nothing);
  assert.match(rule.reading([run('light', { controls: { all: [] } }), { ...run('dark'), faults: { ...run('dark').faults, shape: 3 } }]), nothing, 'the controls come first');
  assert.throws(() => rule.reading([run('light')]), /both themes/);
  assert.throws(() => rule.reading([run('light'), run('light')]), /both themes/);
});
