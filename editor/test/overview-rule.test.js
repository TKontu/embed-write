// @ts-check
// OV-01, OV-04, OV-03 (demo half): the judging code of the overview browser check, on planted readings.
// Each fault the check looks for is planted alone and must be the fault reported; an empty reading never passes.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { BLOCKS, CONTROLS, PARTS, PASS, SAYS_NOTHING, caught, controlCss, expected404, judgeClosed, judgeColours, judgeDocument, judgeGoTo, judgeList, judgeOpen, judgePieces, judgeReturn, judgeWidths, markdown, moves, reading } from '../bench/overview-rule.js';

const COLOURS = { context: '#4f7cac', gap: '#c0504d', method: '#4f9d69', finding: '#d08b2c' };
const PAGE = [255, 255, 255];
const VIEW = [1366, 768];
/** @param {any} x */
const copy = (x) => structuredClone(x);
const names = (/** @type {Array<Record<string, any>>} */ faults) => faults.map((f) => f.fault);

const closed = { label: 'Show minimap', expanded: 'false', strip_boxes: 0 };
const opened = { label: 'Hide minimap', expanded: 'true', strip_boxes: 1 };
const RUNS = [['context', 6], ['unlabeled', 3], ['method', 12], ['context', 1], ['finding', 12], ['unlabeled', 2], ['finding', 4]];
const RGB = { context: [0x4f, 0x7c, 0xac], method: [0x4f, 0x9d, 0x69], finding: [0xd0, 0x8b, 0x2c], unlabeled: PAGE };
/** The strip as it should be, 1000 px wide inside. */
function strip() {
  let left = 100;
  let start = 0;
  return { inner: 1000, beside: PAGE, pieces: RUNS.map(([move, count]) => {
    const piece = { move, start, count, left, width: Number(count) * 25, pixel: /** @type {any} */ (RGB)[move] };
    left += piece.width;
    start += Number(count);
    return piece;
  }) };
}
const boxes = () => Array.from({ length: BLOCKS }, (_, i) => [20, 200 + i * 90, 900, 280 + i * 90]);
const list = () => [
  { kind: 'missing-move', text: 'Missing move: Gap', button: false, block: null },
  { kind: 'unlabeled', text: 'Unlabeled passage', button: true, block: 6 },
  { kind: 'unlabeled', text: 'Unlabeled passage', button: true, block: 34 }];
const there = () => ({ selection: [34, 34], focus: true, line: [30, 300, 800, 318], viewport: VIEW, inside: true, at_point: 'p' });

test('the fixture is the stated one', () => {
  const blocks = markdown().trimEnd().split('\n\n');
  assert.equal(blocks.length, 40);
  assert.match(blocks[0], /^# [a-z ]+$/);
  for (const b of blocks.slice(1)) {
    assert.match(b, /^[a-z]+( [a-z]+)*$/);
    assert.equal(b.split(' ').length, 60);
  }
  const by = new Map(moves().map((m) => [m.block, m.move]));
  assert.equal(by.size, moves().length);
  assert.deepEqual(Array.from({ length: 40 }, (_, i) => by.get(i) ?? null), RUNS.flatMap(([m, n]) => Array(Number(n)).fill(m === 'unlabeled' ? null : m)));
  assert.ok(moves().every((m) => Object.keys(m).join() === 'block,move'), 'default level and overlay');
});

test('closed: the toggle says so and the strip has no box', () => {
  assert.deepEqual(judgeClosed(closed), []);
  assert.deepEqual(names(judgeClosed({ ...closed, strip_boxes: 1 })), ['the strip has a box']);
  assert.deepEqual(names(judgeClosed({ ...closed, label: 'Hide minimap' })), ['toggle label']);
  assert.deepEqual(names(judgeClosed({ ...closed, expanded: 'true' })), ['toggle state']);
  assert.deepEqual(names(judgeClosed({ ...closed, strip_boxes: null })), ['no strip']);
  assert.deepEqual(names(judgeClosed(null)), ['nothing read']);
});

test('open: the toggle says so and the strip has a box', () => {
  assert.deepEqual(judgeOpen(opened), []);
  assert.deepEqual(names(judgeOpen({ ...opened, label: 'Show minimap' })), ['toggle label']);
  assert.deepEqual(names(judgeOpen({ ...opened, expanded: 'false' })), ['toggle state']);
  assert.deepEqual(names(judgeOpen({ ...opened, strip_boxes: 0 })), ['the strip has no box']);
  assert.deepEqual(names(judgeOpen(null)), ['nothing read']);
});

test('pieces: seven, in order, with their counts', () => {
  const p = strip().pieces;
  assert.deepEqual(judgePieces(p), []);
  assert.ok(judgePieces([]).length, 'an empty strip');
  assert.ok(names(judgePieces(p.slice(0, 6))).includes('number of pieces'), 'a missing piece');
  assert.ok(names(judgePieces([...p, p[6]])).includes('number of pieces'), 'an extra piece');
  const swapped = copy(p);
  [swapped[0], swapped[2]] = [swapped[2], swapped[0]];
  assert.ok(names(judgePieces(swapped)).includes('another piece'), 'misordered in the page');
  const placed = copy(p);
  [placed[1].left, placed[2].left] = [placed[2].left, placed[1].left];
  assert.deepEqual(names(judgePieces(placed)), ['out of order'], 'misordered on the screen');
  const count = copy(p);
  count[3].count = 2;
  assert.deepEqual(judgePieces(count).map((f) => [f.fault, f.piece]), [['count', 3]]);
  const start = copy(p);
  start[3].start = 20;
  assert.deepEqual(judgePieces(start).map((f) => [f.fault, f.piece]), [['first block', 3]]);
});

test('widths: each within 1 px of its share', () => {
  assert.deepEqual(judgeWidths(strip()), []);
  const s = strip();
  s.pieces[4].width += 1;
  assert.deepEqual(judgeWidths(s), [], 'one pixel is allowed');
  s.pieces[4].width += 0.01;
  assert.deepEqual(judgeWidths(s).map((f) => [f.fault, f.piece]), [['width', 4]]);
  assert.deepEqual(names(judgeWidths({ inner: 0, pieces: [] })), ['nothing read']);
  assert.ok(judgeWidths({ ...strip(), inner: 0 }).length);
  assert.ok(judgeWidths({ ...strip(), pieces: strip().pieces.slice(1) }).length, 'fewer pieces than stated');
});

test('colours: the genre file\'s for a labelled piece, the page\'s for an unlabeled one', () => {
  assert.deepEqual(judgeColours(strip(), COLOURS), []);
  for (const piece of [0, 1]) {
    const s = copy(strip());
    s.pieces[piece].pixel = s.pieces[piece].pixel.map((/** @type {number} */ v) => v - 2);
    assert.deepEqual(judgeColours(s, COLOURS), [], 'two of 255 is allowed');
    s.pieces[piece].pixel[1] -= 1;
    assert.deepEqual(judgeColours(s, COLOURS).map((f) => [f.fault, f.piece]), [['colour', piece]]);
    s.pieces[piece].pixel = null;
    assert.deepEqual(judgeColours(s, COLOURS).map((f) => [f.fault, f.piece]), [['no pixel read', piece]]);
  }
  assert.deepEqual(names(judgeColours({ beside: PAGE, pieces: [] }, COLOURS)), ['nothing read']);
  assert.ok(judgeColours({ ...strip(), beside: null }, COLOURS).length);
  assert.ok(judgeColours({ ...strip(), pieces: strip().pieces.slice(1) }, COLOURS).length);
});

test('closed again: every block back in its place', () => {
  assert.deepEqual(judgeReturn(boxes(), boxes()), []);
  const moved = boxes();
  moved[7][1] += 0.009;
  assert.deepEqual(judgeReturn(boxes(), moved), []);
  moved[7][1] += 0.01;
  assert.deepEqual(judgeReturn(boxes(), moved).map((f) => [f.fault, f.block]), [['block moved', 7]]);
  assert.ok(judgeReturn([], []).length);
  assert.ok(judgeReturn(boxes(), boxes().slice(1)).length);
});

test('list: exactly the three entries', () => {
  assert.deepEqual(judgeList(list()), []);
  assert.ok(judgeList([]).length);
  assert.ok(judgeList(list().slice(0, 2)).length, 'a missing entry');
  assert.ok(judgeList([...list(), list()[2]]).length, 'an extra entry');
  assert.ok(judgeList([list()[0], list()[2], list()[1]]).length, 'another order');
  for (const [at, change] of /** @type {Array<[number, object]>} */ ([[0, { button: true }], [1, { button: false }], [2, { block: 35 }], [0, { text: 'Missing move: Method' }], [1, { kind: 'missing-move' }]])) {
    const l = list();
    Object.assign(l[at], change);
    assert.deepEqual(judgeList(l).map((f) => [f.fault, f.entry]), [['another entry', at]]);
  }
});

test('go to: selection, focus, place and cover are judged on their own', () => {
  assert.deepEqual(judgeGoTo(34, there()), []);
  assert.deepEqual(names(judgeGoTo(6, there())), ['selection']);
  assert.deepEqual(names(judgeGoTo(34, { ...there(), selection: [34, 35] })), ['selection']);
  assert.deepEqual(names(judgeGoTo(34, { ...there(), focus: false })), ['focus']);
  assert.deepEqual(names(judgeGoTo(34, { ...there(), line: [30, -1, 800, 17] })), ['place']);
  assert.deepEqual(names(judgeGoTo(34, { ...there(), line: [30, 751, 800, 769] })), ['place']);
  assert.deepEqual(names(judgeGoTo(34, { ...there(), line: [30, 300, 1367, 318] })), ['place']);
  assert.deepEqual(names(judgeGoTo(34, { ...there(), inside: false })), ['cover']);
  assert.deepEqual(names(judgeGoTo(34, { ...there(), line: null, inside: false })), ['place', 'cover']);
  assert.deepEqual(names(judgeGoTo(34, { ...there(), line: [30, 300, 30, 300] })), ['place'], 'a line without a size');
  assert.deepEqual(names(judgeGoTo(34, { selection: [6, 6], focus: false, line: [0, -9, 9, 9], viewport: VIEW, inside: false, at_point: null })), ['selection', 'focus', 'place', 'cover']);
  assert.deepEqual(names(judgeGoTo(34, null)), ['nothing read']);
});

test('document: the same Markdown and no transaction with a step', () => {
  assert.deepEqual(judgeDocument('a', 'a', [0, 0, 0]), []);
  assert.deepEqual(names(judgeDocument('a', 'b', [0, 0, 0])), ['Markdown changed']);
  assert.deepEqual(judgeDocument('a', 'a', [0, 1, 0]), [{ fault: 'a transaction with a step', transaction: 1, steps: 1 }]);
  assert.deepEqual(names(judgeDocument('a', 'a', [])), ['no transaction seen']);
  assert.deepEqual(names(judgeDocument('', '', [0, 0, 0])), ['nothing read']);
});

test('the controls are caught only by the reading each is meant for', () => {
  const open = judgeClosed({ ...closed, strip_boxes: 1 });
  assert.equal(caught.open(open), true);
  assert.equal(caught.open([]), false);
  assert.equal(caught.open(judgeClosed({ ...closed, label: 'x' })), false);
  assert.equal(caught.open(judgeClosed(null)), false);

  const even = strip();
  for (const p of even.pieces) p.width = 1000 / 7;
  assert.equal(caught.widths(judgeWidths(even)), true);
  assert.equal(caught.widths([]), false);
  assert.equal(caught.widths(judgeWidths({ inner: 0, pieces: [] })), false);

  const was = there();
  const covered = { ...there(), inside: false, at_point: 'body' };
  assert.equal(caught.cover(34, was, covered), true);
  assert.equal(caught.cover(34, was, was), false, 'the cover was not seen');
  assert.equal(caught.cover(34, was, { ...covered, focus: false }), false);
  assert.equal(caught.cover(34, was, { ...covered, selection: [6, 6] }), false);
  assert.equal(caught.cover(34, was, { ...covered, line: [30, 200, 800, 218] }), false);
  assert.equal(caught.cover(34, null, null), false);
  assert.equal(caught.cover(34, { ...was, line: null }, { ...covered, line: null }), false);

  const painted = strip();
  for (const p of painted.pieces) p.pixel = p.move === 'unlabeled' ? [255, 0, 255] : [0, 0, 0];
  assert.equal(caught.colours(judgeColours(painted, COLOURS)), true);
  painted.pieces[1].pixel = PAGE;
  assert.equal(caught.colours(judgeColours(painted, COLOURS)), false, 'one unlabeled piece passed');
  assert.equal(caught.colours(judgeColours({ beside: PAGE, pieces: [] }, COLOURS)), false);
  assert.deepEqual(Object.keys(caught), CONTROLS);
  assert.deepEqual(Object.keys(controlCss), CONTROLS);
});

/** @param {string} theme @param {number[]} page */
const run = (theme, page) => ({ theme, page, parts: Object.fromEntries(PARTS.map((p) => [p, /** @type {any[]} */ ([])])), controls: Object.fromEntries(CONTROLS.map((c) => [c, true])) });
const both = () => [run('light', [255, 255, 255]), run('dark', [18, 18, 18])];

test('reading: every part of both themes, a missed control says nothing', () => {
  assert.equal(reading(both()), PASS);
  const failed = both();
  failed[1].parts['go up'] = [{ fault: 'cover' }];
  assert.equal(reading(failed), 'failed: dark: go up');
  for (const control of CONTROLS) {
    const missed = both();
    missed[0].controls[control] = false;
    missed[0].parts.list = [{ fault: 'another entry' }];
    assert.equal(reading(missed), SAYS_NOTHING);
    delete missed[0].controls[control];
    assert.equal(reading(missed), SAYS_NOTHING);
  }
  assert.throws(() => reading([]), /not both themes/);
  assert.throws(() => reading(both().slice(1)), /not both themes/);
  assert.throws(() => reading([run('light', PAGE), run('light', PAGE)]), /not both themes/);
  assert.throws(() => reading([run('light', PAGE), run('dark', PAGE)]), /background/);
  const unread = both();
  delete unread[0].parts.widths;
  assert.throws(() => reading(unread), /not judged: light: widths/);
});

test('only the stated 404 answers are expected', () => {
  const log = (/** @type {string} */ path, status = 404) => `log: Failed to load resource: the server responded with a status of ${status} (Not Found) http://127.0.0.1:4321${path}`;
  for (const kind of ['sections', 'support', 'register', 'placement']) assert.equal(expected404(log(`/api/${kind}/overview.md`)), true);
  assert.equal(expected404(log('/api/sections/other.md')), false);
  assert.equal(expected404(log('/api/moves/overview.md')), false);
  assert.equal(expected404(log('/api/sections/overview.md', 500)), false);
  assert.equal(expected404('exception: Error: 404 http://127.0.0.1:4321/api/sections/overview.md'), false);
});
