// RE-05: the judging code of the fit check on planted inputs (no browser here; `npm run bench:fit` is the
// browser run). Equal shapes, a mark that shows only in colour, and a moved box each have to fail.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { setupDom } from './dom.js';

setupDom();
const rule = await import('../bench/fit-rule.js');
const { KIND_COLOURS, MIX, mix } = await import('../bench/state-rule.js');
const WHITE = [255, 255, 255];
const FILL = mix(KIND_COLOURS.m0, MIX.confirmed.fill, WHITE).map(Math.round);
const faultsOf = (x) => x.faults.map((f) => f.fault);

// --- a drawn screenshot: blocks 200 wide, three lines of text, 40 px of pitch between their tops ------------
const W = 200;
const LINES = [[0, 4, 190, 20], [0, 26, 180, 42], [0, 48, 150, 64]]; // block-relative; the block is 66 high
const PITCH = 100;
/** @param {Array<{ fill?: number[], ink?: (x: number, y: number) => boolean }>} looks ink is block-relative, under the text */
function drawn(looks) {
  const at = (x, y) => {
    const i = Math.floor((y - 10) / PITCH);
    const [bx, by] = [x - 10, y - 10 - i * PITCH];
    const b = looks[i];
    if (!b || bx < 0 || bx >= W) return WHITE;
    if (b.ink?.(bx, by)) return [0, 0, 0];
    return by >= 0 && by < 66 ? b.fill ?? FILL : WHITE;
  };
  const shot = { width: W + 20, height: PITCH * looks.length + 20, at };
  const boxes = looks.map((_, i) => ({ box: [10, 10 + i * PITCH, 10 + W, 76 + i * PITCH],
    lines: LINES.map(([l, t, r, b]) => [10 + l, 10 + i * PITCH + t, 10 + r, 10 + i * PITCH + b]) }));
  return { shot, boxes };
}
/** Ink in the two rows under each line of text, where `on` says so. */
const under = (on) => (x, y) => LINES.some(([l, , r, b]) => x >= l && x < r && y >= b + 1 && y < b + 3 && on(x));
const SOLID = under(() => true);
const DOTS = under((x) => x % 4 < 2);
const DASHES = under((x) => x % 12 < 6);
const FITS = ['out-of-place', 'off-register', 'unsupported'];
const judged = (looks, bar = 20) => {
  const { shot, boxes } = drawn(looks);
  return rule.judgeGroup({ kind: 'm0', state: 'confirmed', background: WHITE, bar,
    blocks: boxes.map((b, i) => ({ fit: i < 2 ? null : FITS[i - 2], ...rule.readBlock(shot, b.box, b.lines) })) });
};

test('grey is the stated formula, rounded', () => {
  assert.equal(rule.grey([255, 255, 255]), 255);
  assert.equal(rule.grey([0, 0, 0]), 0);
  assert.equal(rule.grey([204, 51, 51]), Math.round(0.2126 * 204 + 0.7152 * 51 + 0.0722 * 51));
});

test('the band is the lower half of a line and 6 px under it, over the whole block width, past its bottom edge', () => {
  const { boxes: [b] } = drawn([{}]);
  assert.deepEqual(rule.bandsOf(b.box, b.lines), [[0, 12, 200, 26], [0, 34, 200, 48], [0, 56, 200, 70]]);
});

test('lines narrower than half the block are left out; a block with none left, or without its last line, is refused', () => {
  const { boxes: [b] } = drawn([{}]);
  const cut = (i, right) => b.lines.map((l, j) => (j === i ? [l[0], l[1], right, l[3]] : l));
  assert.equal(rule.bandsOf(b.box, cut(1, 100)).length, 2);
  assert.throws(() => rule.bandsOf(b.box, cut(2, 100)), /last line/);
  assert.throws(() => rule.bandsOf(b.box, []), /last line/);
});

test('differing counts per line the pixels more than 16 grey steps apart, and refuses bands of another size', () => {
  const band = (v) => [[v, v, v], [v, v, v]];
  assert.deepEqual(rule.differing([band(100), band(100)], [band(116), band(117)]), [0, 6]);
  assert.throws(() => rule.differing([band(1)], [band(1), band(1)]), /not of one size/);
  assert.throws(() => rule.differing([band(1)], [[[1, 1, 1]]]), /not of one size/);
});

test('the bar is four times the largest no-fit difference, at least 50', () => {
  assert.equal(rule.barFrom([0, 3, 12]), 50);
  assert.equal(rule.barFrom([0, 13, 2]), 52);
  assert.throws(() => rule.barFrom([]), /no-fit/);
});

test('three different lines pass, each against both no-fit blocks and each other, on every line', () => {
  const g = judged([{}, {}, { ink: SOLID }, { ink: DOTS }, { ink: DASHES }]);
  assert.deepEqual(g.faults, []);
  assert.equal(g.against_no_fit.length, 6);
  assert.equal(g.between_fits.length, 3);
  for (const p of [...g.against_no_fit, ...g.between_fits]) assert.equal(p.differing_per_line.length, 3);
  assert.equal(g.fills.length, 5);
});

test('equal shapes fail between the fits and not against no fit', () => {
  const g = judged([{}, {}, { ink: DASHES }, { ink: DASHES }, { ink: DASHES }]);
  assert.deepEqual(faultsOf(g), ['shape', 'shape', 'shape']);
  assert.ok(g.between_fits.every((p) => !p.passes) && g.against_no_fit.every((p) => p.passes));
});

test('a line that misses the last line of text only fails', () => {
  const short = (x, y) => y < 60 && SOLID(x, y);
  const g = judged([{}, {}, { ink: short }, { ink: DOTS }, { ink: DASHES }]);
  assert.deepEqual(g.against_no_fit.map((p) => p.passes), [false, false, true, true, true, true]);
});

test('exactly the bar is not enough', () => {
  const ink = { ink: under((x) => x < 10) }; // 20 pixels a line
  assert.ok(!judged([{}, {}, ink, {}, {}], 20).against_no_fit[0].passes);
  assert.ok(judged([{}, {}, ink, {}, {}], 19).against_no_fit[0].passes);
});

test('a mark that shows only in colour, its grey as the fill, fails against no fit', () => {
  const fill = rule.sameGrey(FILL);
  const g = judged([{}, {}, { fill }, { fill }, { fill }]);
  assert.ok(g.against_no_fit.every((p) => !p.passes));
  assert.equal(g.faults.filter((f) => f.fault === 'fill').length, 3, 'and the fill is not the stated one');
});

test('a fill that a fit changes is a fault even when the shapes differ', () => {
  const g = judged([{}, {}, { ink: SOLID, fill: FILL.map((v) => v - 3) }, { ink: DOTS }, { ink: DASHES }]);
  assert.deepEqual(faultsOf(g), ['fill']);
});

test('the fill is read clear of the band under the text', () => {
  const b = drawn([{ ink: SOLID }]);
  for (const p of rule.readBlock(b.shot, b.boxes[0].box, b.boxes[0].lines).fill) assert.deepEqual(p, FILL);
});

// --- controls -----------------------------------------------------------------------------------------
test('the colour control: another hue, the same grey within 1, for both kinds and states', () => {
  for (const kind of rule.KINDS) {
    for (const state of rule.STATES) {
      const want = mix(KIND_COLOURS[kind], MIX[state].fill, WHITE);
      const got = rule.sameGrey(want);
      assert.ok(Math.abs(rule.grey(got) - rule.grey(want)) <= 1);
      assert.ok(Math.max(...got.map((v, i) => Math.abs(v - want[i]))) > 4, `${kind} ${state} is another colour`);
      assert.ok(rule.controlCss('colour').includes(`rgb(${got.join(', ')})`));
    }
  }
});

test('each control selects on the fit attribute at both levels and plants what the row says', () => {
  for (const name of ['same', 'colour', 'border']) {
    for (const level of ['paragraph', 'sentence']) assert.ok(rule.controlCss(name).includes(`.signal[data-signal-level="${level}"][data-signal-fit`), name);
  }
  assert.match(rule.controlCss('same'), /text-decoration-style: dashed/);
  for (const fit of FITS) assert.ok(rule.controlCss('same').includes(`[data-signal-fit="${fit}"]`));
  assert.match(rule.controlCss('colour'), /text-decoration-line: none/);
  assert.match(rule.controlCss('border'), /border-bottom: 2px solid/);
  assert.throws(() => rule.controlCss('other'), /unknown control/);
});

// --- place ----------------------------------------------------------------------------------------------
const place = (over = {}) => ({ before: { blocks: [[0, 0, 10, 10], [0, 20, 10, 30]], lines: [[1, 1, 9, 9]] },
  after: { blocks: [[0, 0, 10, 10], [0, 20, 10, 30]], lines: [[1, 1, 9, 9]] }, nodesBefore: [1, 2], nodesAfter: [1, 2], shifts: [],
  wantBefore: [null, null], shownBefore: [null, null], wantAfter: ['unsupported', null], shownAfter: ['unsupported', null], ...over });

test('a change of fit that moves nothing has no fault', () => {
  const r = rule.judgePlace(place());
  assert.deepEqual(r.faults, []);
  assert.equal(r.largest_box_difference_px, 0);
  assert.ok(r.same_nodes);
});

test('a moved block, a moved line and a lost line each fail; less than half of 0.01 px does not', () => {
  const blocks = (d) => ({ blocks: [[0, 0, 10, 10], [0, 20 + d, 10, 30 + d]], lines: [[1, 1, 9, 9]] });
  assert.deepEqual(faultsOf(rule.judgePlace(place({ after: blocks(2) }))), ['moved']);
  assert.deepEqual(faultsOf(rule.judgePlace(place({ after: blocks(0.01) }))), ['moved']);
  assert.deepEqual(faultsOf(rule.judgePlace(place({ after: blocks(0.001) }))), []);
  assert.deepEqual(faultsOf(rule.judgePlace(place({ after: { ...place().after, lines: [[1, 1, 9, 9.5]] } }))), ['moved']);
  assert.deepEqual(faultsOf(rule.judgePlace(place({ after: { ...place().after, lines: [] } }))), ['moved']);
});

test('a layout-shift entry, another DOM node, and a fit that did not show each fail', () => {
  assert.deepEqual(faultsOf(rule.judgePlace(place({ shifts: [0.001] }))), ['layout-shift']);
  assert.deepEqual(faultsOf(rule.judgePlace(place({ nodesAfter: [1, 3] }))), ['rebuilt']);
  assert.deepEqual(faultsOf(rule.judgePlace(place({ shownAfter: [null, null] }))), ['no effect']);
  assert.deepEqual(faultsOf(rule.judgePlace(place({ wantAfter: [null, null], shownAfter: [null, null] }))), ['no effect']);
});

// --- reading ----------------------------------------------------------------------------------------------
test('the reading: controls first, then each part', () => {
  const level = (over = {}) => ({ shape_faults: 0, place_faults: 0, shift_observer_alive: true,
    controls: { same: [true], colour: [true], border: [true] }, ...over });
  assert.equal(rule.reading([level(), level()]), 'both parts pass');
  assert.equal(rule.reading([level({ shape_faults: 1 }), level({ place_faults: 2 })]), 'fails: shape, place');
  for (const c of ['same', 'colour', 'border']) {
    for (const v of [[true, false], []]) {
      assert.match(rule.reading([level(), level({ shape_faults: 1, controls: { ...level().controls, [c]: v } })]), /says nothing/);
    }
  }
  assert.match(rule.reading([level(), level({ shift_observer_alive: false })]), /says nothing/);
  assert.throws(() => rule.reading([level()]), /both levels/);
});
