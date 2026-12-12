// RE-03: the judging code of the ribbon check on planted inputs (no browser here; `npm run bench:ribbon` is the
// browser run). Each fault it looks for has to fail, empty inputs too, and a missed control has to say nothing.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const rule = await import('../bench/ribbon-rule.js');
const { mix } = await import('../bench/state-rule.js');
const css = readFileSync(new URL('../src/signals.css', import.meta.url), 'utf8');
const [PAPER, INK] = [[255, 255, 255], [0, 0, 0]];
const HEX = { m0: '#c33', m1: '#3a3', m2: '#33c', m3: '#a83', m4: '#838' };
const namesOf = (x) => [...new Set(x.faults.map((f) => f.fault))];
const [OFF, SECTION, PARAGRAPH] = rule.STEPS;

// --- a drawn page: twelve blocks, each with its own shot; the block is 100 wide, 60 high, at 43.25,20 -------------
const BOX = [43.25, 20, 143.25, 80];
const inkOf = (mark) => (mark.strength === 'weak' ? mix(rule.parseColour(HEX[mark.kind]), 0.55, PAPER).map(Math.round) : rule.parseColour(HEX[mark.kind]));
const stated = (mark) => (row) => (mark && (mark.layer === 'confirmed' || row % 10 < 6) ? inkOf(mark) : PAPER);
/** @param {(row: number) => number[]} look the ribbon's colour per row @param {any} [over] */
const shotOf = (look, { bar = false, over = () => null } = {}) => ({ at: (x, y) => over(x, y)
  ?? (x >= 31 && x < 35 && y >= 20 && y < 80 ? look(y - 20) : bar && x >= 148 && x < 151 && y >= 20 && y < 80 ? INK : PAPER) });
/** The twelve blocks of a step as stated; `change(block, i)` plants a fault. */
const page = (step, change = (b) => b, { bar = false } = {}) => Array.from({ length: rule.BLOCKS }, (_, i) => {
  const shown = step.on ? rule.markOf(i, step.level) : null;
  return change({ box: BOX, shown, colour: shown ? HEX[shown.kind] : '', text_colour: 'rgb(0, 0, 0)', page: PAPER,
    shot: shotOf(stated(step.level === 'section' ? shown : null), { bar }) }, i);
});
const only = (n, plant) => (b, i) => (i === n ? { ...b, ...plant(b) } : b);
/** The faults of each block of a step, as names. */
const found = (step, change) => rule.judgeStep(step, page(step, change)).map(namesOf);
const alone = (n, faults) => Array.from({ length: rule.BLOCKS }, (_, i) => (i === n ? faults : []));

test('the signals are the frozen ones: all four looks, the last two blocks plain', () => {
  const looks = Array.from({ length: 12 }, (_, i) => rule.markOf(i, 'section')).map((m) => m && `${m.kind} ${m.layer} ${m.strength}`);
  assert.deepEqual(looks, ['m0 confirmed strong', 'm1 provisional strong', 'm2 confirmed weak', 'm3 provisional weak', 'm4 confirmed strong',
    'm0 provisional strong', 'm1 confirmed weak', 'm2 provisional weak', 'm3 confirmed strong', 'm4 provisional strong', null, null]);
  const all = rule.signals();
  assert.equal(all.length, 20);
  for (const s of all) assert.equal(s.confidence, s.level === 'section' && Math.floor(s.block / 2) % 2 ? 0.3 : 0.9);
  for (const s of all.filter((x) => x.level === 'paragraph')) assert.deepEqual([s.kind, s.layer, s.overlay], [`m${(s.block + 1) % 5}`, 'confirmed', 'moves']);
});

test('every step passes as stated', () => {
  for (const step of rule.STEPS) assert.deepEqual(found(step), alone(-1), step.name);
  assert.equal(rule.judgeStep(SECTION, page(SECTION))[0].rows, 56, 'without the first and last 2 px');
});

test('the ribbon is read 10 px and the background 16 px left of the block', () => {
  const read = [];
  rule.readRibbon({ at: (x) => { read.push(x); return PAPER; } }, BOX);
  assert.deepEqual([...new Set(read)], [33, 27]);
});

test('a missing ribbon fails, in each of the four looks', () => {
  for (const n of [0, 1, 2, 3]) assert.deepEqual(found(SECTION, only(n, () => ({ shot: shotOf(() => PAPER) }))), alone(n, ['ribbon missing']));
});

test('a ribbon on a block without a signal fails, one row of it too', () => {
  for (const look of [() => INK, (row) => (row === 30 ? INK : PAPER)]) assert.deepEqual(found(SECTION, only(11, () => ({ shot: shotOf(look) }))), alone(11, ['ribbon drawn']));
});

test('a wrong colour fails: another kind, the strong colour on a weak block, 3 of 255', () => {
  const [strong, weak] = [rule.markOf(0, 'section'), rule.markOf(2, 'section')];
  assert.deepEqual(found(SECTION, only(0, () => ({ shot: shotOf(() => rule.parseColour(HEX.m1)) }))), alone(0, ['ribbon missing']));
  assert.deepEqual(found(SECTION, only(2, () => ({ shot: shotOf(() => rule.parseColour(HEX.m2)) }))), alone(2, ['ribbon missing']));
  assert.deepEqual(found(SECTION, only(2, () => ({ shot: shotOf(() => inkOf(weak).map((v) => v - 2)) }))), alone(-1));
  assert.deepEqual(found(SECTION, only(0, () => ({ shot: shotOf(() => inkOf(strong).map((v) => v - 3)) }))), alone(0, ['ribbon missing']));
});

test('a solid provisional ribbon and a broken confirmed one fail, strong and weak', () => {
  for (const n of [1, 3]) assert.deepEqual(found(SECTION, only(n, (b) => ({ shot: shotOf(() => inkOf(b.shown)) }))), alone(n, ['gap missing']));
  for (const n of [0, 2]) assert.deepEqual(found(SECTION, only(n, (b) => ({ shot: shotOf((row) => (row % 10 < 6 ? inkOf(b.shown) : PAPER)) }))), alone(n, ['ribbon missing']));
});

test('a broken ribbon may be one row off at each change; not more, not in other lengths, and not in a third colour there', () => {
  const broken = (on, off, late) => (b) => ({ shot: shotOf((row) => ((row - late + 100 * (on + off)) % (on + off) < on ? inkOf(b.shown) : PAPER)) });
  for (const late of [-1, 1]) assert.deepEqual(found(SECTION, only(1, broken(6, 4, late))), alone(-1), String(late));
  for (const [on, off, late] of [[6, 4, 2], [6, 4, -2], [4, 6, 0], [5, 6, 0], [3, 2, 0], [10, 4, 0]]) assert.notDeepEqual(found(SECTION, only(1, broken(on, off, late)))[1], [], `${on} ${off} ${late}`);
  const third = (b) => ({ shot: shotOf((row) => (row % 10 === 6 ? [0, 0, 255] : stated(b.shown)(row))) });
  assert.deepEqual(found(SECTION, only(1, third)), alone(1, ['another colour at a change']));
});

test('a ribbon at another level or when off fails', () => {
  for (const step of [PARAGRAPH, OFF]) assert.deepEqual(found(step, only(4, () => ({ shot: shotOf(() => INK) }))), alone(4, ['ribbon drawn']));
});

test('wrong attributes, a strip that hides the background and a kind colour like the page fail', () => {
  assert.deepEqual(found(SECTION, only(0, (b) => ({ shown: { ...b.shown, level: 'paragraph' } }))), alone(0, ['attributes']));
  assert.deepEqual(found(OFF, only(0, () => ({ shown: rule.markOf(0, 'section') }))), alone(0, ['attributes']));
  assert.ok(found(OFF, only(0, () => ({ shot: { at: () => INK } })))[0].includes('no page beside the ribbon'));
  assert.ok(found(SECTION, only(0, () => ({ colour: '#fff' })))[0].includes('kind colour like the page'));
});

test('colours are parsed from three and six digits, anything else is refused', () => {
  assert.deepEqual([rule.parseColour('#c33'), rule.parseColour('#aa8833')], [[204, 51, 51], [170, 136, 51]]);
  for (const bad of ['', 'red', '#12345', 'rgb(0, 0, 0)']) assert.throws(() => rule.parseColour(bad), /hex colour/);
});

test('a tinted block fails, by one pixel too; another place and a block without pixels as well', () => {
  const [off, on] = [page(OFF), page(SECTION)];
  assert.deepEqual(rule.judgeTint(off, on).map(namesOf), alone(-1));
  const spot = (x, y) => (x === 60 && y === 40 ? [254, 255, 255] : null);
  assert.deepEqual(rule.judgeTint(off, page(SECTION, only(5, (b) => ({ shot: shotOf(stated(b.shown), { over: spot }) })))).map(namesOf), alone(5, ['pixels differ']));
  assert.deepEqual(rule.judgeTint(off, page(SECTION, only(5, () => ({ box: [43.25, 21, 143.25, 80] })))).map(namesOf), alone(5, ['another place']));
  const flat = only(5, () => ({ box: [43.25, 20, 43.25, 20] }));
  assert.deepEqual(rule.judgeTint(page(OFF, flat), page(SECTION, flat)).map(namesOf), alone(5, ['nothing read']));
});

test('a changed or missing bar column of the provenance marks fails', () => {
  const [off, on] = [page(OFF, undefined, { bar: true }), page(SECTION, undefined, { bar: true })];
  assert.deepEqual(rule.judgeProvenance(off, on).map(namesOf), alone(-1));
  const near = (x, y) => (x === 149 && y === 40 ? [1, 0, 0] : null);
  const changed = page(SECTION, only(3, (b) => ({ shot: shotOf(stated(b.shown), { bar: true, over: near }) })), { bar: true });
  assert.deepEqual(rule.judgeProvenance(off, changed).map(namesOf), alone(3, ['bar column differs']), 'identical, so without a tolerance');
  assert.ok(rule.judgeProvenance(page(OFF), page(SECTION)).every((b) => namesOf(b).includes('bar missing')), 'no bar in either is not a pass');
});

// --- place, document -----------------------------------------------------------------------------------------------
const place = () => rule.STEPS.map(() => ({ scroll: [1366, 900], shifts: [],
  blocks: Array.from({ length: 12 }, (_, i) => ({ node: i + 1, box: [43, i * 50, 1300, i * 50 + 40], lines: [[43, i * 50, 900, i * 50 + 20]] })) }));
for (const [name, plant, fault] of [
  ['a moved box', (s) => { s.blocks[3].box[0] += 0.011; }, 'box'],
  ['a moved line', (s) => { s.blocks[3].lines[0][0] += 0.011; }, 'line'],
  ['a layout shift', (s) => { s.shifts.push(0.0001); }, 'layout shift'],
  ['a changed node', (s) => { s.blocks[3].node = 99; }, 'node'],
  ['a changed scroll size', (s) => { s.scroll[1] += 1; }, 'scroll size'],
]) {
  test(`${name} fails at the step where it happens`, () => {
    assert.deepEqual(rule.judgeSteps(place()).map(namesOf), [[], [], [], []]);
    const states = place();
    plant(states[4]);
    assert.deepEqual(rule.judgeSteps(states).map(namesOf), [[], [], [], [fault]]);
  });
}

test('a transaction with a step, changed Markdown and a missing transaction fail', () => {
  const sent = [[0], [0], [0], [0]];
  assert.deepEqual(namesOf(rule.judgeText('a', 'a', sent)), []);
  assert.deepEqual(namesOf(rule.judgeText('a', 'a', [[0], [1], [0], [0]])), ['transaction step']);
  assert.deepEqual(namesOf(rule.judgeText('a', 'b', sent)), ['Markdown']);
  for (const few of [[], [[0], [], [0], [0]]]) assert.deepEqual(namesOf(rule.judgeText('a', 'a', few)), ['transaction count']);
  assert.deepEqual(namesOf(rule.judgeText('', '', sent)), ['no Markdown']);
});

test('nothing passes on empty lists', () => {
  assert.deepEqual(namesOf(rule.judgeRibbon({ want: null, colour: '', page: PAPER, ribbon: [], beside: [] })), ['nothing read']);
  for (const list of [rule.judgeStep(SECTION, []), rule.judgeStep(OFF, []), rule.judgeTint([], []), rule.judgeTint([], page(SECTION)), rule.judgeProvenance([], []),
    rule.judgeProvenance([], page(SECTION)), rule.judgeSteps([]), rule.judgeSteps(place().map((s) => ({ ...s, blocks: [] }))),
    rule.judgeSteps(place().map((s) => ({ ...s, blocks: s.blocks.map((b) => ({ ...b, lines: [] })) }))), rule.judgeStep(SECTION, page(SECTION).slice(0, 11))]) {
    assert.ok(rule.count(list) > 0);
  }
});

// --- controls and reading ------------------------------------------------------------------------------------------
test('control (a): caught when every provisional block fails for its gaps and no other block fails', () => {
  const solid = (b) => (b.shown?.layer === 'provisional' ? { ...b, shot: shotOf(() => inkOf(b.shown)) } : b);
  assert.deepEqual(rule.solidCaught(rule.judgeStep(SECTION, page(SECTION, solid))), Array(12).fill(true));
  const missed = rule.solidCaught(rule.judgeStep(SECTION, page(SECTION)));
  assert.deepEqual(missed, Array.from({ length: 12 }, (_, i) => i >= 10 || i % 2 === 0));
  const more = rule.solidCaught(rule.judgeStep(SECTION, page(SECTION, (b, i) => (i === 10 ? { ...b, shot: shotOf(() => INK) } : solid(b)))));
  assert.equal(more[10], false);
});

test('control (b): caught when each of the four steps reports moved lines', () => {
  const states = place();
  for (const n of [1, 3]) for (const b of states[n].blocks) b.lines[0][0] += 4;
  assert.deepEqual(rule.borderCaught(rule.judgeSteps(states)), [true, true, true, true]);
  assert.deepEqual(rule.borderCaught(rule.judgeSteps(place())), [false, false, false, false]);
});

test('control (c): caught when the paragraph level shows a ribbon on each block with a signal', () => {
  const drawn = (b) => ({ ...b, shot: shotOf(stated(b.shown)) });
  assert.deepEqual(rule.levelCaught(rule.judgeStep(PARAGRAPH, page(PARAGRAPH, drawn))), Array(12).fill(true));
  assert.deepEqual(rule.levelCaught(rule.judgeStep(PARAGRAPH, page(PARAGRAPH))), Array.from({ length: 12 }, (_, i) => i >= 10));
});

test('the controls\' stylesheets are the stated ones', () => {
  assert.match(rule.controlCss('border', css), /section"\] \{ border-left: 4px solid currentColor; \}[\s\S]*::before \{ display: none; \}/);
  assert.doesNotMatch(rule.controlCss('solid', css), /gradient/);
  const level = rule.controlCss('level', css);
  const ribbon = css.replace(/\/\*[\s\S]*?\*\//g, '').match(/[^{}]+::before\s*\{[^}]*\}/g).map((r) => r.trim());
  assert.equal(level.replaceAll('"paragraph"', '"section"'), ribbon.join('\n'));
  assert.ok(!level.includes('"section"'));
  assert.throws(() => rule.controlCss('level', ''), /ribbon rules/);
  assert.throws(() => rule.controlCss('other', css), /unknown control/);
});

const run = (theme) => ({ theme, faults: Object.fromEntries(rule.PARTS.map((p) => [p, 0])), shift_observer_alive: true,
  controls: { solid: Array(12).fill(true), border: Array(4).fill(true), level: Array(12).fill(true) } });
test('the reading: pass, the failed parts, or nothing when a control was missed', () => {
  const read = (plant = () => {}) => { const runs = [run('light'), run('dark')]; plant(runs[1]); return rule.reading(runs); };
  assert.equal(read(), rule.PASS);
  for (const p of rule.PARTS) assert.equal(read((r) => { r.faults[p] = 1; }), `fails: ${p}`);
  for (const p of rule.PARTS) assert.notEqual(read((r) => { delete r.faults[p]; }), rule.PASS, `${p} not read`);
  for (const c of rule.CONTROLS) {
    assert.match(read((r) => { r.controls[c][1] = false; r.faults.shape = 1; }), /says nothing/);
    assert.match(read((r) => { r.controls[c] = []; }), /says nothing/);
    assert.match(read((r) => { delete r.controls[c]; }), /says nothing/);
  }
  assert.match(read((r) => { r.shift_observer_alive = false; }), /says nothing/);
  for (const runs of [[], [run('light')], [run('light'), run('light')]]) assert.throws(() => rule.reading(runs), /both themes/);
});
