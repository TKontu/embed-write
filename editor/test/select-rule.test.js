import { test } from 'node:test';
import assert from 'node:assert/strict';
import { judgeSelection, judgeFill, judgePlace, judgeDocument, reading, controlsCaught } from '../bench/select-rule.js';

const want = { overlay: 'register', level: 'paragraph', on: true, id: 'target' };
const mark = { id: 'target', overlay: 'register', level: 'paragraph' };
const selection = (marks = [mark], state = want, other = 0) => judgeSelection(want, state, marks, other);
test('one mark on the requested id with matching attributes and state passes', () => {
  assert.deepEqual(selection(), []);
});
for (const [name, marks, fault] of [
  ['no marked block', [], 'mark count'],
  ['two marked blocks', [mark, { ...mark, id: 'extra' }], 'mark count'],
  ['the wrong block', [{ ...mark, id: 'other' }], 'block id'],
  ['wrong attributes', [{ ...mark, level: null }], 'attributes'],
]) {
  test(name, () => assert.ok(selection(marks).includes(fault)));
}
test('a different pair restored on turning on fails', () => {
  assert.ok(selection([mark], { ...want, overlay: 'moves' }).includes('selected pair'));
});
test('off rejects a marked block and a marked descendant', () => {
  const off = { ...want, on: false };
  assert.ok(judgeSelection(off, off, [mark], 0).includes('mark count'));
  assert.ok(judgeSelection(off, off, [], 1).includes('other marked element'));
});
const white = [255, 255, 255];
test('a wrong marked fill fails even if the other samples are right', () => {
  assert.ok(judgeFill('m0', white, [[246, 218, 218], white]).fault);
});
test('a tinted unmarked block fails', () => {
  assert.ok(judgeFill(null, white, [[246, 218, 218]]).fault);
});
test('background and the stated mix accept the frozen channel tolerance', () => {
  assert.equal(judgeFill(null, white, [[253, 255, 255]]).fault, false);
  assert.equal(judgeFill('m0', white, [[246, 218, 218]]).fault, false);
});
const place = { blocks: [{ box: [0, 0, 30, 20], lines: [[0, 0, 20, 10]], node: 1 }],
  scroll: [50, 50], shifts: [] };
for (const [name, plant, fault] of [
  ['a moved box', s => { s.blocks[0].box[0] += 0.011; }, 'box'],
  ['a moved line', s => { s.blocks[0].lines[0][0] += 0.011; }, 'line'],
  ['a missing line', s => { s.blocks[0].lines = []; }, 'line'],
  ['a changed node', s => { s.blocks[0].node++; }, 'node'],
  ['a layout shift', s => { s.shifts.push(0.0001); }, 'layout shift'],
  ['a changed scroll size', s => { s.scroll[1]++; }, 'scroll size'],
]) {
  test(name, () => {
    const after = structuredClone(place);
    plant(after);
    assert.ok(judgePlace(place, after).faults.includes(fault));
  });
}
test('movement of exactly 0.01 px is within tolerance', () => {
  const after = structuredClone(place);
  after.blocks[0].lines[0][0] = 0.01;
  assert.deepEqual(judgePlace(place, after).faults, []);
});
test('a selection transaction with a step fails even if the Markdown is identical', () => {
  assert.ok(judgeDocument('expected', 'expected', [0, 1]).includes('transaction step'));
});
test('changed Markdown of the same length fails', () => {
  assert.ok(judgeDocument('expected', 'Expected', [0]).includes('Markdown'));
});
const good = { duplicate: [{ target: true, marked: ['a','b'], expected: ['a','b'], fillFaultIds: ['b'], faults: ['mark count'] },
  { target: false, marked: ['c'], expected: ['c'], fillFaultIds: [], faults: [] }],
  border: [{ changed: true, faults: ['line'] }], shortcut: { on: true, faults: ['on', 'mark count'] } };
test('each missed control makes the reading say nothing', () => {
  for (const miss of [s => s.duplicate[0].marked.pop(), s => s.duplicate[1].faults.push('mark count'),
    s => s.duplicate[1].fillFaultIds.push('c'),
    s => { s.border[0].faults = []; }, s => { s.shortcut.on = false; }]) {
    const sample = structuredClone(good);
    miss(sample);
    const run = { faults: 0, controls: controlsCaught(sample) };
    assert.match(reading([run, run]), /says nothing/);
  }
});
test('two clean themes with all controls caught pass; a baseline fault fails', () => {
  const run = { faults: 0, controls: controlsCaught(good) };
  assert.equal(reading([run, run]), 'all parts pass');
  assert.equal(reading([run, { ...run, faults: 1 }]), 'baseline failed');
});
