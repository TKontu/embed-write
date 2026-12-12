// Frozen RE-11 rules. Inputs are observations, including the block ids from before selection.
import { KIND_COLOURS, MIX, TOLERANCE, mix } from './state-rule.js';

export function judgeSelection(want, state, marks, other) {
  const faults = [];
  if (state.on !== want.on) faults.push('on');
  if (state.overlay !== want.overlay || state.level !== want.level) faults.push('selected pair');
  if (other) faults.push('other marked element');
  if (marks.length !== Number(want.on)) faults.push('mark count');
  if (want.on && marks.length === 1) {
    if (marks[0].id !== want.id) faults.push('block id');
    if (marks[0].overlay !== want.overlay || marks[0].level !== want.level) faults.push('attributes');
  }
  return faults;
}

const distance = (a, b) => Math.max(...a.map((v, i) => Math.abs(v - b[i])));
export function judgeFill(kind, background, pixels) {
  const expected = kind ? mix(KIND_COLOURS[kind], MIX.confirmed.fill, background) : background;
  const worst = pixels.reduce((a, b) => distance(a, expected) >= distance(b, expected) ? a : b);
  const delta = distance(worst, expected);
  return { worst, expected: expected.map(Math.round), max_channel_delta: delta, fault: delta > TOLERANCE };
}

// Compare adjacent snapshots without rounding the movement before the threshold test.
export function judgePlace(before, after) {
  const faults = new Set();
  const blocks = before.blocks.map((old, i) => {
    const next = after.blocks[i];
    if (!next) { faults.add('block count'); return null; }
    const box = distance(old.box, next.box);
    const line = Math.max(0, ...old.lines.slice(0, next.lines.length).map((r, k) => distance(r, next.lines[k])));
    if (box > 0.01) faults.add('box');
    if (line > 0.01 || old.lines.length !== next.lines.length) faults.add('line');
    if (old.node !== next.node) faults.add('node');
    return { box, line, lines: next.lines.length, previous_lines: old.lines.length, same_node: old.node === next.node };
  });
  if (before.blocks.length !== after.blocks.length) faults.add('block count');
  if (after.shifts.length) faults.add('layout shift');
  if (distance(before.scroll, after.scroll)) faults.add('scroll size');
  return { blocks, scroll_before: before.scroll, scroll_after: after.scroll, shifts: after.shifts, faults: [...faults] };
}

export function judgeDocument(expected, actual, steps) {
  const faults = [];
  if (steps.some(n => n !== 0)) faults.push('transaction step');
  if (actual !== expected) faults.push('Markdown');
  return faults;
}

const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
export function controlsCaught({ duplicate, border, shortcut }) {
  const changed = border.filter(s => s.changed);
  return {
    duplicate: duplicate.some(s => s.target) && duplicate.some(s => !s.target) &&
      duplicate.every(s => same(s.marked, s.expected) && same(s.faults, s.target ? ['mark count'] : []) &&
        same(s.fillFaultIds, s.target ? [s.expected[1]] : [])),
    border: changed.length > 0 && changed.every(s => s.faults.includes('line')),
    shortcut: shortcut.on && shortcut.faults.includes('on') && shortcut.faults.includes('mark count'),
  };
}

export function reading(runs) {
  if (runs.length !== 2 || runs.some(r => !r.controls.duplicate || !r.controls.border || !r.controls.shortcut)) {
    return 'a control was missed: the check says nothing';
  }
  return runs.some(r => r.faults) ? 'baseline failed' : 'all parts pass';
}
