// RE-08: the judging code of the weak-signal check on planted inputs (no browser here; `npm run bench:weak`
// is the browser run). Faded text, a low-contrast text pixel, a wrong fill and a weak mark equal to the
// strong one each have to fail, and a missed control has to make the check say nothing.
import { test } from 'node:test';
import assert from 'node:assert/strict';

const rule = await import('../bench/weak-rule.js');
const { KIND_COLOURS, MIX, mix } = await import('../bench/state-rule.js');
const PAGE = { light: { background: [255, 255, 255], ink: [0, 0, 0] }, dark: { background: [18, 18, 18], ink: [255, 255, 255] } };
const kindsOf = (faults) => faults.map((f) => f.fault);
const css = (c) => `rgb(${c.join(', ')})`;

// --- a drawn screenshot: one block 200 wide and 66 high at 10,10, with three lines of text ------------------
const BOX = [10, 10, 210, 76];
const LINES = [[10, 14, 200, 30], [10, 36, 190, 52], [10, 58, 160, 74]];
/** @param {'light' | 'dark'} theme @param {any} over */
function block(theme, { kind = 'm0', state = 'confirmed', strength = 'strong', fill, edge, ink, opacity = [], color, plain } = {}) {
  const page = PAGE[theme];
  const stated = rule.MIXES[strength][state];
  const f = (fill ?? mix(KIND_COLOURS[kind], stated.fill, page.background)).map(Math.round);
  const e = edge === undefined ? (stated.edge ? mix(KIND_COLOURS[kind], stated.edge, f).map(Math.round) : null) : edge;
  const inkAt = ink ?? page.ink;
  const at = (x, y) => {
    if (x < BOX[0] || x >= BOX[2] || y < BOX[1] || y >= BOX[3]) return page.background;
    if (e && (x === BOX[0] || x === BOX[2] - 1 || y === BOX[1] || y === BOX[3] - 1) && (x + y) % 5 < 3) return e;
    return LINES.some(([l, t, r, b]) => x > l + 1 && x < r - 2 && y > t + 3 && y < b - 3 && x % 4 === 0) ? inkAt : f;
  };
  return { kind, state, strength, colour: KIND_COLOURS[kind], background: page.background, ...rule.readBlock({ at }, BOX, LINES),
    opacity: { own: '1', other: [], ...(opacity.length ? { own: opacity[0] } : {}) }, text_colour: color ?? css(page.ink), plain_colour: plain ?? css(page.ink) };
}
const judged = (theme, over) => rule.judgeBlock(block(theme, over));

test('the four stated mixes: the strong ones are the state check\'s, the weak ones 0.55 of them', () => {
  for (const state of ['confirmed', 'provisional']) {
    assert.deepEqual(rule.MIXES.strong[state], MIX[state]);
    for (const [k, v] of Object.entries(MIX[state])) assert.ok(Math.abs(rule.MIXES.weak[state][k] - 0.55 * v) < 1e-9, `${state} ${k}`);
  }
  assert.deepEqual(rule.MIXES.weak, { confirmed: { fill: 0.099 }, provisional: { fill: 0.044, edge: 0.33 } });
});

test('contrast is the WCAG ratio', () => {
  assert.equal(rule.contrast([0, 0, 0], [255, 255, 255]), 21);
  assert.equal(rule.contrast([7, 7, 7], [7, 7, 7]), 1);
  assert.ok(Math.abs(rule.contrast([0x77, 0x77, 0x77], [255, 255, 255]) - 4.48) < 0.005);
  assert.equal(rule.contrast([255, 255, 255], [18, 18, 18]), rule.contrast([18, 18, 18], [255, 255, 255]));
});

test('the stated looks pass in both themes, for every kind, state and strength', () => {
  for (const theme of ['light', 'dark']) {
    for (const kind of Object.keys(KIND_COLOURS)) {
      for (const state of ['confirmed', 'provisional']) {
        const [strong, weak] = ['strong', 'weak'].map((strength) => block(theme, { kind, state, strength }));
        for (const b of [strong, weak]) {
          const j = rule.judgeBlock(b);
          assert.deepEqual([...j.text_faults, ...j.mark_faults], [], `${theme} ${kind} ${state} ${b.strength}`);
          assert.ok(j.colour_contrast >= 4.5 && j.pixel_contrast >= 4.5);
        }
        assert.deepEqual(rule.judgeWeaker(strong, weak).faults, []);
      }
    }
  }
});

test('a block without a signal is read against the page: no fill, no edge', () => {
  const bare = { kind: null, state: null, strength: null, colour: null };
  const b = { ...block('light', { fill: [255, 255, 255], edge: null }), ...bare };
  const j = rule.judgeBlock(b);
  assert.deepEqual([j.text_faults, j.mark_faults, j.fill_expected], [[], [], [255, 255, 255]]);
  assert.deepEqual(kindsOf(rule.judgeBlock({ ...block('light', {}), ...bare }).mark_faults).slice(0, 1), ['fill']);
});

test('faded text fails: an opacity on the block, on another element around or in it, or another colour', () => {
  assert.deepEqual(kindsOf(judged('dark', { opacity: ['0.55'] }).text_faults), ['opacity']);
  const b = block('dark', {});
  assert.deepEqual(kindsOf(rule.judgeBlock({ ...b, opacity: { own: '1', other: ['0.9'] } }).text_faults), ['opacity']);
  assert.deepEqual(kindsOf(judged('light', { color: 'rgb(60, 60, 60)' }).text_faults), ['text colour']);
  assert.deepEqual(kindsOf(judged('light', { color: 'rgba(0, 0, 0, 0.5)' }).text_faults), ['text colour', 'colour contrast']);
});

test('a text colour under the floor fails even when every block has it', () => {
  const grey = 'rgb(140, 140, 140)';
  assert.deepEqual(kindsOf(judged('light', { color: grey, plain: grey }).text_faults), ['colour contrast']);
});

test('a low-contrast text pixel fails though the computed values are clean; 4.5 is the floor', () => {
  const j = judged('light', { strength: 'weak', ink: [115, 115, 115] });
  assert.deepEqual(kindsOf(j.text_faults), ['pixel contrast']);
  assert.ok(j.pixel_contrast < 4.5 && j.colour_contrast > 4.5);
  assert.deepEqual(j.pixel_read, [115, 115, 115]);
  assert.deepEqual(judged('light', { strength: 'weak', ink: [90, 90, 90] }).text_faults, []);
});

test('text that was not painted fails, and an outline does not stand in for it', () => {
  const b = block('light', { state: 'provisional', ink: mix(KIND_COLOURS.m0, 0.08, [255, 255, 255]).map(Math.round), edge: [0, 0, 0] });
  assert.ok(kindsOf(rule.judgeBlock(b).text_faults).includes('pixel contrast'));
  assert.throws(() => rule.readBlock({ at: () => [0, 0, 0] }, BOX, []), /no text/);
});

test('a wrong fill fails: more than 2 of 255 off in one channel, at any of the points', () => {
  const want = mix(KIND_COLOURS.m0, 0.099, [255, 255, 255]);
  const b = block('light', { strength: 'weak' });
  const off = (green) => rule.judgeBlock({ ...b, fill: b.fill.map((f, i) => (i === 7 ? [f[0], green, f[2]] : f)) }).mark_faults;
  assert.deepEqual(off(Math.floor(want[1] + 2)), []);
  assert.deepEqual(kindsOf(off(Math.floor(want[1] + 2) + 1)), ['fill']);
  const all = judged('light', { strength: 'weak', fill: [want[0], want[1] + 4, want[2]] }).mark_faults;
  assert.equal(all[0].fault, 'fill');
});

test('an edge that does not belong to its state fails at both strengths', () => {
  for (const strength of ['strong', 'weak']) {
    const none = judged('light', { state: 'provisional', strength, edge: null });
    assert.deepEqual(kindsOf(none.mark_faults), Array(4).fill('edge'));
    const extra = judged('light', { state: 'confirmed', strength, edge: [200, 100, 100] });
    assert.ok(kindsOf(extra.mark_faults).includes('edge'));
  }
});

test('a solid outline fails for want of gaps; a side with under 10 clear pixels needs a dash only', () => {
  const b = block('light', { state: 'provisional', strength: 'weak' });
  const dash = mix(KIND_COLOURS.m0, 0.33, b.fill[0]).map(Math.round);
  const top = (pixels) => kindsOf(rule.judgeBlock({ ...b, edges: { ...b.edges, top: pixels } }).mark_faults);
  assert.deepEqual(top(Array(10).fill(dash)), ['edge']);
  assert.deepEqual(top(Array(9).fill(dash)), []);
  assert.deepEqual(top([]), ['edge']);
});

test('a weak mark equal to the strong one, or stronger, fails', () => {
  for (const theme of ['light', 'dark']) {
    for (const state of ['confirmed', 'provisional']) {
      const strong = block(theme, { state });
      const asStrong = { ...strong, strength: 'weak' };
      assert.deepEqual(kindsOf(rule.judgeWeaker(strong, asStrong).faults), ['not weaker']);
      assert.ok(kindsOf(rule.judgeBlock(asStrong).mark_faults).includes('fill'));
      assert.deepEqual(kindsOf(rule.judgeWeaker(block(theme, { state, strength: 'weak' }), strong).faults), ['not weaker']);
    }
  }
});

// --- controls ---------------------------------------------------------------------------------------------
test('the controls plant what the row says, at both levels, over every rule of signals.css', () => {
  for (const name of ['old', 'same']) {
    const sheet = rule.controlCss(name);
    for (const level of ['paragraph', 'sentence']) assert.ok(sheet.includes(`[data-signal-level="${level}"]`), name);
    for (const part of ['18%', '8%', '60%']) assert.ok(sheet.includes(part), `${name} ${part}`);
    for (const sel of sheet.replace(/\{[^}]*\}/g, ',').split(',').map((s) => s.trim()).filter(Boolean)) {
      assert.ok(sel.includes('[data-signal-strength="weak"]'), sel);
      assert.ok((sel.match(/\.|\[/g) ?? []).length > 4, `${sel} beats the weak provisional rule`);
    }
  }
  assert.match(rule.controlCss('old'), /opacity: 0\.55/);
  assert.ok(!rule.controlCss('same').includes('opacity'));
  assert.throws(() => rule.controlCss('other'), /unknown control/);
});

/** The blocks of a control run as the judge sees them. */
const controlRun = (theme, make) => Object.keys(KIND_COLOURS).flatMap((kind) => ['confirmed', 'provisional'].map((state) => {
  const strong = block(theme, { kind, state });
  const weak = make({ kind, state, strong });
  return { kind, state, strong: rule.judgeBlock(strong), weak: rule.judgeBlock(weak), weaker: rule.judgeWeaker(strong, weak) };
}));
const faded = (theme) => ({ kind, state }) => block(theme, { kind, state, strength: 'weak', opacity: ['0.55'],
  ink: mix(PAGE[theme].ink, 0.55, PAGE[theme].background).map(Math.round) });

test('the old rule is caught by the opacity in both themes and, in the light one, by the pixels of weak confirmed blocks', () => {
  for (const theme of ['light', 'dark']) assert.ok(rule.oldRuleCaught(theme, controlRun(theme, faded(theme))).every((c) => c.caught), theme);
  const clean = (theme) => controlRun(theme, ({ kind, state }) => block(theme, { kind, state, strength: 'weak' }));
  for (const theme of ['light', 'dark']) assert.ok(rule.oldRuleCaught(theme, clean(theme)).every((c) => !c.caught), theme);
  const opacityOnly = controlRun('light', ({ kind, state }) => block('light', { kind, state, strength: 'weak', opacity: ['0.55'] }));
  assert.deepEqual(rule.oldRuleCaught('light', opacityOnly).map((c) => c.caught), Array(5).fill([false, true]).flat());
});

test('weak drawn as strong is caught for every kind and state, and the stated weak look is not', () => {
  for (const theme of ['light', 'dark']) {
    assert.ok(rule.sameLookCaught(controlRun(theme, ({ strong }) => ({ ...strong, strength: 'weak' }))).every((c) => c.caught));
    assert.ok(rule.sameLookCaught(controlRun(theme, ({ kind, state }) => block(theme, { kind, state, strength: 'weak' }))).every((c) => !c.caught));
  }
});

// --- reading ------------------------------------------------------------------------------------------------
test('the reading: controls first, then each part, over both themes and both levels', () => {
  const run = (theme, level, over = {}) => ({ theme, level, text_faults: 0, mark_faults: 0, controls: { old: Array(10).fill(true), same: Array(10).fill(true) }, ...over });
  const all = (over = {}) => [run('light', 'paragraph'), run('light', 'sentence'), run('dark', 'paragraph'), run('dark', 'sentence', over)];
  assert.equal(rule.reading(all()), 'both parts pass');
  assert.equal(rule.reading(all({ text_faults: 1 })), 'fails: text');
  assert.equal(rule.reading(all({ text_faults: 1, mark_faults: 2 })), 'fails: text, mark');
  for (const c of ['old', 'same']) {
    for (const v of [[...Array(9).fill(true), false], Array(9).fill(true), []]) {
      assert.match(rule.reading(all({ mark_faults: 1, controls: { ...run().controls, [c]: v } })), /says nothing/, `${c} ${v.length}`);
    }
  }
  assert.throws(() => rule.reading(all().slice(1)), /both themes and both levels/);
  assert.throws(() => rule.reading([...all().slice(1), run('dark', 'sentence')]), /both themes and both levels/);
});
