// @ts-check
// RE-13: the judging code of the demo's overlay check, on planted readings. Each fault the check looks for is
// planted alone and must be the fault reported; an empty or missing reading never passes.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { moveDecorations, splitSentences } from '../demo/overlay.js';
import { GRANULARITIES, OVERLAYS as DEMO_OVERLAYS } from '../src/decorations.js';
import { BLOCKS, CONTROLS, LEGEND_ITEMS, LEVELS, MARKED_PAIRS, OVERLAYS, PAIRS, PARTS, PASS, SAMPLES, SAYS_NOTHING, UNEQUAL_REFERENCE, alreadyFailed, caught, controlCss, expected404, judgeDocument, judgeKept, judgeLegend, judgeOffOn, judgeOffSentence, judgePremises, judgeReach, judgeSeen, judgeSelection, markdown, moves, nameOf, reading, referenceCss, sentences, stated } from '../bench/overlay-rule.js';

/** @typedef {any} Any */
const genre = JSON.parse(readFileSync(new URL('../../examples/demo/genre.json', import.meta.url), 'utf8'));
const WIN = { width: 1366, height: 768, bar: 60 };
const copy = (/** @type {Any} */ x) => structuredClone(x);
const of = (/** @type {Any[]} */ faults) => faults.map((f) => [f.fault, f.of]);

test('the fixture is that of the frozen row', () => {
  const blocks = markdown().trimEnd().split('\n\n');
  assert.equal(blocks.length, 12);
  assert.equal(BLOCKS, 12);
  blocks.forEach((b, i) => {
    if ([0, 4, 8].includes(i)) { assert.match(b, /^## [a-z ]+$/); return; }
    const two = sentences(i);
    assert.equal(two.join(' '), b);
    assert.deepEqual(splitSentences(b).map(([from, to]) => b.slice(from, to)), two, 'the demo splits it the same way');
    assert.equal(two.length, 2);
    for (const s of two) { assert.equal(s.split(' ').length, 20); assert.match(s, /^[^.!?]+\.$/); }
  });
  const all = blocks.flatMap((b, i) => ([0, 4, 8].includes(i) ? [] : sentences(i)));
  assert.equal(new Set(all).size, 18, 'a sentence names its block');
  assert.equal(markdown(), markdown());
  assert.deepEqual(SAMPLES, [...SAMPLES].sort());
  assert.equal(SAMPLES.length, 2);
  assert.deepEqual([OVERLAYS, LEVELS], [[...DEMO_OVERLAYS], [...GRANULARITIES]]);
  assert.equal(PAIRS.length, 15);
  assert.equal(MARKED_PAIRS.length, 12);
  assert.equal(moves().length, 12);
});

test('the stated marks, and the demo accepts the sidecar', () => {
  /** @type {Array<[string, string, number[], string, string | null]>} */
  const rows = [
    ['moves', 'paragraph', [1], 'context', null], ['moves', 'section', [4, 5, 6, 7], 'method', null], ['moves', 'sentence', [9], 'finding', sentences(9)[1]],
    ['register', 'paragraph', [2], 'formal', null], ['register', 'section', [8, 9, 10, 11], 'formal', null], ['register', 'sentence', [5], 'formal', sentences(5)[0]],
    ['support', 'paragraph', [6], 'unsupported-claim', null], ['support', 'section', [0, 1, 2, 3], 'unsupported-claim', null], ['support', 'sentence', [10], 'unsupported-claim', sentences(10)[1]],
    ['redundancy', 'paragraph', [11], 'repeats-earlier', null], ['redundancy', 'section', [4, 5, 6, 7], 'repeats-earlier', null], ['redundancy', 'sentence', [3], 'repeats-earlier', sentences(3)[0]]];
  for (const [overlay, level, blocks, kind, text] of rows) assert.deepEqual(stated({ overlay, level }), { blocks, kind, text });
  for (const level of LEVELS) assert.equal(stated({ overlay: 'topic', level }), null);
  const doc = { forEach: (/** @type {Any} */ f) => markdown().trimEnd().split('\n\n').forEach((text, i) => f({ type: { name: text.startsWith('#') ? 'heading' : 'paragraph' }, attrs: { level: 2, id: null }, nodeSize: text.length + 2,
    descendants: (/** @type {Any} */ g) => g({ isText: true, text }, 0) }, i * 1000)) };
  for (const { overlay, level } of PAIRS) {
    try { moveDecorations(/** @type {Any} */ (doc), moves(), genre, level, overlay); } catch (err) { assert.doesNotMatch(String(err), /sidecar|genre/); }
  }
});

const place = (box = [300, 10, 400, 40]) => ({ box, hit: true });
const reach = () => /** @type {Any} */ ({ top: { window: WIN, places: { button: place(), overlay: place(), level: place() } }, end: { window: WIN, places: { button: place(), overlay: place(), level: place() } },
  options: { overlay: [...OVERLAYS], level: [...LEVELS] } });
test('controls in reach: the three at the top and at the end, and their options', () => {
  assert.deepEqual(judgeReach(reach()), []);
  for (const where of ['top', 'end']) for (const which of ['button', 'overlay', 'level']) {
    const name = `${which} at the ${where}`;
    /** @type {Array<[Any, string]>} */
    const planted = [[place([300, -50, 400, -20]), 'outside the window'], [place([1300, 10, 1400, 40]), 'outside the window'], [{ ...place(), hit: false }, 'covered'], [place([0, 0, 0, 0]), 'no box'], [null, 'not there']];
    for (const [bad, fault] of planted) {
      const r = reach();
      r[where].places[which] = bad;
      assert.deepEqual(of(judgeReach(r)), [[fault, name]]);
    }
    const r = reach();
    r[where] = null;
    assert.ok(of(judgeReach(r)).some(([f, o]) => f === 'nothing read' && o === name));
  }
  for (const which of ['overlay', 'level']) for (const bad of [[], null, reach().options[which].slice(1), [...reach().options[which], 'x']]) {
    const r = reach();
    r.options[which] = bad;
    assert.deepEqual(of(judgeReach(r)), [['options', `${which} options`]]);
  }
  assert.equal(judgeReach(null).length, 8);
});

/** A good reading of a pair. @param {Any} pair */
const shown = (pair) => {
  const s = stated(pair);
  return /** @type {Any} */ ({ marks: s ? s.blocks.map((/** @type {number} */ block) => ({ block, text: s.text ?? `text of ${block}`, overlay: pair.overlay, level: pair.level, kind: s.kind })) : [],
    selects: { ...pair }, status: s ? `Showing ${pair.overlay} overlay, ${pair.level} level` : `Showing topic overlay has no entries in this sample, ${pair.level} level` });
};
test('selection: blocks or sentence, overlay, level, kind, both selectors and the status line', () => {
  for (const pair of PAIRS) {
    const name = nameOf(pair);
    const fails = (/** @type {Any} */ change, /** @type {string[]} */ ...faults) => {
      const r = shown(pair);
      change(r);
      assert.deepEqual(of(judgeSelection(pair, r)), faults.map((f) => [f, name]), `${name} ${change}`);
    };
    fails(() => {});
    assert.deepEqual(of(judgeSelection(pair, null)), [['nothing read', name]]);
    fails((/** @type {Any} */ r) => { r.marks = null; }, 'nothing read');
    fails((/** @type {Any} */ r) => { r.selects.overlay = 'x'; }, 'overlay selector');
    fails((/** @type {Any} */ r) => { r.selects.level = null; }, 'level selector');
    fails((/** @type {Any} */ r) => { r.status = ''; }, 'status line');
    fails((/** @type {Any} */ r) => { r.status = null; }, 'status line');
    fails((/** @type {Any} */ r) => { r.status = r.status.replace(/, \w+ level/, ''); }, 'status line');
    if (!stated(pair)) {
      fails((/** @type {Any} */ r) => { r.marks = shown(PAIRS[0]).marks; }, 'marks where none is stated');
      fails((/** @type {Any} */ r) => { r.status = `Showing topic overlay, ${pair.level} level`; }, 'status line');
      continue;
    }
    for (const key of ['overlay', 'level', 'kind']) for (const bad of ['x', null]) fails((/** @type {Any} */ r) => { r.marks[0][key] = bad; }, key);
    const where = pair.level === 'sentence' ? 'sentence' : 'blocks';
    fails((/** @type {Any} */ r) => { r.marks = []; }, where);
    fails((/** @type {Any} */ r) => { r.marks.push({ ...r.marks[0], block: 99, text: 'more' }); }, where);
    if (pair.level === 'sentence') fails((/** @type {Any} */ r) => { r.marks[0].text = r.marks[0].text.slice(0, -1); }, where);
    else fails((/** @type {Any} */ r) => { r.marks[0].block = 99; }, where);
  }
  const split = shown({ overlay: 'moves', level: 'sentence' });
  const [one] = split.marks;
  split.marks = [{ ...one, text: one.text.slice(0, 9) }, { ...one, text: one.text.slice(9) }];
  assert.deepEqual(judgeSelection({ overlay: 'moves', level: 'sentence' }, split), [], 'a sentence in two elements');
});

/** A grey screenshot with painted points. @param {Record<string, number[]>} [points] */
const shot = (points = {}) => ({ width: 1366, height: 768, at: (/** @type {number} */ x, /** @type {number} */ y) => points[`${x},${y}`] ?? [200, 200, 200] });
const view = () => /** @type {Any} */ ({ window: WIN, editor: [100, 80, 900, 1500], elements: [{ block: 4, lines: [[120, 200, 800, 230]] }, { block: 5, lines: [[120, 240, 800, 270]] }, { block: 6, lines: [[120, 900, 800, 930]] }],
  blocks: [[120, 200, 800, 230], [120, 240, 800, 270], [120, 900, 800, 930]] });
const PAIR = { overlay: 'moves', level: 'section' };
const good = () => ({ '110,210': [200, 200, 203], '799,269': [100, 200, 200] }); // in the ribbon's 12 px, and the last pixel
test('seen: a pixel of each marked element changes, and none elsewhere', () => {
  const seen = (/** @type {Any} */ points, /** @type {Any} */ v = view()) => judgeSeen(PAIR, shot(points), shot(), v);
  const ok = seen(good());
  assert.deepEqual([ok.mark, ok.elsewhere], [[], []]);
  assert.deepEqual(ok.figures.not_in_the_window, [6], 'named, not judged');
  assert.deepEqual(ok.figures.elements.map((/** @type {Any} */ e) => [e.block, e.differing, e.largest_difference]), [[4, 1, 3], [5, 1, 100]]);
  const name = nameOf(PAIR);

  const faint = seen({ ...good(), '110,210': [200, 200, 202] });
  assert.deepEqual(faint.mark.map((f) => [f.fault, f.of, f.block]), [['no pixel differs', name, 4]], '2 of 255 is no difference');
  assert.deepEqual(faint.elsewhere, []);
  assert.equal(seen({}).mark.length, 2);
  const beyond = seen({ '107,210': [0, 0, 0], '799,269': [0, 0, 0] });
  assert.deepEqual(of(beyond.mark), [['no pixel differs', name]], 'left of the 12 px is not the mark');
  assert.deepEqual(of(beyond.elsewhere), [['pixels differ elsewhere', name]]);

  for (const at of ['500,600', '100,80', '899,767', '500,235', '800,210']) {
    const other = seen({ ...good(), [at]: [0, 0, 0] });
    assert.deepEqual(other.mark, []);
    assert.deepEqual(other.elsewhere.map((f) => [f.fault, f.of, f.differing]), [['pixels differ elsewhere', name, 1]], at);
  }
  for (const at of ['99,300', '900,300', '500,79', '500,50']) assert.deepEqual(seen({ ...good(), [at]: [0, 0, 0] }).elsewhere, [], `${at} is not the editor's`);
  const high = { ...view(), editor: [100, 0, 900, 1500], elements: [{ block: 4, lines: [[120, 30, 800, 90]] }], blocks: [[120, 30, 800, 90]] };
  assert.deepEqual(of(seen({ '500,50': [0, 0, 0] }, high).mark), [['no pixel differs', name]], 'what the bar covers is not read');
  assert.deepEqual(seen({ '500,60': [0, 0, 0] }, high).mark, []);

  const lines = { ...view(), elements: [{ block: 4, lines: [[500, 200, 800, 215], [120, 215, 300, 230]] }], blocks: [[120, 200, 800, 230]] };
  assert.deepEqual(seen({ '200,220': [0, 0, 0] }, lines).mark, [], 'any line of it');
  const beside = seen({ '700,225': [0, 0, 0] }, lines);
  assert.deepEqual([of(beside.mark), beside.elsewhere], [[['no pixel differs', name]], []], 'in its block beside it: neither the mark nor elsewhere');

  const gone = { ...view(), elements: view().elements.slice(2), blocks: view().blocks.slice(2) };
  assert.deepEqual(of(seen({}, gone).mark), [['no part in the window', name]]);
  for (const empty of [null, { ...view(), elements: [] }, { ...view(), window: null }, { ...view(), window: { ...WIN, bar: null } }]) {
    assert.deepEqual([of(seen(good(), empty).mark), of(seen(good(), empty).elsewhere)], [[['nothing read', name]], [['nothing read', name]]]);
  }
  for (const editor of [null, [100, 800, 900, 1500]]) assert.deepEqual(of(seen(good(), { ...view(), editor }).elsewhere), [['nothing read', name]]);
  const none = judgeSeen(PAIR, null, shot(), view());
  assert.deepEqual([of(none.mark), of(none.elsewhere)], [[['nothing read', name]], [['nothing read', name]]]);
});

const boxes = () => Array.from({ length: 12 }, (_, i) => [100, 100 * i, 800, 100 * i + 80]);
const states = () => {
  const on = () => ({ marks: shown({ overlay: 'moves', level: 'paragraph' }).marks, label: 'Overlay off', pressed: 'false', boxes: boxes() });
  return /** @type {Any} */ ({ before: on(), off: { marks: [], label: 'Overlay on', pressed: 'true', boxes: boxes() }, again: on() });
};
test('off and on: no mark, label, aria-pressed, the mark back, and the places', () => {
  assert.deepEqual(judgeOffOn(states()), []);
  const fails = (/** @type {Any} */ change, /** @type {string[][]} */ ...faults) => { const s = states(); change(s); assert.deepEqual(of(judgeOffOn(s)), faults, String(change)); };
  fails((/** @type {Any} */ s) => { s.off.marks = s.before.marks; }, ['a mark while off', 'off']);
  fails((/** @type {Any} */ s) => { s.off.marks = null; }, ['nothing read', 'off']);
  fails((/** @type {Any} */ s) => { s.again.marks = []; }, ['blocks', 'on again']);
  fails((/** @type {Any} */ s) => { s.again.marks[0].kind = 'gap'; }, ['kind', 'on again']);
  for (const [state, name] of [['off', 'off'], ['again', 'on again']]) {
    fails((/** @type {Any} */ s) => { s[state].label = 'x'; }, ['label', name]);
    fails((/** @type {Any} */ s) => { s[state].pressed = null; }, ['aria-pressed', name]);
  }
  fails((/** @type {Any} */ s) => { s.off.boxes[11][3] += 0.02; }, ['block moved', 'off'], ['block moved', 'on again']);
  fails((/** @type {Any} */ s) => { s.again.boxes[0][0] += 0.02; }, ['block moved', 'on again']);
  fails((/** @type {Any} */ s) => { s.again.boxes[0][0] += 0.005; });
  fails((/** @type {Any} */ s) => { s.again.boxes.pop(); }, ['number of blocks', 'on again']);
  fails((/** @type {Any} */ s) => { for (const k of Object.keys(s)) s[k].boxes = []; }, ['number of blocks', 'off'], ['number of blocks', 'on again']);
  fails((/** @type {Any} */ s) => { s.again.boxes[3] = [NaN, NaN, NaN, NaN]; }, ['block moved', 'on again']);
  fails((/** @type {Any} */ s) => { s.off = null; }, ['nothing read', 'off'], ['nothing read', 'on again']);
  assert.deepEqual(of(judgeOffOn(null)), [['nothing read', 'off'], ['nothing read', 'on again']]);
});

test('kept: the second sample opened, both selectors and the mark', () => {
  const kept = () => ({ ...shown({ overlay: 'register', level: 'sentence' }), opened: true });
  const name = 'register/sentence';
  assert.deepEqual(judgeKept(kept()), []);
  assert.deepEqual(judgeKept({ ...kept(), status: 'Loaded overlay-2.md' }), [], 'the status line is not part of it');
  assert.deepEqual(of(judgeKept({ ...kept(), opened: false })), [['the second sample did not open', name]]);
  assert.deepEqual(of(judgeKept({ ...kept(), selects: { overlay: 'moves', level: 'sentence' } })), [['overlay selector', name]]);
  assert.deepEqual(of(judgeKept({ ...kept(), selects: { overlay: 'register', level: 'paragraph' } })), [['level selector', name]]);
  assert.deepEqual(of(judgeKept({ ...kept(), selects: null })), [['overlay selector', name], ['level selector', name]]);
  assert.deepEqual(of(judgeKept({ ...kept(), marks: [] })), [['sentence', name]]);
  assert.deepEqual(of(judgeKept({ ...kept(), marks: null })), [['nothing read', name]]);
  assert.deepEqual(of(judgeKept(null)), [['nothing read', name]]);
});

const hex = (/** @type {string} */ c) => [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16));
const colourOf = (/** @type {string} */ id) => hex(id === 'other' ? genre.legend.other : genre.legend.colors[id]);
const step = (scroll_top = 0, page_scroll = 500) => /** @type {Any} */ ({ scroll_top, page_scroll, window: WIN,
  places: Object.fromEntries(LEGEND_ITEMS.map(({ name, id, part }) => [name, { ...place([1000, 300, 1100, 320]), text: part === 'swatch' ? '' : id === 'other' ? 'Other' : genre.moves.find((/** @type {Any} */ m) => m.id === id)[part] }])),
  pixels: Object.fromEntries(LEGEND_ITEMS.filter((i) => i.part === 'swatch').map(({ name, id }) => [name, colourOf(id)])) });
test('legend: every swatch, name and definition, at once or after the wheel', () => {
  assert.equal(LEGEND_ITEMS.length, 14);
  assert.deepEqual(judgeLegend([step()], genre), []);
  for (const { name, part } of LEGEND_ITEMS) {
    const low = step();
    low.places[name].box = [1000, 760, 1100, 780];
    assert.deepEqual(of(judgeLegend([low], genre)), [['outside the window', name]]);
    assert.deepEqual(judgeLegend([low, step(100)], genre), [], 'the wheel brought it');
    assert.deepEqual(judgeLegend([low, step(100, 501)], genre), [], 'within 1 px');
    assert.deepEqual(of(judgeLegend([low, step(100, 502)], genre)), [['outside the window', name]], 'the page moved, not the column');
    const under = step();
    under.places[name].box = [1000, 59, 1100, 80];
    assert.deepEqual(of(judgeLegend([under], genre)), [['under the top bar', name]]);
    const covered = step();
    covered.places[name].hit = false;
    assert.deepEqual(of(judgeLegend([covered], genre)), [['covered', name]]);
    const missing = step();
    missing.places[name] = null;
    assert.deepEqual(of(judgeLegend([missing], genre)), [['not there', name]]);
    const other = step();
    if (part === 'swatch') other.pixels[name] = other.pixels[name].map((/** @type {number} */ v) => v + 3);
    else other.places[name].text = 'x';
    assert.deepEqual(of(judgeLegend([other], genre)), [[part === 'swatch' ? 'colour' : 'another text', name]]);
    if (part === 'swatch') {
      const near = step();
      near.pixels[name] = near.pixels[name].map((/** @type {number} */ v) => v - 2);
      assert.deepEqual(judgeLegend([near], genre), []);
      near.pixels[name] = null;
      assert.deepEqual(of(judgeLegend([near], genre)), [['nothing read', name]]);
    }
  }
  for (const none of [null, [], [{ ...step(), places: null }], [{ ...step(), window: null }]]) assert.deepEqual(of(judgeLegend(/** @type {Any} */ (none), genre)), LEGEND_ITEMS.map((i) => ['nothing read', i.name]));
});

test('document: the same Markdown and no transaction with a step', () => {
  assert.deepEqual(judgeDocument('a', 'a', [0, 0]), []);
  assert.deepEqual(of(judgeDocument('a', 'b', [0, 0])), [['Markdown changed', undefined]]);
  assert.equal(judgeDocument('a', 'a', [0, 1])[0].fault, 'a transaction with a step');
  assert.equal(judgeDocument('a', 'a', [])[0].fault, 'no transaction seen');
  assert.equal(judgeDocument('', '', [0])[0].fault, 'nothing read');
});

test('premises: the overlay on, a page taller than the window and short last lines', () => {
  const info = () => /** @type {Any} */ ({ overlay_on: true, page_height: 1100, window_height: 768, last_lines: [1, 2, 3, 5, 6, 7, 9, 10, 11].map((block) => ({ block, share: 0.5 })) });
  assert.deepEqual(judgePremises(info()), []);
  assert.equal(judgePremises({ ...info(), overlay_on: false }).length, 1);
  assert.equal(judgePremises({ ...info(), page_height: 768 }).length, 1);
  assert.equal(judgePremises({ ...info(), last_lines: info().last_lines.slice(1) }).length, 1);
  for (const share of [0.6, NaN, null]) { const i = info(); i.last_lines[4].share = share; assert.equal(judgePremises(i).length, 1); }
  assert.equal(judgePremises(null).length, 1);
});

const parts = () => /** @type {Record<string, Any[]>} */ (Object.fromEntries(PARTS.map((p) => [p, []])));
test('controls: caught when every named reading that had passed fails', () => {
  assert.deepEqual(CONTROLS, ['look', 'choice', 'legend', 'bar', 'transparent']);
  /** @type {Record<string, [string, string[], string]>} */
  const named = {
    look: ['seen: the mark', ['moves/section', 'moves/paragraph', 'moves/sentence'], 'no pixel differs'],
    choice: ['selection', PAIRS.map(nameOf).filter((n) => n !== 'moves/paragraph'), 'blocks'],
    legend: ['legend', LEGEND_ITEMS.map((i) => i.name), 'no box'],
    bar: ['controls in reach', ['button at the end', 'overlay at the end', 'level at the end'], 'outside the window'],
    transparent: ['seen: the mark', ['register', 'support', 'redundancy'].flatMap((overlay) => LEVELS.map((level) => nameOf({ overlay, level }))), 'no pixel differs'] };
  for (const [control, [part, names, fault]] of Object.entries(named)) {
    const faults = names.map((n) => ({ fault, of: n }));
    assert.deepEqual(alreadyFailed(parts())[control], []);
    assert.equal(caught(control, parts(), faults), true, control);
    assert.equal(caught(control, parts(), []), false);
    names.forEach((n, i) => {
      const but = faults.filter((_, j) => j !== i);
      assert.equal(caught(control, parts(), but), false, `${control}: ${n} passed`);
      for (const nothing of ['nothing read', 'not there', 'no part in the window']) assert.equal(caught(control, parts(), [...but, { fault: nothing, of: n }]), false, 'a missing reading shows nothing');
      const before = parts();
      before[part] = [{ fault, of: n }, { fault, of: n }];
      assert.deepEqual(alreadyFailed(before)[control], [n]);
      assert.equal(caught(control, before, but), true, 'for one that had failed the control shows nothing');
    });
  }
  assert.ok(!alreadyFailed({ ...parts(), selection: [{ fault: 'blocks', of: 'moves/paragraph' }] }).choice.length);
  assert.match(controlCss.look, /\.signal, \.move \{ background: none !important; outline: none !important; box-shadow: none !important; padding-left: 0 !important \}/);
  assert.match(controlCss.look, /\.signal::before \{ content: none !important \}/);
  assert.equal(controlCss.legend, '.legend-panel { display: none }');
  assert.equal(controlCss.bar, '.bar { position: static }');
});

const both = () => ['light', 'dark'].map((theme) => ({ theme, parts: parts(), controls: /** @type {Record<string, Any>} */ (Object.fromEntries(CONTROLS.map((c) => [c, true]))) }));
test('reading: every part of both themes, a missed control says nothing', () => {
  assert.equal(reading(both()), PASS);
  const failed = copy(both());
  failed[1].parts.kept = [{ fault: 'sentence' }];
  failed[0].parts['seen: the mark'] = [{ fault: 'no pixel differs' }];
  assert.equal(reading(failed), 'failed: light: seen: the mark, dark: kept');
  for (const control of CONTROLS) for (const bad of [false, undefined]) {
    const missed = copy(failed);
    missed[0].controls[control] = bad;
    assert.equal(reading(missed), SAYS_NOTHING);
  }
  assert.throws(() => reading([]), /not both themes/);
  assert.throws(() => reading([both()[0], both()[0]]), /not both themes/);
  for (const part of PARTS) {
    const unread = copy(both());
    delete unread[0].parts[part];
    assert.throws(() => reading(unread), /not judged: light: /);
  }
});

const SENTENCES = ['moves', 'register', 'support', 'redundancy'].map((overlay) => ({ overlay, level: 'sentence' }));
test('seen at the sentence level: on against the reference shots, never against off', () => {
  const line = () => ({ ...view(), editor: [100, 190, 820, 610], elements: [{ block: 9, lines: [[500, 200, 800, 215], [120, 215, 300, 230]] }], blocks: [[120, 200, 800, 230]] });
  const inMark = { '200,220': [200, 200, 203] };
  for (const pair of SENTENCES) {
    const name = nameOf(pair);
    const seen = (/** @type {Any} */ on, /** @type {Any} */ off, /** @type {Any} */ r1, /** @type {Any} */ r2) => judgeSeen(pair, shot(on), shot(off), line(), { first: r1 && shot(r1), second: r2 && shot(r2) });

    const ok = seen(inMark, { '200,220': [200, 200, 203], '600,210': [0, 0, 0], '601,210': [0, 0, 0] }, {}, {});
    assert.deepEqual([ok.mark, ok.elsewhere], [[], []], 'a good reading');
    const [element] = ok.figures.elements;
    assert.deepEqual([element.block, element.differing, element.largest_difference], [9, 1, 3], 'judged: on against reference');
    assert.deepEqual(element.on_against_off, { differing: 2, largest_difference: 200 }, 'recorded: on against off');
    assert.equal(element.reference_shots_differing, 0);

    const equal = seen({}, inMark, {}, {});
    assert.deepEqual(of(equal.mark), [['no pixel differs', name]], 'on equal to the reference, though off differs');
    assert.deepEqual(equal.elsewhere, []);
    assert.deepEqual(of(seen({ '200,220': [200, 200, 202] }, {}, {}, {}).mark), [['no pixel differs', name]], '2 of 255 is no difference');

    const unequal = seen(inMark, {}, {}, { '600,210': [200, 200, 201] });
    assert.deepEqual(unequal.mark.map((f) => [f.fault, f.of, f.differing]), [['the reference shots differ', name, 1]], 'any difference, not the limit of 2');
    assert.deepEqual(unequal.elsewhere, []);
    assert.deepEqual(seen(inMark, {}, {}, { '600,400': [0, 0, 0] }).mark, [], 'outside the mark\'s box the two are not compared');

    for (const [r1, r2] of [[null, {}], [{}, null], [null, null]]) {
      const missing = seen(inMark, {}, r1, r2);
      assert.deepEqual([of(missing.mark), missing.elsewhere], [[['no reference shot', name]], []]);
    }
    assert.deepEqual(of(judgeSeen(pair, shot(inMark), shot(), line()).mark), [['no reference shot', name]]);

    assert.deepEqual(of(seen({ ...inMark, '500,600': [0, 0, 0] }, {}, { '500,600': [0, 0, 0] }, { '500,600': [0, 0, 0] }).elsewhere), [['pixels differ elsewhere', name]], 'elsewhere is on against off');
    assert.deepEqual(seen(inMark, {}, { '500,600': [0, 0, 0] }, {}).elsewhere, [], 'and not against the reference');
  }
  const block = judgeSeen(PAIR, shot(good()), shot(), view(), { first: shot(good()), second: shot() });
  assert.deepEqual(block.mark, [], 'at the other levels on against off, as frozen');
  assert.ok(!('on_against_off' in block.figures.elements[0]));
  assert.equal(referenceCss, '.signal, .move { background: none !important; outline: none !important; box-shadow: none !important; text-decoration: none !important }\n.signal::before { content: none !important }');
});

test('off at the sentence level: no mark after the press, the stated sentence back after the second', () => {
  for (const pair of SENTENCES) {
    const name = nameOf(pair);
    const read = () => /** @type {Any} */ ({ off: [], again: shown(pair).marks });
    assert.deepEqual(judgeOffSentence(pair, read()), []);
    assert.deepEqual(of(judgeOffSentence(pair, { ...read(), off: shown(pair).marks })), [['a mark while off', name]]);
    assert.deepEqual(of(judgeOffSentence(pair, { ...read(), off: [{ block: 0, text: '', overlay: null, level: null, kind: 'x' }] })), [['a mark while off', name]]);
    assert.deepEqual(of(judgeOffSentence(pair, { ...read(), again: [] })), [['sentence', name]], 'no mark back');
    for (const text of [sentences(9)[0], `${stated(pair)?.text} more`, stated(pair)?.text?.slice(0, -1)]) {
      const r = read();
      r.again[0].text = text;
      assert.deepEqual(of(judgeOffSentence(pair, r)), [['sentence', name]], 'exactly the stated sentence');
    }
    assert.deepEqual(of(judgeOffSentence(pair, { ...read(), off: null })), [['nothing read', name]]);
    assert.deepEqual(of(judgeOffSentence(pair, { ...read(), again: null })), [['nothing read', name]]);
    assert.deepEqual(of(judgeOffSentence(pair, null)), [['nothing read', name]]);
  }
  assert.ok(PARTS.includes('off at the sentence level'));
});

test('unequal or missing reference shots catch no control, and unequal ones leave no reading', () => {
  const faults = ['section', 'paragraph'].map((l) => ({ fault: 'no pixel differs', of: `moves/${l}` }));
  for (const fault of ['the reference shots differ', 'no reference shot']) assert.equal(caught('look', parts(), [...faults, { fault, of: 'moves/sentence' }]), false);
  const runs = copy(both());
  runs[1].parts['seen: the mark'] = [{ fault: 'the reference shots differ', of: 'support/sentence' }];
  assert.equal(reading(runs), UNEQUAL_REFERENCE);
  runs[0].controls.look = false;
  assert.equal(reading(runs), UNEQUAL_REFERENCE);
  assert.match(UNEQUAL_REFERENCE, /^blocked/);
});

test('only the 404 answers of the two samples are expected', () => {
  const log = (/** @type {string} */ path, status = 404) => `log: Failed to load resource: the server responded with a status of ${status} (Not Found) http://127.0.0.1:4321${path}`;
  for (const sample of SAMPLES) {
    for (const kind of ['sections', 'support', 'register', 'placement']) assert.equal(expected404(log(`/api/${kind}/${sample}`)), true);
    for (const kind of ['moves', 'corrections']) assert.equal(expected404(log(`/api/${kind}/${sample}`)), false);
    assert.equal(expected404(log(`/api/sections/${sample}`, 500)), false);
    assert.equal(expected404(`exception: Error: 404 http://127.0.0.1:4321/api/sections/${sample}`), false);
  }
  assert.equal(expected404(log('/api/sections/other.md')), false);
});

test('neutral reads the first outline as sRGB against text or the theme’s stored move colour', async () => {
  const { judgeNeutral } = await import('../bench/overlay-rule.js');
  assert.ok(PARTS.includes('neutral'));
  const pair = { overlay: 'register', level: 'paragraph' };
  const outline = 'color(srgb 0.2 0.4 0.6 / 0.6)';
  const colour = 'rgb(51, 102, 153)';
  const read = (/** @type {Any} */ value) => of(judgeNeutral(pair, value, genre, 'light'));
  assert.deepEqual(read({ outline, colour }), []);
  assert.deepEqual(read({ outline, colour: 'rgb(49, 104, 151)' }), [], 'inclusive two-channel-unit tolerance');
  assert.deepEqual(read({ outline: 'color(srgb 0.209 0.4 0.6 / 0.6)', colour }), [['colour', nameOf(pair)]], 'no rounding');
  assert.deepEqual(read({ outline: 'color(srgb 0.2 0.4 0.6 / 0)', colour }), [['transparent', nameOf(pair)]]);
  for (const value of [null, { colour }, { outline }, { outline: colour, colour }, { outline, colour: '#336699' }]) {
    assert.deepEqual(read(value), [['nothing read', nameOf(pair)]]);
  }

  const move = { overlay: 'moves', level: 'sentence' }; // The fixture’s kind here is finding.
  const coloured = copy(genre);
  delete coloured.legend.dark;
  coloured.legend.colors.finding = '#336699';
  const mark = { outline, colour: 'rgb(0, 0, 0)' };
  for (const theme of ['light', 'dark']) assert.deepEqual(judgeNeutral(move, mark, coloured, theme), []);
  coloured.legend.dark = { colors: { finding: '#996633' } };
  assert.deepEqual(of(judgeNeutral(move, mark, coloured, 'dark')), [['colour', nameOf(move)]]);
  assert.deepEqual(judgeNeutral(move, { ...mark, outline: 'color(srgb 0.6 0.4 0.2 / 0.6)' }, coloured, 'dark'), []);
});
