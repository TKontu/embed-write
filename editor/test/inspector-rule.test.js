// @ts-check
// IN-01 to IN-05 (demo halves): the judging code of the inspector browser check, on planted readings.
// Each fault the check looks for is planted alone and must be the fault reported; an empty or missing reading never passes.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { CONTROLS, ELEMENTS, PARTS, PASS, SAYS_NOTHING, STATED, STORE_FILE, alreadyFailed, caught, controlCss, expected404, judgeClick, judgeCorrect, judgeDocument, judgeInView, judgeKept, judgeMethod, judgeNothing, judgePanel, judgePoint, marked, reading, register, support } from '../bench/inspector-rule.js';
import { markdown } from '../bench/overview-rule.js';

/** @typedef {any} Any */
const WIN = { width: 1366, height: 768, bar: 75.5 };
const COLOUR = '#d08b2c';
const GENRE = { name: 'Finding', definition: 'States what the work found.' };
const copy = (/** @type {Any} */ x) => structuredClone(x);
const of = (/** @type {Any[]} */ faults) => faults.map((f) => [f.fault, f.of]);
const E12 = `${markdown().split('\n\n')[12].slice(0, 59)}…`;
const E3 = `${markdown().split('\n\n')[3].slice(0, 59)}…`;

const nothing = () => ({ empty: 'No signal here', values: [], evidence: null, candidates: [], none: null, register: null, corrected: null });
const values = (value = 'Method', layer = 'provisional') => [['signal', 'Move'], ['value', value], ['confidence', '1'], ['layer', layer]];
const at10 = () => ({ empty: null, values: values(), evidence: 'Method follows Context in 1 of 1 samples',
  candidates: [`Block 12: "${E12}" (score 0.90)`, `Block 3: "${E3}" (score 0.40)`], none: null,
  register: ['Feature: sentence length', 'Note: longer than usual', 'Distance: 0.42'], corrected: null });
const at11 = () => ({ ...at10(), candidates: [], none: 'No candidate evidence found', register: null });
const pointed = () => ({ 10: at10(), 11: at11(), 7: nothing() });
const place = () => ({ box: [1000, 300, 1200, 320], hit: true });
const panel = () => Object.fromEntries(ELEMENTS.map((e) => [e, place()]));
const context = () => ({ ...at10(), values: values('Context') });
const text = () => ({ name: { ...place(), text: 'Finding' }, definition: { ...place(), text: 'States what the work found.' } });
const fixed = () => ({ ...at10(), values: values('Finding', 'expert correction'), corrected: 'Corrected by expert (was Method)' });
const store = () => ({ files: ['overview.corrections.json'], records: [{ block: 10, label: 'finding', previous: 'method', source: 'expert', timestamp: 5 }] });
const corrected = () => ({ facts: fixed(), kind: 'finding', colour: COLOUR, beside: ['method', 'method'], store: store(), ms: 40 });
const uncorrected = () => ({ facts: at10(), kind: 'method', colour: '#4f9d69', beside: ['method', 'method'], store: { files: [], records: null }, ms: 5001 });

test('the made-up files and the stated texts are those of the frozen row', () => {
  assert.deepEqual(support(), [{ block: 10, candidates: [{ block: 3, score: 0.4 }, { block: 12, score: 0.9 }] }, { block: 11, candidates: [] }]);
  assert.deepEqual(register(), [{ block: 10, feature: 'sentence length', note: 'longer than usual', distance: 0.42 }]);
  assert.equal(marked().length, 35);
  assert.ok(![6, 7, 8, 34, 35].some((b) => marked().includes(b)));
  assert.equal(STORE_FILE, 'overview.corrections.json');
  assert.equal(ELEMENTS.length, 11);
  assert.deepEqual(STATED.candidates, at10().candidates);
  assert.deepEqual(controlCss, { panel: '.inspector { visibility: hidden }', method: '.method-texts { display: none }' });
});

test('nothing there: the sentence and no values', () => {
  assert.deepEqual(judgeNothing(nothing(), 'block 7'), []);
  assert.deepEqual(of(judgeNothing({ ...nothing(), empty: null }, 'block 7')), [['another sentence', 'block 7']]);
  assert.deepEqual(of(judgeNothing({ ...nothing(), empty: '' }, 'block 7')), [['another sentence', 'block 7']]);
  assert.deepEqual(of(judgeNothing({ ...nothing(), values: values() }, 'block 7')), [['values shown', 'block 7']]);
  assert.deepEqual(of(judgeNothing(null, 'block 7')), [['nothing read', 'block 7']]);
});

test('point: every stated text at block 10, 11 and 7 is judged on its own', () => {
  assert.deepEqual(judgePoint(pointed()), []);
  for (const block of [10, 11]) {
    ['signal', 'value', 'confidence', 'layer'].forEach((field, i) => {
      const p = /** @type {Any} */ (pointed());
      p[block].values[i][1] = 'x';
      assert.deepEqual(of(judgePoint(p)), [[field, `block ${block}`]]);
      p[block].values.splice(i, 1);
      assert.deepEqual(of(judgePoint(p)), [[field, `block ${block}`]], 'a value that is missing');
      p[block].values = [...values(), values()[i]];
      assert.deepEqual(of(judgePoint(p)), [[field, `block ${block}`]], 'a value shown twice');
    });
  }
  /** @type {Array<[number, Any, string]>} */
  const planted = [
    [10, { evidence: 'Method follows Context in 1 of 2 samples' }, 'evidence'], [10, { evidence: null }, 'evidence'],
    [10, { candidates: at10().candidates.reverse() }, 'candidates'], [10, { candidates: at10().candidates.slice(1) }, 'candidates'],
    [10, { candidates: [...at10().candidates, 'Block 4'] }, 'candidates'], [10, { candidates: [] }, 'candidates'],
    [10, { candidates: at10().candidates.map((c) => c.replace('…', '')) }, 'candidates'],
    [10, { register: null }, 'register'], [10, { register: ['Feature: sentence length', null, 'Distance: 0.42'] }, 'register'],
    [10, { register: ['Feature: x', 'Note: longer than usual', 'Distance: 0.42'] }, 'register'], [10, { register: ['Feature: sentence length', 'Note: longer than usual', 'Distance: 0.4'] }, 'register'],
    [11, { none: null }, 'no-evidence sentence'], [11, { candidates: ['Block 12'] }, 'candidates'], [11, { register: [null, null, null] }, 'register'],
    [7, { empty: null }, 'another sentence'], [7, { values: values() }, 'values shown']];
  for (const [block, change, fault] of planted) {
    const p = /** @type {Any} */ (pointed());
    Object.assign(p[block], change);
    assert.deepEqual(of(judgePoint(p)), [[fault, `block ${block}`]], JSON.stringify(change));
  }
  for (const block of [10, 11, 7]) assert.deepEqual(of(judgePoint({ ...pointed(), [block]: null })), [['nothing read', `block ${block}`]]);
  assert.equal(judgePoint(/** @type {Any} */ ({})).length, 3);
});

test('in view: wholly in the window, below the top bar and not covered', () => {
  assert.deepEqual(judgeInView(place(), WIN, 'save'), []);
  assert.deepEqual(judgeInView({ ...place(), box: [0, 75.5, 1366, 768] }, WIN, 'save'), [], 'the edges belong to it');
  for (const box of [[-1, 300, 100, 320], [1300, 300, 1367, 320], [1000, 760, 1200, 769], [1000, 800, 1200, 820]]) {
    assert.deepEqual(of(judgeInView({ ...place(), box }, WIN, 'save')), [['outside the window', 'save']]);
  }
  assert.deepEqual(of(judgeInView({ ...place(), box: [1000, 75, 1200, 95] }, WIN, 'save')), [['under the top bar', 'save']]);
  assert.deepEqual(of(judgeInView({ ...place(), box: [1000, -5, 1200, 15] }, WIN, 'save')), [['outside the window', 'save'], ['under the top bar', 'save']]);
  assert.deepEqual(of(judgeInView({ ...place(), hit: false }, WIN, 'save')), [['covered', 'save']]);
  assert.deepEqual(of(judgeInView({ box: [0, 0, 0, 0], hit: false }, WIN, 'save')), [['no box', 'save']]);
  assert.deepEqual(of(judgeInView({ ...place(), box: [1000, 300, 1200, 300] }, WIN, 'save')), [['no box', 'save']]);
  assert.deepEqual(of(judgeInView(null, WIN, 'save')), [['not there', 'save']]);
  assert.deepEqual(of(judgeInView(place(), null, 'save')), [['nothing read', 'save']]);
  assert.deepEqual(of(judgeInView(place(), { ...WIN, bar: null }, 'save')), [['nothing read', 'save']]);
});

test('panel in view: each of the eleven elements', () => {
  assert.deepEqual(judgePanel(panel(), WIN), []);
  for (const e of ELEMENTS) {
    assert.deepEqual(of(judgePanel({ ...panel(), [e]: { ...place(), box: [1000, 760, 1200, 780] } }, WIN)), [['outside the window', e]]);
    const p = panel();
    delete p[e];
    assert.deepEqual(of(judgePanel(p, WIN)), [['not there', e]]);
  }
  assert.equal(judgePanel({}, WIN).length, 11);
  assert.deepEqual(of(judgePanel(null, WIN)), [['nothing read', undefined]]);
});

test('click: Context on the block and with the mouse on the panel', () => {
  assert.deepEqual(judgeClick(context(), context()), []);
  assert.deepEqual(of(judgeClick(at10(), context())), [['value', 'block 21']]);
  assert.deepEqual(of(judgeClick(context(), at10())), [['value', 'mouse on the panel']]);
  assert.deepEqual(of(judgeClick(context(), nothing())), [['value', 'mouse on the panel']]);
  assert.deepEqual(of(judgeClick(null, null)), [['nothing read', 'block 21'], ['nothing read', 'mouse on the panel']]);
});

test('method text: the name and the definition, both in view', () => {
  assert.deepEqual(judgeMethod(text(), WIN, GENRE), []);
  for (const e of /** @type {const} */ (['name', 'definition'])) {
    assert.deepEqual(of(judgeMethod({ ...text(), [e]: { ...text()[e], box: [1000, 900, 1200, 920] } }, WIN, GENRE)), [['outside the window', e]]);
    assert.deepEqual(of(judgeMethod({ ...text(), [e]: { ...text()[e], hit: false } }, WIN, GENRE)), [['covered', e]]);
    assert.deepEqual(of(judgeMethod({ ...text(), [e]: { ...text()[e], text: '' } }, WIN, GENRE)), [['another text', e]]);
    assert.deepEqual(of(judgeMethod({ ...text(), [e]: null }, WIN, GENRE)), [['not there', e]]);
  }
  assert.deepEqual(of(judgeMethod(null, WIN, GENRE)), [['nothing read', undefined]]);
});

test('correct: the panel, the mark, its neighbours and the store', () => {
  assert.deepEqual(judgeCorrect(corrected(), COLOUR), []);
  assert.deepEqual(judgeCorrect({ ...corrected(), colour: '#D08B2C', ms: 5000 }, COLOUR), []);
  /** @type {Array<[Any, string, string]>} */
  const planted = [
    [{ facts: { ...fixed(), values: values('Method', 'expert correction') } }, 'value', 'panel'],
    [{ facts: { ...fixed(), values: values('Finding') } }, 'layer', 'panel'],
    [{ facts: { ...fixed(), corrected: null } }, 'corrected sentence', 'panel'],
    [{ facts: { ...fixed(), corrected: 'Corrected by expert (was Gap)' } }, 'corrected sentence', 'panel'],
    [{ facts: null }, 'nothing read', 'panel'],
    [{ kind: 'method' }, 'kind', 'mark'], [{ kind: null }, 'kind', 'mark'],
    [{ colour: '#4f9d69' }, 'colour', 'mark'], [{ colour: '' }, 'colour', 'mark'], [{ colour: null }, 'colour', 'mark'],
    [{ beside: ['finding', 'method'] }, 'kind beside', 'block 9'], [{ beside: ['method', null] }, 'kind beside', 'block 11'],
    [{ store: null }, 'nothing read', 'store'], [{ store: { ...store(), files: [] } }, 'files', 'store'],
    [{ store: { ...store(), files: [...store().files, 'other.json'] } }, 'files', 'store'],
    [{ store: { ...store(), records: null } }, 'records', 'store'], [{ store: { ...store(), records: [] } }, 'records', 'store'],
    [{ store: { ...store(), records: [...store().records, ...store().records] } }, 'records', 'store'],
    ...['block', 'label', 'previous', 'source'].map((k) => /** @type {[Any, string, string]} */ ([{ store: { ...store(), records: [{ ...store().records[0], [k]: 'x' }] } }, 'records', 'store'])),
    [{ ms: 5000.1 }, 'late', 'time'], [{ ms: undefined }, 'late', 'time']];
  for (const [change, fault, where] of planted) assert.deepEqual(of(judgeCorrect({ ...corrected(), ...change }, COLOUR)), [[fault, where]], JSON.stringify(change));
  assert.deepEqual(of(judgeCorrect(null, COLOUR)), [['nothing read', undefined]]);
});

test('document: the same Markdown and no transaction with a step', () => {
  assert.deepEqual(judgeDocument('a', 'a', [0, 0]), []);
  assert.deepEqual(of(judgeDocument('a', 'b', [0, 0])), [['Markdown changed', undefined]]);
  assert.equal(judgeDocument('a', 'a', [0, 1])[0].fault, 'a transaction with a step');
  assert.equal(judgeDocument('a', 'a', [])[0].fault, 'no transaction seen');
  assert.equal(judgeDocument('', '', [0])[0].fault, 'nothing read');
});

test('kept: the same three texts after a fresh load', () => {
  assert.deepEqual(judgeKept(fixed()), []);
  assert.deepEqual(of(judgeKept({ ...fixed(), values: values('Method', 'expert correction') })), [['value', 'panel']]);
  assert.deepEqual(of(judgeKept({ ...fixed(), values: values('Finding') })), [['layer', 'panel']]);
  assert.deepEqual(of(judgeKept({ ...fixed(), corrected: null })), [['corrected sentence', 'panel']]);
  assert.deepEqual(of(judgeKept(null)), [['nothing read', 'panel']]);
});

test('the controls are caught only when the reading fails as stated', () => {
  const hidden = () => Object.fromEntries(ELEMENTS.map((e) => [e, { ...place(), hit: false }]));
  assert.equal(caught.panel(hidden(), WIN), true);
  for (const e of ELEMENTS) assert.equal(caught.panel({ ...hidden(), [e]: place() }, WIN), false, `${e} passed`);
  assert.equal(caught.panel({ ...hidden(), save: null }, WIN), false, 'an element that is not there shows nothing');
  assert.equal(caught.panel(null, WIN), false);
  assert.equal(caught.panel(hidden(), null), false);

  assert.equal(caught.point(nothing()), true);
  assert.equal(caught.point(at10()), false);
  assert.equal(caught.point({ ...at10(), evidence: null }), false, 'failed, but not as stated');
  assert.equal(caught.point(null), false);

  const gone = () => ({ name: { box: [0, 0, 0, 0], hit: false, text: 'Finding' }, definition: { box: [0, 0, 0, 0], hit: false, text: GENRE.definition } });
  assert.equal(caught.method(gone(), WIN), true);
  assert.equal(caught.method({ ...gone(), name: text().name }, WIN), false);
  assert.equal(caught.method({ ...gone(), definition: text().definition }, WIN), false);
  assert.equal(caught.method({ ...gone(), definition: null }, WIN), false);
  assert.equal(caught.method(null, WIN), false);

  assert.equal(caught.correct(uncorrected(), COLOUR), true);
  assert.equal(caught.correct({ ...uncorrected(), facts: fixed() }, COLOUR), false, 'the panel passed');
  assert.equal(caught.correct({ ...uncorrected(), facts: null }, COLOUR), false);
  assert.equal(caught.correct({ ...uncorrected(), kind: 'finding', colour: COLOUR }, COLOUR), false, 'the mark passed');
  assert.equal(caught.correct({ ...uncorrected(), kind: null }, COLOUR), false, 'no mark read');
  assert.equal(caught.correct({ ...uncorrected(), store: store() }, COLOUR), false, 'the store passed');
  assert.equal(caught.correct({ ...uncorrected(), store: { files: ['x.json'], records: null } }, COLOUR), false, 'the store has a file');
  assert.equal(caught.correct({ ...uncorrected(), store: null }, COLOUR), false);
  assert.equal(caught.correct(null, COLOUR), false);
  assert.deepEqual(Object.keys(caught), CONTROLS);
});

const parts = () => /** @type {Record<string, Any[]>} */ (Object.fromEntries(PARTS.map((p) => [p, []])));
test('already failed: what had failed without the control', () => {
  assert.deepEqual(alreadyFailed(parts()), { panel: [], point: [], method: [], correct: [] });
  const p = parts();
  p['panel in view'] = [{ fault: 'outside the window', of: 'save' }, { fault: 'covered', of: 'save' }, { fault: 'covered', of: 'select' }];
  p.point = [{ fault: 'value', of: 'block 11' }];
  p['method text'] = [{ fault: 'outside the window', of: 'definition' }];
  p.correct = [{ fault: 'kind', of: 'mark' }, { fault: 'kind beside', of: 'block 9' }];
  assert.deepEqual(alreadyFailed(p), { panel: ['select', 'save'], point: [], method: ['definition'], correct: ['mark'] });
  p.point = [{ fault: 'value', of: 'block 10' }];
  assert.deepEqual(alreadyFailed(p).point, ['block 10']);
});

const both = () => ['light', 'dark'].map((theme) => ({ theme, parts: parts(), controls: /** @type {Record<string, Any>} */ (Object.fromEntries(CONTROLS.map((c) => [c, true]))) }));
test('reading: every part of both themes, a missed control says nothing', () => {
  assert.equal(reading(both()), PASS);
  const failed = copy(both());
  failed[1].parts.kept = [{ fault: 'value' }];
  failed[0].parts['method text'] = [{ fault: 'covered' }];
  assert.equal(reading(failed), 'failed: light: method text, dark: kept');
  for (const control of CONTROLS) {
    const missed = copy(failed);
    missed[0].controls[control] = false;
    assert.equal(reading(missed), SAYS_NOTHING);
    delete missed[0].controls[control];
    assert.equal(reading(missed), SAYS_NOTHING);
  }
  assert.throws(() => reading([]), /not both themes/);
  assert.throws(() => reading(both().slice(1)), /not both themes/);
  assert.throws(() => reading([both()[0], both()[0]]), /not both themes/);
  for (const part of PARTS) {
    const unread = copy(both());
    delete unread[0].parts[part];
    assert.throws(() => reading(unread), new RegExp(`not judged: light: ${part}`));
  }
});

test('only the 404 answers for sections and placement are expected', () => {
  const log = (/** @type {string} */ path, status = 404) => `log: Failed to load resource: the server responded with a status of ${status} (Not Found) http://127.0.0.1:4321${path}`;
  for (const kind of ['sections', 'placement']) assert.equal(expected404(log(`/api/${kind}/overview.md`)), true);
  for (const kind of ['support', 'register', 'moves', 'corrections']) assert.equal(expected404(log(`/api/${kind}/overview.md`)), false);
  assert.equal(expected404(log('/api/sections/other.md')), false);
  assert.equal(expected404(log('/api/sections/overview.md', 500)), false);
  assert.equal(expected404('exception: Error: 404 http://127.0.0.1:4321/api/sections/overview.md'), false);
});
