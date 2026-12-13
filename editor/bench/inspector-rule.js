// @ts-check
// IN-01 and the demo halves of IN-02 to IN-05: the judging code of the inspector check (inspector-browser.js),
// free of the browser: the two made-up files, the frozen lines of docs/todo-05-visualization.md and the controls.
// Each judge returns its faults and takes an empty or missing reading as a fault.
// Boxes are [left, top, right, bottom] in CSS pixels.
import { SAMPLE, judgeDocument, markdown, moves } from './overview-rule.js';
import { THEMES } from './provenance-rule.js';
import { parseColour } from './ribbon-rule.js';

export { judgeDocument };
/** @typedef {number[]} Box @typedef {Array<{ fault: string, of?: string, [figure: string]: any }>} Faults */
/** What the panel says; null where the element is not there. `register`: the texts of feature, note and distance, null without the section. */
/** @typedef {{ empty: string | null, values: string[][], evidence: string | null, candidates: string[], none: string | null, register: Array<string | null> | null, corrected: string | null }} Facts */
/** `hit`: the topmost element in the middle of the box is the element or inside it. @typedef {{ box: Box, hit: boolean, text?: string, at_point?: string | null }} Place */
/** `bar`: the top bar's lower edge. @typedef {{ width: number, height: number, bar: number | null }} Win */
/** @typedef {{ files: string[], records: any[] | null }} Store */
/** @typedef {{ facts: Facts | null, kind: string | null, colour: string | null, beside: Array<string | null>, store: Store | null, ms: number }} Corrected */

export const STORE_FILE = SAMPLE.replace(/\.md$/, '.corrections.json');
export const WAIT_MS = 5000;
export const PARTS = ['nothing there', 'point', 'panel in view', 'click', 'method text', 'correct', 'document', 'kept'];
export const CONTROLS = ['panel', 'point', 'method', 'correct'];
export const PASS = 'all parts pass';
export const SAYS_NOTHING = 'a control was missed: the check says nothing';
/** The eleven elements of "Panel in view". */
export const ELEMENTS = ['signal', 'value', 'confidence', 'layer', 'evidence', 'candidate 1', 'candidate 2', 'feature', 'method link', 'select', 'save'];

/** The made-up files beside the sample. */
export const support = () => [{ block: 10, candidates: [{ block: 3, score: 0.4 }, { block: 12, score: 0.9 }] }, { block: 11, candidates: [] }];
export const register = () => [{ block: 10, feature: 'sentence length', note: 'longer than usual', distance: 0.42 }];
/** The blocks that carry a mark. */
export const marked = () => moves().map((m) => m.block);

const excerpt = (/** @type {number} */ block) => `${markdown().trimEnd().split('\n\n')[block].slice(0, 59)}…`;
export const NO_SIGNAL = 'No signal here';
const METHOD = { signal: 'Move', value: 'Method', confidence: '1', layer: 'provisional' };
/** The stated texts. */
export const STATED = {
  values: METHOD,
  evidence: 'Method follows Context in 1 of 1 samples',
  candidates: [`Block 12: "${excerpt(12)}" (score 0.90)`, `Block 3: "${excerpt(3)}" (score 0.40)`],
  register: ['Feature: sentence length', 'Note: longer than usual', 'Distance: 0.42'],
  none: 'No candidate evidence found',
  click: 'Context',
  corrected: { value: 'Finding', layer: 'expert correction', text: 'Corrected by expert (was Method)' },
  record: { block: 10, label: 'finding', previous: 'method', source: 'expert' },
};
export const controlCss = { panel: '.inspector { visibility: hidden }', method: '.method-texts { display: none }' };

const same = (/** @type {unknown} */ a, /** @type {unknown} */ b) => JSON.stringify(a) === JSON.stringify(b);
const nothingRead = (/** @type {string} */ of) => ({ fault: 'nothing read', of });

/** The panel shows each stated value exactly once. @param {Facts} facts @param {Record<string, string>} stated @param {string} of @returns {Faults} */
const judgeValues = (facts, stated, of) => Object.entries(stated).flatMap(([field, value]) => {
  const read = facts.values.filter(([f]) => f === field).map(([, v]) => v);
  return same(read, [value]) ? [] : [{ fault: field, of, read, stated: value }];
});

/** @param {Facts | null} facts @param {string} of @returns {Faults} */
export function judgeNothing(facts, of) {
  if (!facts) return [nothingRead(of)];
  return [...(facts.empty === NO_SIGNAL ? [] : [{ fault: 'another sentence', of, read: facts.empty }]),
    ...(facts.values.length ? [{ fault: 'values shown', of, read: facts.values }] : [])];
}

/** The panel with block 10, 11 or 7 pointed at. @param {Record<number, Facts | null>} facts by block @returns {Faults} */
export function judgePoint(facts) {
  const differs = (/** @type {string} */ fault, /** @type {number} */ block, /** @type {unknown} */ read, /** @type {unknown} */ stated) => (same(read, stated) ? [] : [{ fault, of: `block ${block}`, read, stated }]);
  const [ten, eleven] = [facts[10], facts[11]];
  return [
    ...(ten ? [...judgeValues(ten, STATED.values, 'block 10'), ...differs('evidence', 10, ten.evidence, STATED.evidence),
      ...differs('candidates', 10, ten.candidates, STATED.candidates), ...differs('register', 10, ten.register, STATED.register)] : [nothingRead('block 10')]),
    ...(eleven ? [...judgeValues(eleven, STATED.values, 'block 11'), ...differs('no-evidence sentence', 11, eleven.none, STATED.none),
      ...differs('candidates', 11, eleven.candidates, []), ...differs('register', 11, eleven.register, null)] : [nothingRead('block 11')]),
    ...judgeNothing(facts[7] ?? null, 'block 7')];
}

/** Whether an element lies wholly in the window, below the top bar, and is the topmost in its middle. @param {Place | null | undefined} place @param {Win | null} win @param {string} of @returns {Faults} */
export function judgeInView(place, win, of) {
  if (!win || win.bar === null) return [nothingRead(of)];
  if (!place) return [{ fault: 'not there', of }];
  const [left, top, right, bottom] = place.box;
  if (!(right > left && bottom > top)) return [{ fault: 'no box', of, read: place.box }];
  return [...(left >= 0 && top >= 0 && right <= win.width && bottom <= win.height ? [] : [{ fault: 'outside the window', of, read: place.box }]),
    ...(top >= win.bar ? [] : [{ fault: 'under the top bar', of, read: place.box }]),
    ...(place.hit === true ? [] : [{ fault: 'covered', of, read: place.at_point ?? null }])];
}

/** @param {Record<string, Place | null> | null} places by element @param {Win | null} win @returns {Faults} */
export const judgePanel = (places, win) => (places ? ELEMENTS.flatMap((e) => judgeInView(places[e], win, e)) : [{ fault: 'nothing read' }]);

/** @param {Facts | null} onBlock after the click @param {Facts | null} onPanel after the mouse moved to the panel @returns {Faults} */
export const judgeClick = (onBlock, onPanel) => /** @type {Array<[Facts | null, string]>} */ ([[onBlock, 'block 21'], [onPanel, 'mouse on the panel']])
  .flatMap(([facts, of]) => (facts ? judgeValues(facts, { value: STATED.click }, of) : [nothingRead(of)]));

/** @typedef {{ name: Place | null, definition: Place | null }} Text */
const TEXTS = /** @type {const} */ (['name', 'definition']);
/** @param {Text | null} text @param {Win | null} win @param {{ name: string, definition: string }} genre the texts of Finding in genre.json @returns {Faults} */
export const judgeMethod = (text, win, genre) => (text ? TEXTS.flatMap((of) => [...judgeInView(text[of], win, of),
  ...(text[of] && text[of]?.text !== genre[of] ? [{ fault: 'another text', of, read: text[of]?.text }] : [])]) : [{ fault: 'nothing read' }]);

/** The three texts of a corrected block. @param {Facts | null} facts @returns {Faults} */
export function judgeKept(facts) {
  if (!facts) return [nothingRead('panel')];
  const { value, layer, text } = STATED.corrected;
  return [...judgeValues(facts, { value, layer }, 'panel'), ...(facts.corrected === text ? [] : [{ fault: 'corrected sentence', of: 'panel', read: facts.corrected }])];
}

/** @param {string | null} read @param {string} stated */
function sameColour(read, stated) {
  try { return same(parseColour(read ?? ''), parseColour(stated)); } catch { return false; }
}

/** @param {Corrected | null} r @param {string} colour of Finding in genre.json @returns {Faults} */
export function judgeCorrect(r, colour) {
  if (!r) return [{ fault: 'nothing read' }];
  /** @type {Faults} */
  const faults = judgeKept(r.facts);
  if (r.kind !== STATED.record.label) faults.push({ fault: 'kind', of: 'mark', read: r.kind });
  if (!sameColour(r.colour, colour)) faults.push({ fault: 'colour', of: 'mark', read: r.colour, stated: colour });
  [9, 11].forEach((block, i) => { if (r.beside[i] !== 'method') faults.push({ fault: 'kind beside', of: `block ${block}`, read: r.beside[i] ?? null }); });
  if (!r.store) faults.push(nothingRead('store'));
  else {
    const { files, records } = r.store;
    const [first] = records ?? [];
    if (!same(files, [STORE_FILE])) faults.push({ fault: 'files', of: 'store', read: files });
    else if (records?.length !== 1 || !Object.entries(STATED.record).every(([k, v]) => first?.[k] === v)) faults.push({ fault: 'records', of: 'store', read: records });
  }
  if (!(r.ms <= WAIT_MS)) faults.push({ fault: 'late', of: 'time', read: r.ms });
  return faults;
}

/** Whether the reading a control is meant for failed as stated; a reading that is missing shows nothing. */
export const caught = {
  panel: (/** @type {Record<string, Place | null> | null} */ places, /** @type {Win | null} */ win) => !!places && !!win && win.bar !== null && ELEMENTS.every((e) => !!places[e] && judgeInView(places[e], win, e).length > 0),
  /** @param {Facts | null} ten block 10 pointed at */
  point: (ten) => !!ten && judgeNothing(ten, 'block 10').length === 0,
  method: (/** @type {Text | null} */ text, /** @type {Win | null} */ win) => !!text && !!win && win.bar !== null && TEXTS.every((of) => !!text[of] && judgeInView(text[of], win, of).length > 0),
  correct: (/** @type {Corrected | null} */ r, /** @type {string} */ colour) => {
    if (!r?.facts || r.kind === null || !r.store || r.store.files.length) return false;
    const failed = judgeCorrect(r, colour).map((f) => f.of);
    return ['panel', 'mark', 'store'].every((of) => failed.includes(of));
  },
};

/** Which readings of each control had already failed in the run proper: for those the control shows nothing. @param {Record<string, Faults>} parts */
export function alreadyFailed(parts) {
  const failed = (/** @type {string} */ part, /** @type {string[]} */ of) => of.filter((o) => parts[part].some((f) => f.of === o));
  return { panel: failed('panel in view', ELEMENTS), point: failed('point', ['block 10']), method: failed('method text', [...TEXTS]), correct: failed('correct', ['panel', 'mark', 'store']) };
}

/**
 * The sentence of the whole run. Throws when the run did not judge what it has to: that is no reading.
 * @param {Array<{ theme: string, parts: Record<string, Faults>, controls: Record<string, boolean> }>} runs
 */
export function reading(runs) {
  if (!same(runs.map((r) => r.theme).sort(), [...THEMES].sort())) throw new Error('not both themes, once each');
  for (const r of runs) for (const p of PARTS) if (!Array.isArray(r.parts[p])) throw new Error(`not judged: ${r.theme}: ${p}`);
  if (runs.some((r) => CONTROLS.some((c) => r.controls[c] !== true))) return SAYS_NOTHING;
  const failed = runs.flatMap((r) => PARTS.filter((p) => r.parts[p].length).map((p) => `${r.theme}: ${p}`));
  return failed.length ? `failed: ${failed.join(', ')}` : PASS;
}

/** The fixture has no such files, so the demo's server answers 404 and Chromium logs it. @param {string} error */
export const expected404 = (error) => new RegExp(`^log: Failed to load resource: the server responded with a status of 404 .*/api/(sections|placement)/${SAMPLE.replace('.', '\\.')}$`).test(error);
