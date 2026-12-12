import test from 'node:test';
import assert from 'node:assert/strict';
import { judge, reading } from '../bench/redraw-rule.js';

const rootClass = { type: 'attributes', owner: 'root', atBlock: false, attribute: 'class' };
const text = { type: 'characterData', owner: 2, atBlock: false };
const attr = { type: 'attributes', owner: 2, atBlock: true, attribute: 'data-signal-confidence' };
const add = { type: 'childList', owner: 'root', members: [4] };
const base = { before: [1,2,3], after: [1,2,3], index: 1, delta: 1, tinted: true,
  attrsSame: true, updates: 1, expected: [2], valuesMatch: true, records: [rootClass] };

function check(action, correct, plants) {
  const ok = { ...base, ...correct, action };
  const faults = (s) => judge(s);
  assert.deepEqual(faults(ok), []);
  for (const [label, patch] of Object.entries(plants)) {
    assert.ok(faults({ ...ok, ...patch }).length > 0, label);
  }
  assert.ok(faults({ ...ok, records: [...ok.records, { ...rootClass, attribute: 'title' }] }).length > 0);
}

for (const action of ['letter', 'backspace']) test(action + ' isolates the edited block', () => {
  const delta = action === 'letter' ? 1 : -1;
  check(action, { delta, records: [text, rootClass], updates: 3 }, {
    'length': { delta: -delta }, 'no inside record': { records: [rootClass] },
    'outside': { records: [text, { ...text, owner: 3 }] }, 'replacement': { after: [1,2,4] },
    'changed signal': { attrsSame: false }, 'touched signal': { records: [text,attr] },
    'touched signal class': { records: [text, { ...attr, attribute: 'class' }] },
  });
});

for (const action of ['enter','join']) test(action + ' allows only the split pair and preserves the first half', () => {
  const enter = action === 'enter';
  const after = enter ? [1,2,4,3] : [1,2,3];
  const before = enter ? [1,2,3] : [1,2,4,3];
  check(action, { before, after, records: [rootClass, add, text, { ...text, owner: 4 }], attrsSame: false }, {
    'wrong count': { after: before }, 'first replaced': { after: after.map(n => n === 2 ? 5 : n) },
    'other replaced': { after: after.map(n => n === 3 ? 5 : n) },
    'other target': { records: [{ ...text, owner: 3 }] },
    'other child of root': { records: [{ ...add, members: [4,3] }] },
  });
});

for (const action of ['one','all','combined','off','on']) test(action + ' checks exact blocks, values, attributes and updates', () => {
  const expected = action === 'one' ? [2] : [2,3];
  const records = expected.map(owner => ({ ...attr, owner }));
  check(action, { expected, records: [rootClass, ...records] }, {
    'wrong display': { valuesMatch: false }, 'missing block': { records: records.slice(1) },
    'extra block': { records: [...records, { ...attr, owner: 1 }] },
    'non-attribute': { records: [...records, text] }, 'descendant attribute': { records: [...records, { ...attr, atBlock: false }] },
    'other attribute': { records: [...records, { ...attr, attribute: 'style' }] },
    'replaced block': { after: [1,2,4] }, 'two updates': { updates: 2 }, 'zero updates': { updates: 0 },
  });
});

const control = { letter: 5, backspace: 5, splitJoin: 5, signals: 5, switch: 5 };
test('void run has no reading, even with missing control', () => assert.equal(reading(true, null, 2), null));
test('each of five kinds must catch the control before the main run is read', () => {
  for (const kind of Object.keys(control)) assert.equal(reading(false, { ...control, [kind]: 0 }, 3),
    'cannot tell: the check does not see a full redraw');
});
test('a main exception reads Something else is redrawn', () => assert.equal(reading(false, control, 1), 'Something else is redrawn'));
test('one detected redraw per control kind suffices when every main action passes', () =>
  assert.equal(reading(false, { ...control, signals: 1 }, 0), 'only the blocks concerned are redrawn'));
